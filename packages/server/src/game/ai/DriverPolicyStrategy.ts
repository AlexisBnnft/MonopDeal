import type {
  AnyCard, GameState, PendingAction, PropertyColor,
} from '@monopoly-deal/shared';
import type { GameEngine } from '../GameEngine.js';
import { DecisionDriver } from './decisions/DecisionDriver.js';
import { payablePool } from './decisions/contexts.js';
import {
  IDX_ENTER_REARRANGE, MAX_ACTIONS,
  type DecisionPoint,
} from './decisions/types.js';
import { encodeForPolicy, argmaxPolicy, type PolicyNet } from '../../../../ai/src/infer/loadPolicy.js';
import type { AIStrategy, AIAction, AIResponse, PlayCardOpts } from './types.js';

// ─── DriverPolicyStrategy (spec section 7) ─────────────────────────────────
// Adapts DecisionDriver + a policy net (v2 flat or v3 candidate-centric, see
// docs/architecture-v3.md) to the existing AIStrategy interface. The net is
// loaded via loadPolicyNet (packages/ai/src/infer/loadPolicy.ts) and driven
// through encodeForPolicy/argmaxPolicy, so live play shares the exact same
// observation encoder and forward math as training and the arena.
//
// AIStrategy methods receive only GameState snapshots (BotClient applies the
// returned actions to the real engine over the socket), so this class runs
// the DecisionDriver against a recording engine stub that serves the snapshot
// and records the engine calls the driver would make. Whole param chains and
// payment selections are resolved inside a single chooseAction /
// chooseResponse / chooseDiscard call, and complete AIAction / AIResponse
// values are returned — exactly the calls the driver would have applied.
//
// Limitation: AIAction has no rearrange variant (BotClient never emits
// game:rearrange), so index 31 (enter rearrange) is masked out here.
// Rearrange remains available to engine-backed driver users (worker, smoke).

const MAX_POLICY_STEPS = 64;

type RecordedCall =
  | { method: 'playCard'; cardId: string; opts: PlayCardOpts }
  | { method: 'endTurn' }
  | { method: 'discard'; cardIds: string[] }
  | { method: 'respond'; accept: boolean; paymentCardIds?: string[] }
  | { method: 'rearrange'; cardId: string; toColor: PropertyColor };

/**
 * Minimal GameEngine stand-in: serves a fixed state snapshot + hand, records
 * the mutating calls the driver makes instead of applying them. During param
 * chains and payment selection the driver only mutates its own transient
 * state, so the snapshot stays valid until the single commit call — which is
 * exactly what this strategy returns to its caller. discard() additionally
 * shrinks the served hand so multi-card discard loops enumerate correctly.
 */
class RecordingEngine {
  readonly calls: RecordedCall[] = [];
  private handCopy: AnyCard[];

  constructor(
    private state: GameState,
    hand: AnyCard[],
    private myId: string,
  ) {
    this.handCopy = [...hand];
  }

  getState(): GameState { return this.state; }
  getHand(playerId: string): AnyCard[] {
    return playerId === this.myId ? this.handCopy : [];
  }
  playCard(_playerId: string, cardId: string, opts: PlayCardOpts = {}): { error?: string } {
    this.calls.push({ method: 'playCard', cardId, opts });
    return {};
  }
  endTurn(_playerId: string): { error?: string } {
    this.calls.push({ method: 'endTurn' });
    return {};
  }
  discard(_playerId: string, cardIds: string[]): { error?: string } {
    this.calls.push({ method: 'discard', cardIds });
    this.handCopy = this.handCopy.filter(c => !cardIds.includes(c.id));
    return {};
  }
  respond(_playerId: string, accept: boolean, paymentCardIds?: string[]): { error?: string } {
    this.calls.push({ method: 'respond', accept, paymentCardIds });
    return {};
  }
  rearrange(_playerId: string, cardId: string, toColor: PropertyColor): { error?: string } {
    this.calls.push({ method: 'rearrange', cardId, toColor });
    return {};
  }
}

function isPaymentType(pa: PendingAction): boolean {
  return pa.type === 'rent' || pa.type === 'debt_collector' || pa.type === 'its_my_birthday';
}

export class DriverPolicyStrategy implements AIStrategy {
  private lastState: GameState | null = null;
  private lastMyId: string | null = null;

  constructor(private net: PolicyNet) {}

  chooseAction(state: GameState, hand: AnyCard[], myId: string): AIAction | null {
    this.lastState = state;
    this.lastMyId = myId;
    const recorder = new RecordingEngine(state, hand, myId);
    const driver = new DecisionDriver(recorder as unknown as GameEngine, myId);

    for (let step = 0; step < MAX_POLICY_STEPS; step++) {
      const dp = driver.current();
      if (!dp) break;
      if (dp.kind !== 'turn-action' && dp.kind !== 'param') break; // defensive
      const mask = [...dp.mask];
      // AIAction cannot express rearrange — keep the policy out of that mode
      if (dp.kind === 'turn-action') mask[IDX_ENTER_REARRANGE] = false;
      const idx = this.pickIndex(dp, mask, state, hand, myId);
      if (idx < 0) break;
      const before = recorder.calls.length;
      const res = driver.choose(idx);
      if (res.error) break;
      if (recorder.calls.length > before) {
        return toAIAction(recorder.calls[recorder.calls.length - 1]);
      }
    }
    return { type: 'end-turn' };
  }

  chooseResponse(state: GameState, hand: AnyCard[], myId: string, pending: PendingAction): AIResponse {
    this.lastState = state;
    this.lastMyId = myId;
    const recorder = new RecordingEngine(state, hand, myId);
    const driver = new DecisionDriver(recorder as unknown as GameEngine, myId);

    for (let step = 0; step < MAX_POLICY_STEPS; step++) {
      const dp = driver.current();
      if (!dp) break;
      if (dp.kind !== 'respond' && dp.kind !== 'payment') break; // defensive
      const idx = this.pickIndex(dp, [...dp.mask], state, hand, myId);
      if (idx < 0) break;
      const before = recorder.calls.length;
      const res = driver.choose(idx);
      if (res.error) break;
      if (recorder.calls.length > before) {
        const call = recorder.calls[recorder.calls.length - 1];
        if (call.method === 'respond') {
          return call.accept
            ? { accept: true, paymentCardIds: call.paymentCardIds ?? [] }
            : { accept: false };
        }
        break;
      }
    }

    // Fallback: greedy accept (cheapest cards first) so the game never stalls
    if (isPaymentType(pending)) {
      return { accept: true, paymentCardIds: greedyPayment(state, myId, pending.amount ?? 0) };
    }
    return { accept: true, paymentCardIds: [] };
  }

  chooseDiscard(hand: AnyCard[]): string[] {
    const excess = hand.length - 7;
    if (excess <= 0) return [];
    const state = this.lastState;
    const myId = this.lastMyId;
    if (!state || !myId) return fallbackDiscard(hand, excess);

    // chooseDiscard receives no state; rebuild a discard-phase view from the
    // last snapshot seen in chooseAction/chooseResponse (same seat, same turn).
    const myIndex = state.players.findIndex(p => p.id === myId);
    const view: GameState = {
      ...state,
      turnPhase: 'discard',
      pendingAction: null,
      currentPlayerIndex: myIndex >= 0 ? myIndex : state.currentPlayerIndex,
    };
    const recorder = new RecordingEngine(view, hand, myId);
    const driver = new DecisionDriver(recorder as unknown as GameEngine, myId);
    const chosen: string[] = [];

    for (let step = 0; step < MAX_POLICY_STEPS && chosen.length < excess; step++) {
      const dp = driver.current();
      if (!dp || dp.kind !== 'discard') break;
      const idx = this.pickIndex(dp, [...dp.mask], view, recorder.getHand(myId), myId);
      if (idx < 0) break;
      const before = recorder.calls.length;
      const res = driver.choose(idx);
      if (res.error) break;
      if (recorder.calls.length > before) {
        const call = recorder.calls[recorder.calls.length - 1];
        if (call.method === 'discard') chosen.push(...call.cardIds);
      }
    }

    if (chosen.length >= excess) return chosen.slice(0, excess);
    return fallbackDiscard(hand, excess);
  }

  /** Run the policy on the current decision point; returns a valid mask index
   *  or -1 when the mask is empty. Falls back to the first valid index if the
   *  policy returns an out-of-mask index. */
  private pickIndex(
    dp: DecisionPoint, mask: boolean[],
    state: GameState, hand: AnyCard[], myId: string,
  ): number {
    let firstValid = -1;
    for (let i = 0; i < MAX_ACTIONS; i++) {
      if (mask[i]) { firstValid = i; break; }
    }
    if (firstValid < 0) return -1;
    const input = encodeForPolicy(this.net, state, hand, myId, dp);
    // Apply the caller's mask override (e.g. rearrange masked out in
    // chooseAction) — encodeForPolicy copies dp.mask, so override it here.
    if (input.version === 3) input.obs.mask = mask;
    else input.mask = mask;
    const idx = argmaxPolicy(this.net, input);
    if (Number.isInteger(idx) && idx >= 0 && idx < MAX_ACTIONS && mask[idx]) return idx;
    return firstValid;
  }
}

function toAIAction(call: RecordedCall): AIAction {
  if (call.method === 'playCard') {
    return { type: 'play-card', cardId: call.cardId, opts: call.opts };
  }
  // endTurn, or any call the AIAction union cannot express (defensive)
  return { type: 'end-turn' };
}

/** Cheapest-cards-first payment covering `amount` where possible. */
function greedyPayment(state: GameState, myId: string, amount: number): string[] {
  const me = state.players.find(p => p.id === myId);
  if (!me || amount <= 0) return [];
  const pool = payablePool(me);
  const ids: string[] = [];
  let total = 0;
  for (const c of pool) {
    if (total >= amount) break;
    ids.push(c.id);
    total += c.value;
  }
  return ids;
}

function fallbackDiscard(hand: AnyCard[], excess: number): string[] {
  return [...hand]
    .sort((a, b) => a.value - b.value)
    .slice(0, excess)
    .map(c => c.id);
}
