/**
 * mapAction.ts — behavior-cloning action mapper (old complete-action space ->
 * new 128-action primitive decision space).
 *
 * Teachers (legacy HardAI / heuristics) emit COMPLETE actions:
 *   AIAction     = play-card {cardId, opts{...}} | end-turn
 *   AIResponse   = {accept, paymentCardIds} | {accept: false}
 *   chooseDiscard = string[] of card ids
 * The new stack (DecisionDriver, docs/rl-architecture.md section 2) instead
 * exposes primitive decision points (turn-action / param / payment / discard /
 * respond / rearrange) with global action indices 0..127.
 *
 * ActionMapper replays one complete teacher decision ("macro") through a live
 * engine-backed DecisionDriver, step by step. At every primitive step it:
 *   1. calls driver.current() to get the DecisionPoint,
 *   2. finds the candidate whose application matches the teacher's intent
 *      (matching is done against the SAME pure candidate enumerators the
 *      driver uses — contexts.ts paramCandidates / payablePool / sortHand —
 *      so the mapping cannot drift from the driver's own semantics),
 *   3. invokes onStep(dp, index) so the caller can record (obs, mask, action)
 *      BEFORE the step is applied,
 *   4. applies driver.choose(index).
 *
 * Shadow state: the driver keeps the assembled PlayCardOpts of an in-flight
 * param chain private, so the mapper mirrors them step-for-step (same update
 * rules as DecisionDriver.chooseParam) to re-enumerate param candidates with
 * full structured info (colors / target ids / card ids) instead of parsing
 * candidate labels.
 *
 * If no candidate matches the teacher's intent at some step (rare — e.g. a
 * teacher action the primitive space cannot express), the macro is aborted:
 * any open param chain is cancelled via index 47 (not recorded), and the
 * caller applies a fallback to keep the game alive and counts the skip.
 *
 * Rearrange (engine rule Fix 10, free wildcard moves on your own turn) is
 * supported via the `rearrange` intent: enter mode (31) -> wildcard slot
 * (82+i) -> rearrange-color param (32+k, commits engine.rearrange). The
 * caller exits rearrange mode with the skip primitive (81) when the teacher
 * has no further moves, mirroring Simulator.ts's chooseRearrange loop.
 */

import type { PropertyColor } from '@monopoly-deal/shared';
import type { GameEngine } from '../../../server/src/game/GameEngine.js';
import type { AIAction, AIResponse, PlayCardOpts } from '../../../server/src/game/ai/types.js';
import type { DecisionDriver } from '../../../server/src/game/ai/decisions/DecisionDriver.js';
import {
  defaultChainFor, paramCandidates, payablePool, rearrangeCandidates,
  rearrangeColorCandidates, tableWildcards,
} from '../../../server/src/game/ai/decisions/contexts.js';
import { sortHand } from '../../../server/src/game/ai/decisions/sortHand.js';
import {
  IDX_BANK_SLOT_BASE, IDX_DISCARD_SLOT_BASE, IDX_END_TURN, IDX_ENTER_REARRANGE,
  IDX_PARAM_CANCEL, IDX_PARAM_SLOT_BASE, IDX_PAY_FINISH, IDX_PAY_SLOT_BASE,
  IDX_PLAY_SLOT_BASE, IDX_REARRANGE_SKIP, IDX_REARRANGE_SLOT_BASE,
  IDX_RESPOND_ACCEPT, IDX_RESPOND_REJECT,
  MAX_HAND_SLOTS, MAX_PARAM_SLOTS, MAX_POOL_SLOTS,
  type DecisionInfo, type DecisionPoint, type ParamKind,
} from '../../../server/src/game/ai/decisions/types.js';

// ─── Teacher intent (normalized complete decision) ─────────────────────────

export type TeacherIntent =
  | { kind: 'end-turn' }
  | { kind: 'play-card'; cardId: string; opts: PlayCardOpts }
  | { kind: 'respond'; accept: boolean; paymentCardIds: string[] }
  | { kind: 'discard'; cardIds: string[] }
  | { kind: 'rearrange'; cardId: string; toColor: PropertyColor };

export function intentFromAction(action: AIAction | null): TeacherIntent {
  if (!action || action.type === 'end-turn') return { kind: 'end-turn' };
  return { kind: 'play-card', cardId: action.cardId, opts: action.opts ?? {} };
}

export function intentFromResponse(response: AIResponse): TeacherIntent {
  return response.accept
    ? { kind: 'respond', accept: true, paymentCardIds: response.paymentCardIds ?? [] }
    : { kind: 'respond', accept: false, paymentCardIds: [] };
}

export function intentFromDiscard(cardIds: string[]): TeacherIntent {
  return { kind: 'discard', cardIds: [...cardIds] };
}

export function intentFromRearrange(move: { cardId: string; toColor: PropertyColor }): TeacherIntent {
  return { kind: 'rearrange', cardId: move.cardId, toColor: move.toColor };
}

/** DecisionPoint -> FeatureEncoder decisionInfo (mirrors DriverPolicyStrategy). */
export function decisionInfoOf(dp: DecisionPoint): DecisionInfo {
  return {
    kind: dp.kind,
    activeCardId: dp.activeCardId,
    amountOwed: dp.amountOwed,
    amountPaidSoFar: dp.amountPaidSoFar,
    paramChainDepth: dp.paramChainDepth,
  };
}

// ─── Mapper ────────────────────────────────────────────────────────────────

export interface MapResult {
  /** True if the whole macro was reproduced and applied through the driver. */
  ok: boolean;
  /** Number of primitive steps applied (recorded via onStep). */
  steps: number;
  /** True if applied with minor deviations (e.g. extra payment cards topped
   *  up because the teacher's selection did not satisfy minimum payment). */
  adjusted: boolean;
  error?: string;
}

const PAYMENT_TYPES = ['rent', 'debt_collector', 'its_my_birthday'];
const MAX_MACRO_STEPS = 64;

export class ActionMapper {
  // Shadow of the driver's in-flight param chain (mirrors chooseParam).
  private shadowOpts: PlayCardOpts = {};
  private shadowChain: ParamKind[] = [];
  private shadowDtrIds: string[] = [];
  private macroCardId: string | null = null;
  private committed = false;
  // Shadow of the driver's payment selection.
  private payQueue: string[] = [];
  private paySelected = new Set<string>();
  private payInitialized = false;
  // Discard queue.
  private discardQueue: string[] = [];
  private discardInitialized = false;
  private macroAdjusted = false;
  /** Specific reason for the last match() failure, for skip diagnostics. */
  private lastFailure = '';

  constructor(
    private driver: DecisionDriver,
    private engine: GameEngine,
    private myId: string,
  ) {}

  /**
   * Replay one complete teacher decision through the driver.
   * onStep(dp, index) is called BEFORE each primitive choose() so the caller
   * can encode and record the observation for that exact decision point.
   */
  apply(
    intent: TeacherIntent,
    onStep: (dp: DecisionPoint, index: number) => void,
  ): MapResult {
    this.resetShadow();
    let steps = 0;

    for (let i = 0; i < MAX_MACRO_STEPS; i++) {
      const dp = this.driver.current();
      if (!dp) {
        // Safety net: the engine moved on (commit happened or turn advanced).
        return steps > 0
          ? { ok: true, steps, adjusted: this.macroAdjusted }
          : { ok: false, steps, adjusted: false, error: 'no decision point at macro start' };
      }
      // A fresh turn-action point mid-macro means the previous macro committed
      // and the seat has a NEW decision — never re-match the old intent.
      if (steps > 0 && dp.kind === 'turn-action') {
        const ok = (intent.kind === 'play-card' || intent.kind === 'rearrange')
          ? this.committed
          : true;
        return ok
          ? { ok: true, steps, adjusted: this.macroAdjusted }
          : { ok: false, steps, adjusted: this.macroAdjusted, error: 'macro unwound before commit' };
      }

      const idx = this.match(dp, intent);
      if (idx < 0) {
        const where = `${dp.kind}${dp.paramKind ? `/${dp.paramKind}` : ''}`;
        const why = this.lastFailure ? ` (${this.lastFailure})` : '';
        this.abortOpenChain();
        return { ok: false, steps, adjusted: this.macroAdjusted, error: `no candidate matches intent at ${where}${why}` };
      }

      onStep(dp, idx);
      const res = this.driver.choose(idx);
      steps++;
      if (res.error) {
        this.abortOpenChain();
        return { ok: false, steps, adjusted: this.macroAdjusted, error: res.error };
      }
      if (this.checkComplete(intent)) {
        return { ok: true, steps, adjusted: this.macroAdjusted };
      }
    }

    this.abortOpenChain();
    return { ok: false, steps, adjusted: this.macroAdjusted, error: 'macro step cap exceeded' };
  }

  /**
   * DAgger labeling: match a teacher intent at the driver's CURRENT decision
   * point WITHOUT applying anything to the engine. Returns the primitive
   * action index the teacher would take first at this point, or -1 when no
   * candidate matches. Shadow state is snapshotted and restored so the mapper
   * stays usable for subsequent apply() calls. Used by record-dagger.ts to
   * label the states the student policy actually visits.
   */
  label(intent: TeacherIntent): number {
    const snap = {
      shadowOpts: { ...this.shadowOpts },
      shadowChain: [...this.shadowChain],
      shadowDtrIds: [...this.shadowDtrIds],
      macroCardId: this.macroCardId,
      committed: this.committed,
      payQueue: [...this.payQueue],
      paySelected: new Set(this.paySelected),
      payInitialized: this.payInitialized,
      discardQueue: [...this.discardQueue],
      discardInitialized: this.discardInitialized,
      macroAdjusted: this.macroAdjusted,
      lastFailure: this.lastFailure,
    };
    try {
      const dp = this.driver.current();
      if (!dp) return -1;
      return this.match(dp, intent);
    } finally {
      this.shadowOpts = snap.shadowOpts;
      this.shadowChain = snap.shadowChain;
      this.shadowDtrIds = snap.shadowDtrIds;
      this.macroCardId = snap.macroCardId;
      this.committed = snap.committed;
      this.payQueue = snap.payQueue;
      this.paySelected = snap.paySelected;
      this.payInitialized = snap.payInitialized;
      this.discardQueue = snap.discardQueue;
      this.discardInitialized = snap.discardInitialized;
      this.macroAdjusted = snap.macroAdjusted;
      this.lastFailure = snap.lastFailure;
    }
  }

  // ─── Candidate matching (mutates shadow state to post-choose values) ────

  private match(dp: DecisionPoint, intent: TeacherIntent): number {
    this.lastFailure = '';
    if (intent.kind === 'rearrange') return this.matchRearrangeIntent(dp, intent);
    switch (dp.kind) {
      case 'turn-action': return this.matchTurnAction(dp, intent);
      case 'param': return this.matchParam(dp, intent);
      case 'payment': return this.matchPayment(dp, intent);
      case 'respond': return this.matchRespond(dp, intent);
      case 'discard': return this.matchDiscard(dp, intent);
      case 'rearrange': return -1; // handled via matchRearrangeIntent for rearrange intents
    }
  }

  /**
   * Match a teacher rearrange move ({cardId, toColor}) against the driver's
   * rearrange state machine: enter mode (31) at a turn-action point, wildcard
   * slot (82+i) at a rearrange point, rearrange-color param (32+k) which
   * commits engine.rearrange. Entry point depends on whether the driver is
   * already in rearrange mode (subsequent moves in the same block).
   */
  private matchRearrangeIntent(
    dp: DecisionPoint,
    intent: { kind: 'rearrange'; cardId: string; toColor: PropertyColor },
  ): number {
    const state = this.engine.getState();
    const me = state.players.find(p => p.id === this.myId);
    if (!me) {
      this.lastFailure = 'player not found';
      return -1;
    }

    if (dp.kind === 'turn-action') {
      if (dp.mask[IDX_ENTER_REARRANGE]) return IDX_ENTER_REARRANGE;
      this.lastFailure = 'enter-rearrange masked (no wildcards on table?)';
      return -1;
    }

    if (dp.kind === 'rearrange') {
      const { wildcards } = rearrangeCandidates(me);
      const i = wildcards.findIndex(w => w.card.id === intent.cardId);
      if (i < 0) {
        this.lastFailure = `wildcard ${intent.cardId} not among rearrangeable wildcards`;
        return -1;
      }
      const idx = IDX_REARRANGE_SLOT_BASE + i;
      if (!dp.mask[idx]) {
        this.lastFailure = `rearrange slot ${i} masked`;
        return -1;
      }
      return idx;
    }

    if (dp.kind === 'param' && dp.paramKind === 'rearrange-color') {
      const w = tableWildcards(me).find(x => x.card.id === dp.activeCardId);
      if (!w) {
        this.lastFailure = `rearrange wildcard ${dp.activeCardId} no longer on table`;
        return -1;
      }
      const pc = rearrangeColorCandidates(w.card, w.setColor);
      const k = pc.findIndex(c => c.color === intent.toColor);
      if (k < 0 || k >= MAX_PARAM_SLOTS) {
        this.lastFailure = `color ${intent.toColor} not a valid rearrange target for ${w.card.name}`;
        return -1;
      }
      const idx = IDX_PARAM_SLOT_BASE + k;
      if (!dp.mask[idx]) {
        this.lastFailure = `rearrange-color slot ${k} masked`;
        return -1;
      }
      // chooseParam's rearrange-color branch commits engine.rearrange here.
      this.committed = true;
      return idx;
    }

    this.lastFailure = `unexpected ${dp.kind}${dp.paramKind ? `/${dp.paramKind}` : ''} during rearrange`;
    return -1;
  }

  private matchTurnAction(dp: DecisionPoint, intent: TeacherIntent): number {
    if (intent.kind === 'end-turn') {
      if (dp.mask[IDX_END_TURN]) return IDX_END_TURN;
      this.lastFailure = 'end-turn masked';
      return -1;
    }
    if (intent.kind !== 'play-card') {
      this.lastFailure = `intent ${intent.kind} at turn-action`;
      return -1;
    }

    const hand = this.engine.getHand(this.myId);
    const sorted = sortHand(hand);
    const slot = sorted.findIndex(c => c.id === intent.cardId);
    if (slot < 0) {
      this.lastFailure = `card ${intent.cardId} not in hand (hand=${hand.length})`;
      return -1;
    }
    if (slot >= MAX_HAND_SLOTS) {
      this.lastFailure = `card in hand slot ${slot} >= ${MAX_HAND_SLOTS} (hand=${hand.length})`;
      return -1;
    }

    if (intent.opts.asMoney) {
      const idx = IDX_BANK_SLOT_BASE + slot;
      if (dp.mask[idx]) {
        this.committed = true; // engine.playCard(asMoney) commits immediately
        return idx;
      }
      this.lastFailure = `bank slot ${slot} masked (card type not bankable?)`;
      return -1;
    }

    const idx = IDX_PLAY_SLOT_BASE + slot;
    if (!dp.mask[idx]) {
      this.lastFailure = `play slot ${slot} masked (no completable param chain)`;
      return -1;
    }
    const card = sorted[slot];
    const chain = defaultChainFor(card);
    if (!chain) {
      this.lastFailure = `${card.name} not playable in default mode`;
      return -1;
    }
    if (chain.length === 0) {
      this.committed = true; // immediate play (money / property / pass_go / birthday)
      return idx;
    }
    this.shadowChain = [...chain];
    this.macroCardId = intent.cardId;
    return idx;
  }

  private matchParam(dp: DecisionPoint, intent: TeacherIntent): number {
    if (intent.kind !== 'play-card') return -1;
    const kind = dp.paramKind;
    if (!kind || kind === 'rearrange-color') return -1;

    const state = this.engine.getState();
    const hand = this.engine.getHand(this.myId);
    const card = hand.find(c => c.id === dp.activeCardId);
    if (!card) return -1;

    // Re-enumerate candidates with the same inputs the driver uses; the k-th
    // candidate maps positionally onto global index 32+k (paramSlotCandidates).
    const pc = paramCandidates({
      kind, card, state, hand, myId: this.myId,
      opts: this.shadowOpts, selectedDtrIds: this.shadowDtrIds,
    });
    const maxK = Math.min(pc.length, MAX_PARAM_SLOTS);
    const opts = intent.opts;

    let k = -1;
    for (let j = 0; j < maxK; j++) {
      const cand = pc[j];
      let hit = false;
      switch (kind) {
        case 'wildcard-color':
        case 'upgrade-set':
        case 'rent-color':
          hit = cand.color !== undefined && cand.color === opts.color;
          break;
        case 'target-opponent':
        case 'rent-target':
          hit = cand.targetPlayerId !== undefined && cand.targetPlayerId === opts.targetPlayerId;
          break;
        case 'steal-card':
        case 'fd-their-card':
          hit = cand.targetCardId !== undefined && cand.targetCardId === opts.targetCardId;
          break;
        case 'db-set':
          hit = cand.targetSetColor !== undefined && cand.targetSetColor === opts.targetSetColor;
          break;
        case 'fd-my-card':
          hit = cand.offeredCardId !== undefined && cand.offeredCardId === opts.offeredCardId;
          break;
        case 'rent-dtr': {
          const wantNext = (opts.doubleTheRentCardIds ?? [])
            .find(id => !this.shadowDtrIds.includes(id));
          hit = wantNext !== undefined
            ? cand.dtrCardId === wantNext
            : cand.finishDtr === true;
          break;
        }
      }
      if (hit) { k = j; break; }
    }
    if (k < 0) {
      const want = kind === 'rent-dtr'
        ? `dtr=${JSON.stringify(opts.doubleTheRentCardIds ?? [])}`
        : `want ${JSON.stringify(opts)}`;
      this.lastFailure = `${kind}: no candidate matches ${want} (candidates=${maxK})`;
      return -1;
    }

    // Mirror DecisionDriver.chooseParam's opts mutation exactly.
    const cand = pc[k];
    if (cand.color) this.shadowOpts.color = cand.color;
    if (cand.targetPlayerId) this.shadowOpts.targetPlayerId = cand.targetPlayerId;
    if (cand.targetCardId) this.shadowOpts.targetCardId = cand.targetCardId;
    if (cand.offeredCardId) this.shadowOpts.offeredCardId = cand.offeredCardId;
    if (cand.targetSetColor) this.shadowOpts.targetSetColor = cand.targetSetColor;
    if (cand.dtrCardId) {
      // Stacking a DTR keeps the rent-dtr level open.
      this.shadowDtrIds.push(cand.dtrCardId);
      this.shadowOpts.doubleTheRentCardIds = [...this.shadowDtrIds];
    } else {
      this.shadowChain.shift();
      if (this.shadowChain.length === 0) this.committed = true; // engine.playCard commits
    }
    return IDX_PARAM_SLOT_BASE + k;
  }

  private matchRespond(dp: DecisionPoint, intent: TeacherIntent): number {
    if (intent.kind !== 'respond') return -1;
    const idx = intent.accept ? IDX_RESPOND_ACCEPT : IDX_RESPOND_REJECT;
    if (!dp.mask[idx]) return -1;
    return idx;
  }

  private matchPayment(dp: DecisionPoint, intent: TeacherIntent): number {
    if (intent.kind !== 'respond' || !intent.accept) return -1;
    const state = this.engine.getState();
    const me = state.players.find(p => p.id === this.myId);
    if (!me) return -1;
    const pool = payablePool(me);

    if (!this.payInitialized) {
      this.payQueue = [...intent.paymentCardIds];
      this.paySelected = new Set();
      this.payInitialized = true;
    }

    // 1. Select the teacher's requested cards (in order) while selectable.
    while (this.payQueue.length > 0) {
      const id = this.payQueue[0];
      const slot = pool.findIndex(c => c.id === id);
      if (slot < 0 || slot >= MAX_POOL_SLOTS || this.paySelected.has(id)) {
        // Not selectable through the 15 primitive pool slots — the driver's
        // own finish fallback pays all remaining cards if the engine rejects.
        this.payQueue.shift();
        this.macroAdjusted = true;
        continue;
      }
      const idx = IDX_PAY_SLOT_BASE + slot;
      if (!dp.mask[idx]) {
        this.payQueue.shift();
        this.macroAdjusted = true;
        continue;
      }
      this.payQueue.shift();
      this.paySelected.add(id);
      return idx;
    }

    // 2. Finish when the driver allows it.
    if (dp.mask[IDX_PAY_FINISH]) return IDX_PAY_FINISH;

    // 3. Teacher's selection does not satisfy minimum payment yet — top up
    //    with additional pool cards (deviation, counted as adjusted).
    const selectable = Math.min(pool.length, MAX_POOL_SLOTS);
    for (let i = 0; i < selectable; i++) {
      const c = pool[i];
      if (this.paySelected.has(c.id)) continue;
      const idx = IDX_PAY_SLOT_BASE + i;
      if (!dp.mask[idx]) continue;
      this.paySelected.add(c.id);
      this.macroAdjusted = true;
      return idx;
    }
    return -1;
  }

  private matchDiscard(dp: DecisionPoint, intent: TeacherIntent): number {
    if (intent.kind !== 'discard') return -1;
    if (!this.discardInitialized) {
      this.discardQueue = [...intent.cardIds];
      this.discardInitialized = true;
    }
    while (this.discardQueue.length > 0) {
      const id = this.discardQueue[0];
      const hand = this.engine.getHand(this.myId);
      const slot = sortHand(hand).findIndex(c => c.id === id);
      if (slot < 0 || slot >= MAX_HAND_SLOTS) {
        this.discardQueue.shift();
        this.macroAdjusted = true;
        continue;
      }
      const idx = IDX_DISCARD_SLOT_BASE + slot;
      if (!dp.mask[idx]) {
        this.discardQueue.shift();
        this.macroAdjusted = true;
        continue;
      }
      this.discardQueue.shift();
      return idx;
    }
    return -1;
  }

  // ─── Completion detection ───────────────────────────────────────────────

  private checkComplete(intent: TeacherIntent): boolean {
    switch (intent.kind) {
      case 'end-turn':
        return true; // choose(0) always calls engine.endTurn
      case 'play-card':
        return this.committed;
      case 'respond': {
        // accept on a payment-type pending transitions to the payment context
        // (no engine call yet); everything else commits to the engine.
        const dp = this.driver.current();
        if (!dp) return true;
        return dp.kind !== 'payment' && dp.kind !== 'respond';
      }
      case 'discard': {
        if (this.discardQueue.length === 0) return true;
        const dp = this.driver.current();
        return !dp || dp.kind !== 'discard';
      }
      case 'rearrange':
        return this.committed; // set when the rearrange-color choose commits
    }
  }

  // ─── Shadow management ──────────────────────────────────────────────────

  private resetShadow(): void {
    this.shadowOpts = {};
    this.shadowChain = [];
    this.shadowDtrIds = [];
    this.macroCardId = null;
    this.committed = false;
    this.payQueue = [];
    this.paySelected = new Set();
    this.payInitialized = false;
    this.discardQueue = [];
    this.discardInitialized = false;
    this.macroAdjusted = false;
  }

  /** Cancel any open param chain (index 47) without recording the cancels.
   *  Also unwinds rearrange state (cancel a pending rearrange-color, exit
   *  rearrange mode via 81) so a failed macro never leaves the driver stuck. */
  private abortOpenChain(): void {
    for (let i = 0; i < MAX_PARAM_SLOTS + 2; i++) {
      const dp = this.driver.current();
      if (!dp || dp.kind !== 'param' || dp.activeCardId !== this.macroCardId) break;
      if (!dp.mask[IDX_PARAM_CANCEL]) break;
      this.driver.choose(IDX_PARAM_CANCEL);
    }
    for (let i = 0; i < 4; i++) {
      const dp = this.driver.current();
      if (!dp) break;
      if (dp.kind === 'param' && dp.paramKind === 'rearrange-color' && dp.mask[IDX_PARAM_CANCEL]) {
        this.driver.choose(IDX_PARAM_CANCEL);
        continue;
      }
      if (dp.kind === 'rearrange' && dp.mask[IDX_REARRANGE_SKIP]) {
        this.driver.choose(IDX_REARRANGE_SKIP);
        continue;
      }
      break;
    }
    this.resetShadow();
  }
}
