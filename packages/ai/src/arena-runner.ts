/**
 * Arena episode runner (docs/rl-architecture.md sections 5/9).
 *
 * In-process, headless Monopoly Deal episode loop shared by the eval arena
 * (eval-arena.ts) and — later — the wave-2 training worker. Heuristic seats
 * are driven Simulator-style (AIStrategy + JSN-chain counters auto-declined,
 * the same known simplification as the old Simulator). Policy seats are
 * driven through DecisionDriver + InferNetwork with greedy argmax, so the
 * exact action space / masks / observation encoder used in training are the
 * ones evaluated here.
 *
 * The GameEngine constructor auto-draws the opening hand (autoDrawCurrentPlayer),
 * so no explicit kick-off call is needed; engine.draw() is kept as a no-op
 * shim for backward compatibility and handled in the phase branch below.
 *
 * Cycle detection: within an uninterrupted stretch of policy decisions the
 * system (engine + driver + greedy policy) is fully deterministic, so a
 * repeated decision fingerprint proves an infinite loop (e.g. a policy that
 * rearranges a wildcard between two colors forever). Such episodes are
 * declared truncated immediately — the same terminal outcome as hitting the
 * iteration cap (no winner), without burning thousands of forward passes.
 * The fingerprint set is cleared whenever a non-policy step runs, since
 * heuristic seats may be stochastic.
 */

import { GameEngine } from '../../server/src/game/GameEngine.js';
import type { AnyCard } from '@monopoly-deal/shared';
import type { AIStrategy } from '../../server/src/game/ai/types.js';
import { DecisionDriver } from '../../server/src/game/ai/decisions/DecisionDriver.js';
import { payablePool } from '../../server/src/game/ai/decisions/contexts.js';
import {
  IDX_PARAM_CANCEL, IDX_PAY_FINISH, IDX_REARRANGE_SKIP,
  type DecisionInfo, type DecisionPoint,
} from '../../server/src/game/ai/decisions/types.js';
import { encodeState } from './features/FeatureEncoder.js';
import type { InferNetwork } from './infer/InferNetwork.js';

export type SeatSpec =
  | { kind: 'heuristic'; name: string; make: () => AIStrategy }
  | { kind: 'policy'; name: string; net: InferNetwork };

export interface EpisodeResult {
  /** Seat index of the winner, or null if the game did not finish. */
  winnerSeat: number | null;
  turns: number;
  /** True if the iteration cap was hit or the loop stalled (no winner). */
  truncated: boolean;
  /** Number of defensive-fallback / engine-error events (0 in a clean game). */
  errors: number;
}

export interface EpisodeOptions {
  /** Driver-iteration cap per episode (spec section 5: 3000). */
  maxIterations?: number;
  /**
   * When set, Math.random is replaced for the episode lifetime by a seeded
   * PRNG (mulberry32) covering the deck shuffle and heuristic randomness, so
   * two policies evaluated with the same seed sequence face identical
   * shuffles (paired comparison). Restored on every exit path.
   */
  seed?: number;
}

const DEFAULT_MAX_ITERATIONS = 3000;

/** mulberry32 — same PRNG as the training worker episode (episode.ts). */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Feed the full public discard pile to strategies that support it
 * (e.g. HeuristicAI's card counting) — same convention as the old Simulator.
 */
function feedDiscardPile(strategy: AIStrategy, engine: GameEngine): void {
  const s = strategy as AIStrategy & { setDiscardPile?: (cards: AnyCard[]) => void };
  if (typeof s.setDiscardPile === 'function') s.setDiscardPile(engine.getFullDiscardPile());
}

export function playEpisode(seats: SeatSpec[], opts: EpisodeOptions = {}): EpisodeResult {
  if (opts.seed === undefined) return playEpisodeInner(seats, opts);
  const original = Math.random;
  Math.random = mulberry32(opts.seed);
  try {
    return playEpisodeInner(seats, opts);
  } finally {
    Math.random = original;
  }
}

function playEpisodeInner(seats: SeatSpec[], opts: EpisodeOptions = {}): EpisodeResult {
  const maxIterations = opts.maxIterations ?? DEFAULT_MAX_ITERATIONS;
  const players = seats.map((s, i) => ({ id: `p${i}`, name: s.name }));
  const engine = new GameEngine(players);
  const seatOfId = new Map(players.map((p, i) => [p.id, i]));

  const heuristics = new Map<number, AIStrategy>();
  const policies = new Map<number, { driver: DecisionDriver; net: InferNetwork }>();
  seats.forEach((s, i) => {
    if (s.kind === 'heuristic') heuristics.set(i, s.make());
    else policies.set(i, { driver: new DecisionDriver(engine, `p${i}`), net: s.net });
  });

  let errors = 0;
  let iterations = 0;
  let state = engine.getState();
  const policyRunSeen = new Map<string, number>();

  while (state.phase !== 'finished' && iterations < maxIterations) {
    iterations++;
    state = engine.getState();
    if (state.phase === 'finished') break;

    // 1. Policy seats: the first driver with a current decision point acts
    //    (covers turn-action, param, payment, discard, respond — including
    //    JSN-chain counters, which policy seats may play or decline).
    let acted = false;
    for (const [seat, { driver, net }] of policies) {
      const dp = driver.current();
      if (!dp || !dp.mask.some(Boolean)) continue;
      const fp = policyFingerprint(engine, `p${seat}`, dp);
      const seen = (policyRunSeen.get(fp) ?? 0) + 1;
      policyRunSeen.set(fp, seen);
      if (seen >= 3) {
        // Proven deterministic cycle — see header note.
        return { winnerSeat: null, turns: state.turnNumber, truncated: true, errors };
      }
      errors += runPolicyDecision(engine, driver, net, `p${seat}`, dp);
      acted = true;
      break;
    }
    if (acted) continue;
    policyRunSeen.clear(); // a non-policy step is about to run

    // 2. Pending action: heuristic targets respond Simulator-style; JSN-chain
    //    counters from heuristic seats are auto-declined (known simplification,
    //    same as the old Simulator). Policy involvement was handled in step 1.
    const pa = state.pendingAction;
    if (pa) {
      if (pa.jsnChain) {
        const r = engine.respond(pa.jsnChain.awaitingCounterFrom, false);
        if (r.error) { errors++; break; }
        continue;
      }
      let handled = false;
      let stuck = false;
      for (const targetId of pa.targetPlayerIds) {
        if (pa.respondedPlayerIds.includes(targetId)) continue;
        const strategy = heuristics.get(seatOfId.get(targetId)!);
        if (!strategy) {
          // Defensive: policy target with no driver decision — decline (or pay
          // everything if a JSN-less decline is refused) to avoid a stall.
          const r = respondRobust(engine, state, targetId, false, undefined);
          if (r.error) { errors++; stuck = true; }
          handled = true;
          break;
        }
        feedDiscardPile(strategy, engine);
        const response = strategy.chooseResponse(state, engine.getHand(targetId), targetId, pa);
        const r = respondRobust(
          engine, state, targetId,
          response.accept, response.accept ? response.paymentCardIds : undefined,
        );
        if (r.error) { errors++; stuck = true; }
        handled = true;
        break;
      }
      if (stuck || !handled) {
        // Persistent respond failure (or all targets responded but the
        // pendingAction was not cleared): stop rather than livelock.
        if (!handled) errors++;
        break;
      }
      continue;
    }

    // 3. Current-player phase. Draw and forced end-turn apply to any seat;
    //    discard/action decisions belong to heuristic seats (policy seats were
    //    handled in step 1; defensive fallbacks keep the game moving).
    const currentId = state.players[state.currentPlayerIndex].id;
    const seat = seatOfId.get(currentId)!;
    const phase = state.turnPhase;

    if (phase === 'draw') {
      engine.draw(currentId);
      continue;
    }

    if (phase === 'discard') {
      const hand = engine.getHand(currentId);
      const strategy = heuristics.get(seat);
      if (!strategy) {
        if (hand.length > 7) engine.discard(currentId, hand.slice(7).map(c => c.id));
        else engine.endTurn(currentId);
        errors++;
        continue;
      }
      if (hand.length > 7) {
        feedDiscardPile(strategy, engine);
        const ids = strategy.chooseDiscard(hand);
        const r = engine.discard(currentId, ids);
        if (r.error) engine.discard(currentId, hand.slice(7).map(c => c.id));
      }
      continue;
    }

    if (phase === 'action') {
      if (state.actionsRemaining <= 0) {
        engine.endTurn(currentId);
        continue;
      }
      const strategy = heuristics.get(seat);
      if (!strategy) {
        // Defensive: policy seat in action phase with no driver decision.
        engine.endTurn(currentId);
        errors++;
        continue;
      }
      feedDiscardPile(strategy, engine);
      const action = strategy.chooseAction(state, engine.getHand(currentId), currentId);
      if (!action || action.type === 'end-turn') {
        engine.endTurn(currentId);
        continue;
      }
      const r = engine.playCard(currentId, action.cardId, action.opts);
      if (r.error) engine.endTurn(currentId);
      continue;
    }

    break; // unknown phase — stop rather than spin
  }

  state = engine.getState();
  return {
    winnerSeat: state.winnerId ? seatOfId.get(state.winnerId)! : null,
    turns: state.turnNumber,
    truncated: state.phase !== 'finished',
    errors,
  };
}

/**
 * Apply a target's response to a pending action. If the engine rejects the
 * offer (e.g. a heuristic's payment selection violates minimum-payment
 * enforcement, or a JSN-less decline is refused), retry once accepting with
 * every payable card — overpayment is allowed and always satisfies the
 * minimum-payment rule (same retry DecisionDriver uses on payment finish).
 * Returns the final engine result; a persistent error means the caller should
 * stop the episode rather than livelock (the old Simulator spun silently
 * until its iteration cap in this situation).
 */
function respondRobust(
  engine: GameEngine,
  state: ReturnType<GameEngine['getState']>,
  targetId: string,
  accept: boolean,
  paymentCardIds: string[] | undefined,
): { error?: string } {
  let r = engine.respond(targetId, accept, accept ? paymentCardIds : undefined);
  if (r.error) {
    const me = state.players.find(p => p.id === targetId);
    if (me) {
      r = engine.respond(targetId, true, payablePool(me).map(c => c.id));
    }
  }
  return r;
}

/**
 * Fingerprint of a policy decision point: everything the greedy policy's
 * choice depends on (engine state, own hand, discard pile, decision-context
 * descriptor and mask). Used for deterministic-cycle detection.
 */
function policyFingerprint(engine: GameEngine, playerId: string, dp: DecisionPoint): string {
  return JSON.stringify([
    engine.getState(), engine.getHand(playerId), engine.getFullDiscardPile(),
    playerId, dp.kind, dp.paramKind ?? null, dp.activeCardId ?? null,
    dp.amountOwed ?? null, dp.amountPaidSoFar ?? null, dp.paramChainDepth ?? null,
    dp.mask,
  ]);
}

/**
 * Run one greedy-argmax policy decision at the given decision point.
 * Returns the number of defensive fallbacks that were needed (0 = clean).
 */
function runPolicyDecision(
  engine: GameEngine,
  driver: DecisionDriver,
  net: InferNetwork,
  playerId: string,
  dp: DecisionPoint,
): number {
  const info: DecisionInfo = {
    kind: dp.kind,
    activeCardId: dp.activeCardId,
    amountOwed: dp.amountOwed,
    amountPaidSoFar: dp.amountPaidSoFar,
    paramChainDepth: dp.paramChainDepth,
  };
  const obs = encodeState(
    engine.getState(), engine.getHand(playerId), playerId, info,
    engine.getFullDiscardPile(),
  );
  const { probs } = net.forward(obs, dp.mask);
  const idx = net.argmaxAction(probs, dp.mask);

  let fallbacks = 0;
  let res = driver.choose(idx);
  if (res.error) {
    // Defensive fallback 1: first valid action in the mask.
    fallbacks++;
    const first = dp.mask.indexOf(true);
    if (first >= 0 && first !== idx) res = driver.choose(first);
  }
  if (res.error) {
    // Defensive fallback 2: force a state change appropriate to the context.
    fallbacks++;
    switch (dp.kind) {
      case 'turn-action': res = engine.endTurn(playerId); break;
      case 'param': res = driver.choose(IDX_PARAM_CANCEL); break;
      case 'payment': res = driver.choose(IDX_PAY_FINISH); break;
      case 'respond': res = engine.respond(playerId, false); break;
      case 'discard': {
        const hand = engine.getHand(playerId);
        res = hand.length > 0
          ? engine.discard(playerId, [hand[0].id])
          : engine.endTurn(playerId);
        break;
      }
      case 'rearrange': res = driver.choose(IDX_REARRANGE_SKIP); break;
    }
  }
  if (res.error) fallbacks++;
  return fallbacks;
}
