/**
 * Episode runner for the headless stdio worker (docs/rl-architecture.md
 * section 5). In-process GameEngine; the agent seat (player 0) is driven
 * exclusively through DecisionDriver — one `step` applies one action index at
 * the agent's current decision point, then the runner advances the game
 * (opponent seats, pending actions, draw/discard housekeeping) until the
 * agent's next decision point or episode end.
 *
 * Opponent seats:
 * - heuristic ('random'|'easy'|'medium'|'aggressive'|'hoarder'): existing
 *   AIStrategy implementations driven Simulator-style (JSN-chain counters
 *   auto-declined — same known simplification as the old Simulator).
 * - 'policy': DecisionDriver + InferNetwork (argmax) on weights loaded from
 *   `weightsPath` (monopdeal-ppo-v2 JSON, spec section 4) — self-play league.
 *
 * Determinism: `reset.seed` installs a seeded PRNG (mulberry32) as
 * Math.random for the lifetime of the episode, covering the deck shuffle and
 * heuristic-AI randomness (GameEngine has no seed parameter). The original
 * Math.random is restored on close().
 */

import { readFileSync } from 'node:fs';
import type { AnyCard, GameState, PendingAction } from '@monopoly-deal/shared';
import { GameEngine } from '../../../server/src/game/GameEngine.js';
import { DecisionDriver } from '../../../server/src/game/ai/decisions/DecisionDriver.js';
import { payablePool } from '../../../server/src/game/ai/decisions/contexts.js';
import {
  MAX_ACTIONS,
  type DecisionInfo,
  type DecisionPoint,
} from '../../../server/src/game/ai/decisions/types.js';
import type { AIStrategy } from '../../../server/src/game/ai/types.js';
import { RandomAI } from '../../../server/src/game/ai/RandomAI.js';
import { EasyAI } from '../../../server/src/game/ai/EasyAI.js';
import { MediumAI } from '../../../server/src/game/ai/MediumAI.js';
import { AggressiveAI } from '../../../server/src/game/ai/AggressiveAI.js';
import { HoarderAI } from '../../../server/src/game/ai/HoarderAI.js';
import { HeuristicAI } from '../../../server/src/game/ai/HeuristicAI.js';
import { encodeState, FEATURE_SIZE } from '../features/FeatureEncoder.js';
import { InferNetwork } from '../infer/InferNetwork.js';
import { REWARD, RewardTracker } from './rewards.js';

export type HeuristicKind = 'random' | 'easy' | 'medium' | 'aggressive' | 'hoarder' | 'heuristic';

export type OpponentConfig =
  | { kind: HeuristicKind }
  | { kind: 'policy'; weightsPath: string };

export interface ResetConfig {
  seed: number;
  playerCount: number;
  opponents: OpponentConfig[];
}

export interface ObsPacket {
  obs: number[];        // FEATURE_SIZE (288) floats
  mask: boolean[];      // MAX_ACTIONS (128) bools
  reward: number;       // accumulated since the previous packet
  done: boolean;
  info: {
    context: string;    // decision context label, or 'terminal' when done
    winner: boolean | null; // true/false = agent won/lost; null = no winner (truncated)
    turns: number;
    truncated: boolean;
  };
}

export const AGENT_ID = 'agent';
const MAX_ITERATIONS = 3000;   // spec section 5 episode cap
const MAX_POLICY_STEPS = 128;  // driver steps per policy-seat drive call
const STUCK_LIMIT = 8;         // consecutive no-progress iterations before force-progress

/** mulberry32 — same PRNG as scripts/decisions-smoke.ts. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ORIGINAL_RANDOM = Math.random;

type Seat =
  | { kind: 'heuristic'; strategy: AIStrategy }
  | { kind: 'policy'; driver: DecisionDriver; net: InferNetwork };

function contextLabel(dp: DecisionPoint): string {
  return dp.paramKind ? `${dp.kind}/${dp.paramKind}` : dp.kind;
}

function decisionInfoOf(dp: DecisionPoint): DecisionInfo {
  return {
    kind: dp.kind,
    activeCardId: dp.activeCardId,
    amountOwed: dp.amountOwed,
    amountPaidSoFar: dp.amountPaidSoFar,
    paramChainDepth: dp.paramChainDepth,
  };
}

function makeHeuristic(kind: HeuristicKind): AIStrategy {
  switch (kind) {
    case 'random': return new RandomAI();
    case 'easy': return new EasyAI();
    case 'medium': return new MediumAI();
    case 'aggressive': return new AggressiveAI();
    case 'hoarder': return new HoarderAI();
    case 'heuristic': return new HeuristicAI();
  }
}

function stateSignature(state: GameState): string {
  const parts = [
    state.turnNumber, state.currentPlayerIndex, state.turnPhase,
    state.actionsRemaining, state.pendingAction ? 'pa' : '-',
  ];
  for (const p of state.players) {
    parts.push(`${p.handCount}/${p.bank.length}/${p.propertySets.length}`);
  }
  return parts.join('|');
}

export class Episode {
  private readonly engine: GameEngine;
  private readonly agentDriver: DecisionDriver;
  private readonly tracker: RewardTracker;
  private readonly seats = new Map<string, Seat>();
  private iterations = 0;
  /** Iteration cap scaled by player count: 3p/4p games need more driver
   *  iterations per turn (more seats -> more engine mutations per turn), and
   *  the flat 3000 cap truncated ~58% of multi-player games, destroying the
   *  win signal. 2p=3000, 3p=4500, 4p=6000. */
  private readonly maxIterations: number;
  private done = false;
  private truncated = false;
  private lastContext = 'none';
  private closed = false;

  constructor(config: ResetConfig) {
    if (!Number.isInteger(config.playerCount) || config.playerCount < 2 || config.playerCount > 4) {
      throw new Error(`playerCount must be an integer in [2, 4], got ${config.playerCount}`);
    }
    if (!Array.isArray(config.opponents) || config.opponents.length !== config.playerCount - 1) {
      throw new Error(`opponents must list exactly playerCount - 1 (${config.playerCount - 1}) seats`);
    }
    this.maxIterations = Math.round((MAX_ITERATIONS * config.playerCount) / 2);

    // Seeded RNG for the episode lifetime (deck shuffle + heuristic randomness).
    Math.random = mulberry32(typeof config.seed === 'number' ? config.seed : 0);

    const players = [{ id: AGENT_ID, name: 'Agent' }];
    config.opponents.forEach((oc, i) => {
      players.push({ id: `opp${i}`, name: oc.kind === 'policy' ? `policy${i}` : oc.kind });
    });

    this.engine = new GameEngine(players);
    this.agentDriver = new DecisionDriver(this.engine, AGENT_ID);
    this.tracker = new RewardTracker(AGENT_ID);

    config.opponents.forEach((oc, i) => {
      const id = `opp${i}`;
      if (oc.kind === 'policy') {
        let net: InferNetwork;
        try {
          const doc = JSON.parse(readFileSync(oc.weightsPath, 'utf8'));
          net = InferNetwork.fromJSON(doc);
        } catch (err) {
          throw new Error(`failed to load policy weights from '${oc.weightsPath}': ${
            err instanceof Error ? err.message : String(err)}`);
        }
        this.seats.set(id, { kind: 'policy', driver: new DecisionDriver(this.engine, id), net });
      } else {
        this.seats.set(id, { kind: 'heuristic', strategy: makeHeuristic(oc.kind) });
      }
    });

    this.tracker.reset(this.engine.getState());

    // Kick off the initial draw phase with one engine.draw call (a no-op when
    // the constructor already auto-drew — kept per spec section 2.3).
    const s0 = this.engine.getState();
    this.mutate(() => this.engine.draw(s0.players[s0.currentPlayerIndex].id));
  }

  /** Run until the agent's first decision point or episode end; returns the packet. */
  reset(): ObsPacket {
    this.runUntilAgentDecision();
    return this.packet();
  }

  /**
   * Apply `action` at the agent's current decision point, then run until the
   * next agent decision point or episode end. Throws on protocol errors
   * (invalid action, choose failure, episode already finished) — the stdio
   * layer turns these into {type:"error"} lines without advancing the episode.
   */
  step(action: number): ObsPacket {
    if (this.done) throw new Error('episode already finished — send reset for a new episode');
    const dp = this.agentDriver.current();
    if (!dp) throw new Error('no agent decision point available');
    if (!Number.isInteger(action) || action < 0 || action >= MAX_ACTIONS || !dp.mask[action]) {
      throw new Error(`invalid action ${action} for ${contextLabel(dp)} context`);
    }

    const before = this.tracker.snapshot(this.engine.getState(), this.engine.getHand(AGENT_ID));
    const res = this.agentDriver.choose(action);
    if (res.error) {
      throw new Error(`choose(${action}) [${contextLabel(dp)}]: ${res.error}`);
    }
    this.tracker.syncSets(this.engine.getState());
    this.tracker.rewardAgentChoose(
      before, dp, action,
      this.engine.getState(),
      this.engine.getHand(AGENT_ID),
      new Set(this.engine.getFullDiscardPile().map(c => c.id)),
    );
    // Per-decision cost: healthy games are ~55 decisions (negligible cost),
    // stalled games run to the cap and bleed reward (anti stall-farm, see
    // RewardTracker.truncation).
    this.tracker.add(REWARD.step);

    this.runUntilAgentDecision();
    return this.packet();
  }

  /** Restore the original Math.random. Idempotent. */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    Math.random = ORIGINAL_RANDOM;
  }

  // ─── Episode loop ───────────────────────────────────────────────────────

  private runUntilAgentDecision(): void {
    let stuck = 0;
    let lastSig = '';

    while (this.iterations < this.maxIterations) {
      const state = this.engine.getState();
      if (state.phase === 'finished' || state.winnerId) {
        this.finish(false);
        return;
      }
      this.iterations++;

      // Agent decision point? Stop and hand control to the caller.
      const dp = this.agentDriver.current();
      if (dp) {
        this.lastContext = contextLabel(dp);
        return;
      }

      // Livelock guard: force progress if nothing changed for a while.
      const sig = stateSignature(state);
      if (sig === lastSig) {
        if (++stuck >= STUCK_LIMIT) {
          this.forceProgress(state);
          stuck = 0;
          lastSig = stateSignature(this.engine.getState());
        }
      } else {
        stuck = 0;
        lastSig = sig;
      }

      const pa = state.pendingAction;
      if (pa) {
        this.handlePendingAction(state, pa);
        continue;
      }

      const currentId = state.players[state.currentPlayerIndex]?.id;
      if (!currentId) {
        this.finish(true);
        return;
      }

      if (state.turnPhase === 'draw') {
        this.mutate(() => this.engine.draw(currentId));
        continue;
      }

      if (currentId === AGENT_ID) {
        // Agent seat but the driver has no decision point: only exhausted
        // actions or a transient phase can remain. End the turn to progress.
        this.mutate(() => this.engine.endTurn(AGENT_ID));
        continue;
      }

      const seat = this.seats.get(currentId);
      if (!seat) {
        this.finish(true);
        return;
      }

      if (state.turnPhase === 'discard') {
        this.driveDiscard(currentId, seat);
        continue;
      }
      if (state.turnPhase === 'action') {
        if (state.actionsRemaining <= 0) {
          this.mutate(() => this.engine.endTurn(currentId));
          continue;
        }
        this.driveTurnAction(currentId, seat, state);
        continue;
      }
      // 'waiting' or unknown phase — force progress to avoid a livelock.
      this.forceProgress(state);
    }

    this.finish(true);
  }

  private handlePendingAction(state: GameState, pa: PendingAction): void {
    // JSN chain awaiting a counter.
    if (pa.jsnChain) {
      const counterId = pa.jsnChain.awaitingCounterFrom;
      if (counterId === AGENT_ID) return; // defensive — driver would have stopped the loop
      const seat = this.seats.get(counterId);
      if (seat?.kind === 'policy') {
        this.drivePolicySeat(counterId, seat);
      } else {
        // Heuristic seats auto-decline JSN-chain counters (same known
        // simplification as the old Simulator).
        this.mutate(() => this.engine.respond(counterId, false));
      }
      return;
    }

    const targetId = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
    if (!targetId) {
      this.forceProgress(state);
      return;
    }
    if (targetId === AGENT_ID) return; // defensive — driver would have stopped the loop

    const seat = this.seats.get(targetId);
    if (!seat) {
      this.forceProgress(state);
      return;
    }
    if (seat.kind === 'policy') {
      this.drivePolicySeat(targetId, seat);
      return;
    }

    // Heuristic target, Simulator-style.
    const response = seat.strategy.chooseResponse(
      this.engine.getState(), this.engine.getHand(targetId), targetId, pa);
    const r = this.mutate(() => this.engine.respond(
      targetId, response.accept, response.accept ? response.paymentCardIds : undefined));
    if (r.error) {
      // Retry once with every payable card so the game cannot stall on a
      // heuristic under-payment (engine minimum-payment enforcement).
      const me = this.engine.getState().players.find(p => p.id === targetId);
      if (me) {
        const allIds = payablePool(me).map(c => c.id);
        this.mutate(() => this.engine.respond(targetId, true, allIds));
      }
    }
  }

  private driveTurnAction(currentId: string, seat: Seat, state: GameState): void {
    if (seat.kind === 'policy') {
      this.drivePolicySeat(currentId, seat);
      return;
    }
    const hand = this.engine.getHand(currentId);
    const action = seat.strategy.chooseAction(state, hand, currentId);
    if (!action || action.type === 'end-turn') {
      this.mutate(() => this.engine.endTurn(currentId));
      return;
    }
    const r = this.mutate(() => this.engine.playCard(currentId, action.cardId, action.opts));
    if (r.error) {
      this.mutate(() => this.engine.endTurn(currentId));
    }
  }

  private driveDiscard(currentId: string, seat: Seat): void {
    const hand = this.engine.getHand(currentId);
    if (hand.length <= 7) return; // defensive — stuck guard force-progresses
    if (seat.kind === 'policy') {
      this.drivePolicySeat(currentId, seat);
      return;
    }
    const ids = seat.strategy.chooseDiscard(hand);
    const r = this.mutate(() => this.engine.discard(currentId, ids));
    if (r.error) {
      const fallback = hand.slice(7).map(c => c.id);
      this.mutate(() => this.engine.discard(currentId, fallback));
    }
  }

  /**
   * Drive a policy seat through its DecisionDriver with InferNetwork argmax
   * until the seat has no decision point (whole param chains, payment
   * selections and respond contexts resolve inside this call).
   */
  private drivePolicySeat(playerId: string, seat: { driver: DecisionDriver; net: InferNetwork }): void {
    for (let step = 0; step < MAX_POLICY_STEPS; step++) {
      const dp = seat.driver.current();
      if (!dp) return;
      const state = this.engine.getState();
      const hand = this.engine.getHand(playerId);
      const obs = encodeState(state, hand, playerId, decisionInfoOf(dp), this.engine.getFullDiscardPile());
      const { probs } = seat.net.forward(obs, dp.mask);
      let idx: number;
      try {
        idx = seat.net.argmaxAction(probs, dp.mask);
      } catch {
        this.forceProgress(state);
        return;
      }
      const res = this.mutate(() => seat.driver.choose(idx));
      if (res.error) {
        // Policy picked an action the engine rejected — force progress rather
        // than livelock (defensive; masks should prevent this).
        this.forceProgress(this.engine.getState());
        return;
      }
    }
    this.forceProgress(this.engine.getState());
  }

  /** Defensive progress maker for stuck states (never expected in practice). */
  private forceProgress(state: GameState): void {
    const pa = state.pendingAction;
    if (pa) {
      if (pa.jsnChain) {
        this.mutate(() => this.engine.respond(pa.jsnChain!.awaitingCounterFrom, false));
        return;
      }
      const targetId = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
      if (targetId) {
        this.mutate(() => this.engine.respond(targetId, false));
        return;
      }
    }
    const currentId = state.players[state.currentPlayerIndex]?.id;
    if (currentId) this.mutate(() => this.engine.endTurn(currentId));
  }

  /** Run one engine mutation and sync complete-set reward deltas afterwards. */
  private mutate<T>(fn: () => T): T {
    const r = fn();
    this.tracker.syncSets(this.engine.getState());
    return r;
  }

  private finish(truncated: boolean): void {
    if (this.done) return;
    this.done = true;
    this.truncated = truncated;
    const state = this.engine.getState();
    if (state.winnerId) this.tracker.terminal(state);
    else if (truncated) this.tracker.truncation();
  }

  // ─── Observation packet ─────────────────────────────────────────────────

  private packet(): ObsPacket {
    const state = this.engine.getState();
    const dp = this.done ? null : this.agentDriver.current();

    let obs: number[];
    let mask: boolean[];
    if (dp) {
      const hand = this.engine.getHand(AGENT_ID);
      const features = encodeState(
        state, hand, AGENT_ID, decisionInfoOf(dp), this.engine.getFullDiscardPile());
      obs = Array.from(features);
      mask = [...dp.mask];
      this.lastContext = contextLabel(dp);
    } else {
      obs = new Array<number>(FEATURE_SIZE).fill(0);
      mask = new Array<boolean>(MAX_ACTIONS).fill(false);
    }

    return {
      obs,
      mask,
      reward: this.tracker.consume(),
      done: this.done,
      info: {
        context: this.done ? 'terminal' : this.lastContext,
        winner: state.winnerId ? state.winnerId === AGENT_ID : null,
        turns: state.turnNumber,
        truncated: this.truncated,
      },
    };
  }
}
