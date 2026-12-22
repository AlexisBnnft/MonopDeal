/**
 * record.ts — in-process behavior-cloning data recorder.
 *
 * Runs full Monopoly Deal games (2-player and 4-player mix) where ONE seat is
 * a teacher (HeuristicAI, legacy HardAI loading the old Elo-1519
 * best-model.json, or a heuristic: MediumAI / HoarderAI / AggressiveAI) and
 * the other seats are heuristics driven Simulator-style. Strategies that
 * support card counting (HeuristicAI) are fed the full public discard pile
 * before every decision, mirroring Simulator.feedDiscardPile. Every teacher decision is replayed
 * through the NEW DecisionDriver primitive action space (128 actions) via
 * ActionMapper, and each primitive step records:
 *
 *   obs    — encodeState(...) 288 floats (new FeatureEncoder, with the
 *            DecisionPoint's decisionInfo) BEFORE the step is applied
 *   mask   — the DecisionPoint's valid-action mask (128 bools)
 *   action — the mapped global action index (0..127)
 *
 * Output (binary dataset, little-endian):
 *   format v1 (default): obs.f32 (N*288) / actions.i32 (N) / masks.u8 (N*128)
 *   format v3 (--format v3, candidate-centric — docs/architecture-v3.md):
 *     ctx.f32 (N*97) / cards.f32 + card-off.i32 (ragged) /
 *     cands.f32 + cand-off.i32 (ragged) / cand-idx.i32 / actions.i32
 *   meta.json   {count, teachers, games, skipped, ...}
 *
 * CLI:
 *   npx -y tsx packages/ai/src/distill/record.ts \
 *     --games 2000 --out packages/ai/data/demos --teacher mix [--format v1|v3]
 *
 * Known simplifications (consistent with the old Simulator and the new
 * worker, docs/rl-architecture.md section 5):
 *   - JSN-chain counters are auto-declined for every seat (teachers were
 *     themselves trained under this rule), so no counter decisions appear.
 *   - Rearrange (Fix 10): strategies opting in via chooseRearrange are asked
 *     before every action-phase decision, mirroring Simulator.ts. Opponent
 *     moves are applied directly (not recorded); teacher moves go through the
 *     DecisionDriver and ARE recorded as primitive sequences (31/82+i/32+k),
 *     with the mode-exit skip (81) recorded when the teacher stops.
 *   - Macro atomicity: a teacher macro's recorded steps are buffered and only
 *     flushed to the dataset if the macro completes cleanly. Macros the
 *     engine rejects at commit (aligned-engine rules the primitive space
 *     cannot express, e.g. rule-7.4 rents on multicolor-wildcard-only sets,
 *     wasted Deal Breakers, orphan steals) are counted as skipped and leave
 *     NO partial records behind.
 *   - The legacy HardAI wrapper does not expose setDiscardPile, so the old
 *     PPO teacher runs without discard-pile card-counting features (same as
 *     the old Simulator's treatment of HardAI). HeuristicAI IS fed the full
 *     discard pile, matching how the Simulator drives it.
 *   - Observations are encoded WITHOUT the discard pile, matching
 *     DriverPolicyStrategy (the new stack's live-play path).
 *   - The deck shuffle is not seeded (GameEngine uses Math.random).
 */

import { closeSync, existsSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'fs';
import { dirname, join, resolve } from 'path';
import { fileURLToPath } from 'url';
import { endianness } from 'os';
import type { AnyCard, GameState, PendingAction } from '@monopoly-deal/shared';
import { GameEngine } from '../../../server/src/game/GameEngine.js';
import { DecisionDriver } from '../../../server/src/game/ai/decisions/DecisionDriver.js';
import { payablePool } from '../../../server/src/game/ai/decisions/contexts.js';
import { MAX_ACTIONS, IDX_REARRANGE_SKIP, type DecisionPoint } from '../../../server/src/game/ai/decisions/types.js';
import type { AIStrategy } from '../../../server/src/game/ai/types.js';
import { HardAI } from '../../../server/src/game/ai/HardAI.js';
import { MediumAI } from '../../../server/src/game/ai/MediumAI.js';
import { HoarderAI } from '../../../server/src/game/ai/HoarderAI.js';
import { AggressiveAI } from '../../../server/src/game/ai/AggressiveAI.js';
import { EasyAI } from '../../../server/src/game/ai/EasyAI.js';
import { HeuristicAI } from '../../../server/src/game/ai/HeuristicAI.js';
import { encodeState, FEATURE_SIZE } from '../features/FeatureEncoder.js';
import { encodeV3, CTX_RAW, CARD_RAW, CAND_RAW, type V3Obs } from '../features/CandidateEncoder.js';
import type { DemoFormat, StepRecord } from './demoFormat.js';
export type { DemoFormat, StepRecord } from './demoFormat.js';
import {
  ActionMapper, decisionInfoOf, intentFromAction, intentFromDiscard, intentFromResponse,
  intentFromRearrange,
  type MapResult, type TeacherIntent,
} from './mapAction.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

// ─── Teachers / opponents ──────────────────────────────────────────────────

export type TeacherKind = 'hard' | 'medium' | 'hoarder' | 'aggressive' | 'heuristic';
const TEACHER_ROTATION: TeacherKind[] = ['hard', 'medium', 'hoarder', 'aggressive', 'heuristic'];
const TEACHER_KINDS: TeacherKind[] = ['hard', 'medium', 'hoarder', 'aggressive', 'heuristic'];

const teacherCache = new Map<TeacherKind, AIStrategy>();

function makeTeacher(kind: TeacherKind): AIStrategy {
  // HeuristicAI is stateful (card counting over the discard pile + last-seen
  // state for chooseDiscard), so it gets a fresh instance per game; the other
  // teachers are stateless (or, for HardAI, expensive to construct) and cached.
  if (kind === 'heuristic') return new HeuristicAI();
  let t = teacherCache.get(kind);
  if (!t) {
    switch (kind) {
      case 'hard': t = new HardAI(); break;
      case 'medium': t = new MediumAI(); break;
      case 'hoarder': t = new HoarderAI(); break;
      case 'aggressive': t = new AggressiveAI(); break;
    }
    teacherCache.set(kind, t);
  }
  return t;
}

function makeOpponent(gameIdx: number, seat: number): AIStrategy {
  const pool = [MediumAI, AggressiveAI, HoarderAI, EasyAI];
  const Ctor = pool[(gameIdx + seat) % pool.length];
  return new Ctor();
}

/** True if the legacy Elo-1519 model is present and loadable by HardAI. */
function hardModelAvailable(): boolean {
  const p = resolve(__dirname, '../../data/best-model.json');
  try {
    if (!existsSync(p)) return false;
    const raw = JSON.parse(readFileSync(p, 'utf-8'));
    return raw?.algorithm === 'ppo' && !!raw?.weights;
  } catch {
    return false;
  }
}

// ─── Engine-side fallbacks (keep the game alive when a macro cannot be
// ─── mapped; the affected decision is counted as skipped, not recorded) ────

/** Feed the full public discard pile to strategies that support card
 *  counting (HeuristicAI, PPOStrategy), mirroring Simulator.feedDiscardPile.
 *  Strategies without setDiscardPile (incl. the HardAI wrapper) are skipped. */
function feedDiscardPile(engine: GameEngine, strategy: AIStrategy): void {
  const s = strategy as AIStrategy & { setDiscardPile?: (cards: AnyCard[]) => void };
  if (typeof s.setDiscardPile === 'function') s.setDiscardPile(engine.getFullDiscardPile());
}

function fallbackRespond(engine: GameEngine, playerId: string): { error?: string } {
  const me = engine.getState().players.find(p => p.id === playerId);
  if (!me) return { error: 'player not found' };
  // Accept, paying with every payable card (always satisfies minimum payment).
  const pool = payablePool(me).map(c => c.id);
  let r = engine.respond(playerId, true, pool);
  if (r.error) r = engine.respond(playerId, true, []); // works when total value is 0
  return r;
}

function heuristicRespond(
  engine: GameEngine, strategy: AIStrategy, targetId: string,
  pa: PendingAction, state: GameState,
): { error?: string } {
  const hand = engine.getHand(targetId);
  feedDiscardPile(engine, strategy);
  const response = strategy.chooseResponse(state, hand, targetId, pa);
  let r = engine.respond(targetId, response.accept, response.accept ? response.paymentCardIds : undefined);
  if (r.error) r = fallbackRespond(engine, targetId);
  return r;
}

function fallbackDiscard(engine: GameEngine, playerId: string): { error?: string } {
  const hand = engine.getHand(playerId);
  const excess = hand.length - 7;
  if (excess <= 0) return engine.discard(playerId, []);
  const ids = [...hand].sort((a, b) => a.value - b.value).slice(0, excess).map(c => c.id);
  let r = engine.discard(playerId, ids);
  if (r.error) r = engine.discard(playerId, hand.slice(7).map(c => c.id));
  return r;
}

// ─── One game ──────────────────────────────────────────────────────────────

export interface GameStats {
  decisions: number;
  macros: number;
  skipped: number;
  adjusted: number;
  truncated: boolean;
  winnerId: string | null;
  teacherWon: boolean;
  turns: number;
  skipReasons: Record<string, number>;
}

const MAX_ITERATIONS = 3000;

export function playOneGame(opts: {
  gameIdx: number;
  playerCount: number;
  teacherKind: TeacherKind;
  teacherSeat: number;
  format: DemoFormat;
  onRecord: (rec: StepRecord) => void;
}): GameStats {
  const { gameIdx, playerCount, teacherKind, teacherSeat, format, onRecord } = opts;
  const players = Array.from({ length: playerCount }, (_, i) => ({ id: `p${i}`, name: `P${i}` }));
  const engine = new GameEngine(players);
  const teacherId = players[teacherSeat].id;
  const teacher = makeTeacher(teacherKind);
  const opponents = new Map<string, AIStrategy>();
  for (let i = 0; i < playerCount; i++) {
    if (i !== teacherSeat) opponents.set(players[i].id, makeOpponent(gameIdx, i));
  }
  const driver = new DecisionDriver(engine, teacherId);
  const mapper = new ActionMapper(driver, engine, teacherId);

  const stats: GameStats = {
    decisions: 0, macros: 0, skipped: 0, adjusted: 0,
    truncated: false, winnerId: null, teacherWon: false, turns: 0, skipReasons: {},
  };

  const noteSkip = (res: { error?: string }) => {
    stats.skipped++;
    const reason = res.error ?? 'unknown';
    stats.skipReasons[reason] = (stats.skipReasons[reason] ?? 0) + 1;
  };

  // Recorded steps go through a sink: normally straight to onRecord, but
  // during a macro they are buffered and only flushed if the macro completes
  // cleanly. A failed macro (e.g. an engine-rejected play such as a rule-7.4
  // rent on a multicolor-wildcard-only set, a wasted Deal Breaker, or an
  // orphan steal the primitive space cannot express) must not leave polluted
  // prefix steps in the dataset.
  let stepSink: StepRecord[] | null = null;
  const onStep = (dp: DecisionPoint, index: number) => {
    const st = engine.getState();
    const hand = engine.getHand(teacherId);
    const rec: StepRecord = format === 'v3'
      ? { format: 'v3', enc: encodeV3(st, hand, teacherId, dp, engine.getFullDiscardPile()), action: index }
      : {
          format: 'v1',
          obs: encodeState(st, hand, teacherId, decisionInfoOf(dp), engine.getFullDiscardPile()),
          mask: dp.mask,
          action: index,
        };
    if (stepSink) {
      stepSink.push(rec);
    } else {
      onRecord(rec);
      stats.decisions++;
    }
  };

  const applyMacro = (intent: TeacherIntent): MapResult => {
    const buf: StepRecord[] = [];
    const prev = stepSink;
    stepSink = buf;
    let res: MapResult;
    try {
      res = mapper.apply(intent, onStep);
    } finally {
      stepSink = prev;
    }
    if (res.ok) {
      for (const r of buf) {
        onRecord(r);
        stats.decisions++;
      }
    }
    return res;
  };

  let iterations = 0;
  while (iterations++ < MAX_ITERATIONS) {
    let state = engine.getState();
    if (state.phase === 'finished') break;
    const pa = state.pendingAction;

    if (pa) {
      if (pa.jsnChain) {
        // Auto-decline JSN-chain counters for every seat (see header note).
        const r = engine.respond(pa.jsnChain.awaitingCounterFrom, false);
        if (r.error) { stats.truncated = true; break; }
        continue;
      }
      const targetId = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
      if (!targetId) { stats.truncated = true; break; }
      if (targetId === teacherId) {
        stats.macros++;
        const hand = engine.getHand(teacherId);
        feedDiscardPile(engine, teacher);
        const response = teacher.chooseResponse(state, hand, teacherId, pa);
        const res = applyMacro(intentFromResponse(response));
        if (res.adjusted) stats.adjusted++;
        if (!res.ok) {
          noteSkip(res);
          const r = fallbackRespond(engine, teacherId);
          if (r.error) { stats.truncated = true; break; }
        }
      } else {
        const r = heuristicRespond(engine, opponents.get(targetId)!, targetId, pa, state);
        if (r.error) { stats.truncated = true; break; }
      }
      continue;
    }

    const currentId = state.players[state.currentPlayerIndex].id;
    const hand = engine.getHand(currentId);

    if (currentId === teacherId) {
      let dp = driver.current();

      // ── Rearrange block (mirrors Simulator.ts: chooseRearrange is asked
      // ── before every action-phase decision, looping until no move). Teacher
      // ── moves are driven through the DecisionDriver so they are RECORDED as
      // ── primitive sequences (31 enter -> 82+i wildcard -> 32+k color -> 81
      // ── skip); the engine calls are identical to Simulator's direct ones.
      if (teacher.chooseRearrange && dp && (dp.kind === 'turn-action' || dp.kind === 'rearrange')) {
        for (let r = 0; r < 5; r++) {
          const st = engine.getState();
          if (st.phase === 'finished') break;
          const d = driver.current();
          if (!d || (d.kind !== 'turn-action' && d.kind !== 'rearrange')) break;
          // NB: Simulator does not feed the discard pile before chooseRearrange.
          const moves = teacher.chooseRearrange(st, engine.getHand(teacherId), teacherId);
          if (!moves || moves.length === 0) break;
          stats.macros++;
          const res = applyMacro(intentFromRearrange(moves[0]));
          if (res.adjusted) stats.adjusted++;
          if (!res.ok) {
            noteSkip(res);
            break;
          }
        }
        // Exit rearrange mode if we entered it — a recorded primitive decision
        // (the policy must learn to leave rearrange mode before acting).
        const d2 = driver.current();
        if (d2 && d2.kind === 'rearrange' && d2.mask[IDX_REARRANGE_SKIP]) {
          onStep(d2, IDX_REARRANGE_SKIP);
          driver.choose(IDX_REARRANGE_SKIP);
        }
        dp = driver.current();
        // Rearranges mutated the table — re-fetch before chooseAction uses it
        // (mirrors Simulator.ts re-fetching state after its rearrange block).
        state = engine.getState();
      }

      if (dp && dp.kind === 'discard') {
        stats.macros++;
        feedDiscardPile(engine, teacher);
        const ids = teacher.chooseDiscard(hand);
        const res = applyMacro(intentFromDiscard(ids));
        if (res.adjusted) stats.adjusted++;
        if (!res.ok) {
          noteSkip(res);
          const r = fallbackDiscard(engine, teacherId);
          if (r.error) { stats.truncated = true; break; }
        }
        continue;
      }
      if (dp && dp.kind === 'turn-action') {
        stats.macros++;
        feedDiscardPile(engine, teacher);
        const action = teacher.chooseAction(state, hand, teacherId);
        const res = applyMacro(intentFromAction(action));
        if (res.adjusted) stats.adjusted++;
        if (!res.ok) {
          noteSkip(res);
          const dp2 = driver.current();
          if (dp2 && dp2.kind === 'turn-action' && dp2.mask[0]) driver.choose(0);
          else engine.endTurn(teacherId);
        }
        continue;
      }
      // No driver decision point: actions exhausted or a transitional phase.
      if (state.turnPhase === 'action') { engine.endTurn(teacherId); continue; }
      if (state.turnPhase === 'draw') { engine.draw(teacherId); continue; }
      if (state.turnPhase === 'discard') {
        // Defensive: the driver should have surfaced a discard point.
        stats.macros++;
        noteSkip({ error: 'discard phase without driver discard point' });
        const r = fallbackDiscard(engine, teacherId);
        if (r.error) { stats.truncated = true; break; }
        continue;
      }
      stats.truncated = true;
      break; // 'waiting' — stuck
    }

    // Heuristic seat, driven Simulator-style directly on the engine.
    const strategy = opponents.get(currentId)!;
    if (state.turnPhase === 'draw') { engine.draw(currentId); continue; }
    if (state.turnPhase === 'discard') {
      if (hand.length > 7) {
        feedDiscardPile(engine, strategy);
        const ids = strategy.chooseDiscard(hand);
        let r = engine.discard(currentId, ids);
        if (r.error) r = engine.discard(currentId, hand.slice(7).map(c => c.id));
        if (r.error) { stats.truncated = true; break; }
      } else {
        const r = engine.discard(currentId, []);
        if (r.error) { stats.truncated = true; break; }
      }
      continue;
    }
    if (state.turnPhase === 'action') {
      if (state.actionsRemaining <= 0) { engine.endTurn(currentId); continue; }
      // Optional free wildcard rearrangement (engine rule Fix 10) — verbatim
      // mirror of Simulator.ts: loop chooseRearrange until no move, direct
      // engine.rearrange calls (opponent decisions are not recorded).
      if (strategy.chooseRearrange) {
        for (let r = 0; r < 5; r++) {
          const st = engine.getState();
          if (st.phase === 'finished') break;
          const moves = strategy.chooseRearrange(st, engine.getHand(currentId), currentId);
          if (!moves || moves.length === 0) break;
          const rearranged = engine.rearrange(currentId, moves[0].cardId, moves[0].toColor);
          if (rearranged.error) break;
        }
        state = engine.getState();
        if (state.phase === 'finished') continue;
      }
      feedDiscardPile(engine, strategy);
      const action = strategy.chooseAction(state, hand, currentId);
      if (!action || action.type === 'end-turn') { engine.endTurn(currentId); continue; }
      const r = engine.playCard(currentId, action.cardId, action.opts);
      if (r.error) engine.endTurn(currentId);
      continue;
    }
    stats.truncated = true;
    break;
  }

  const finalState = engine.getState();
  stats.winnerId = finalState.winnerId ?? null;
  stats.teacherWon = finalState.winnerId === teacherId;
  stats.turns = finalState.turnNumber;
  if (iterations >= MAX_ITERATIONS) stats.truncated = true;
  return stats;
}

// ─── CLI ───────────────────────────────────────────────────────────────────

interface CliArgs {
  games: number;
  out: string;
  teacher: TeacherKind | 'mix';
  format: DemoFormat;
}

function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    games: 200,
    out: resolve(__dirname, '../../data/demos'),
    teacher: 'mix',
    format: 'v1',
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const eq = a.indexOf('=');
    const key = eq >= 0 ? a.slice(0, eq) : a;
    const val = eq >= 0 ? a.slice(eq + 1) : argv[++i];
    switch (key) {
      case '--games': args.games = Math.max(1, parseInt(val, 10) || 200); break;
      case '--out': args.out = resolve(val); break;
      case '--format':
        if (val === 'v1' || val === 'v3') args.format = val;
        else throw new Error(`Unknown --format '${val}' (expected v1|v3)`);
        break;
      case '--teacher':
        if (val === 'mix' || TEACHER_KINDS.includes(val as TeacherKind)) {
          args.teacher = val as CliArgs['teacher'];
        } else {
          throw new Error(`Unknown --teacher '${val}' (expected hard|medium|hoarder|aggressive|heuristic|mix)`);
        }
        break;
      case '--help':
        console.log('usage: record.ts [--games N] [--out DIR] [--teacher hard|medium|hoarder|aggressive|heuristic|mix] [--format v1|v3]');
        process.exit(0);
        break;
      default:
        throw new Error(`Unknown argument '${a}'`);
    }
  }
  return args;
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  if (endianness() !== 'LE') {
    throw new Error('record.ts writes little-endian binary and requires an LE platform');
  }
  if ((args.teacher === 'hard' || args.teacher === 'mix') && !hardModelAvailable()) {
    console.warn('[record] WARNING: packages/ai/data/best-model.json (old ppo format) not found/' +
      'loadable — HardAI will silently fall back to MediumAI for hard-teacher games.');
  }

  mkdirSync(args.out, { recursive: true });
  const isV3 = args.format === 'v3';
  // v1 files
  const obsFd = isV3 ? -1 : openSync(join(args.out, 'obs.f32'), 'w');
  const maskFd = isV3 ? -1 : openSync(join(args.out, 'masks.u8'), 'w');
  // v3 files
  const ctxFd = isV3 ? openSync(join(args.out, 'ctx.f32'), 'w') : -1;
  const cardsFd = isV3 ? openSync(join(args.out, 'cards.f32'), 'w') : -1;
  const candsFd = isV3 ? openSync(join(args.out, 'cands.f32'), 'w') : -1;
  const candIdxFd = isV3 ? openSync(join(args.out, 'cand-idx.i32'), 'w') : -1;
  const actFd = openSync(join(args.out, 'actions.i32'), 'w');
  // v3 ragged offsets, accumulated in memory and written at the end.
  // cardsWritten/candsWritten are ABSOLUTE cumulative counts across all games
  // (the offsets must be dataset-global, not per-game).
  const cardOffsets: number[] = isV3 ? [0] : [];
  const candOffsets: number[] = isV3 ? [0] : [];
  let cardsWritten = 0;
  let candsWritten = 0;

  const perTeacherDecisions: Record<string, number> = {};
  const perTeacherMacros: Record<string, number> = {};
  for (const k of TEACHER_KINDS) { perTeacherDecisions[k] = 0; perTeacherMacros[k] = 0; }
  const playerCounts: Record<string, number> = { '2': 0, '4': 0 };
  let totalDecisions = 0;
  let totalMacros = 0;
  let totalSkipped = 0;
  let totalAdjusted = 0;
  let truncatedGames = 0;
  let teacherWins = 0;
  let decidedGames = 0;
  const skipReasons: Record<string, number> = {};

  const t0 = Date.now();
  for (let g = 0; g < args.games; g++) {
    const playerCount = g % 2 === 0 ? 2 : 4;
    const teacherKind: TeacherKind = args.teacher === 'mix'
      ? TEACHER_ROTATION[g % TEACHER_ROTATION.length]
      : args.teacher;
    const teacherSeat = g % playerCount;
    playerCounts[String(playerCount)]++;

    const recBuf: StepRecord[] = [];

    const stats = playOneGame({
      gameIdx: g, playerCount, teacherKind, teacherSeat,
      format: args.format,
      onRecord: (rec) => { recBuf.push(rec); },
    });

    const n = recBuf.length;
    if (n > 0) {
      const acts = new Int32Array(n);
      if (isV3) {
        let cardTotal = 0;
        let candTotal = 0;
        for (const r of recBuf) {
          if (r.format !== 'v3') throw new Error('record: format mismatch in buffer');
          cardTotal += r.enc.nCards;
          candTotal += r.enc.nCands;
        }
        const ctxArr = new Float32Array(n * CTX_RAW);
        const cardsArr = new Float32Array(cardTotal * CARD_RAW);
        const candsArr = new Float32Array(candTotal * CAND_RAW);
        const candIdxArr = new Int32Array(candTotal);
        let co = 0;
        let ko = 0;
        for (let i = 0; i < n; i++) {
          const r = recBuf[i] as { format: 'v3'; enc: V3Obs; action: number };
          ctxArr.set(r.enc.ctx, i * CTX_RAW);
          cardsArr.set(r.enc.cards, co);
          candsArr.set(r.enc.cands, ko * CAND_RAW);
          candIdxArr.set(r.enc.candIdx, ko);
          acts[i] = r.action;
          co += r.enc.cards.length;
          ko += r.enc.nCands;
          cardsWritten += r.enc.nCards;
          candsWritten += r.enc.nCands;
          cardOffsets.push(cardsWritten);
          candOffsets.push(candsWritten);
        }
        writeSync(ctxFd, Buffer.from(ctxArr.buffer, ctxArr.byteOffset, ctxArr.byteLength));
        writeSync(cardsFd, Buffer.from(cardsArr.buffer, cardsArr.byteOffset, cardsArr.byteLength));
        writeSync(candsFd, Buffer.from(candsArr.buffer, candsArr.byteOffset, candsArr.byteLength));
        writeSync(candIdxFd, Buffer.from(candIdxArr.buffer, candIdxArr.byteOffset, candIdxArr.byteLength));
      } else {
        const obs = new Float32Array(n * FEATURE_SIZE);
        const masks = new Uint8Array(n * MAX_ACTIONS);
        for (let i = 0; i < n; i++) {
          const r = recBuf[i] as { format: 'v1'; obs: Float32Array; mask: boolean[]; action: number };
          obs.set(r.obs, i * FEATURE_SIZE);
          acts[i] = r.action;
          for (let j = 0; j < MAX_ACTIONS; j++) masks[i * MAX_ACTIONS + j] = r.mask[j] ? 1 : 0;
        }
        writeSync(obsFd, Buffer.from(obs.buffer, obs.byteOffset, obs.byteLength));
        writeSync(maskFd, Buffer.from(masks.buffer, masks.byteOffset, masks.byteLength));
      }
      writeSync(actFd, Buffer.from(acts.buffer, acts.byteOffset, acts.byteLength));
    }

    totalDecisions += stats.decisions;
    totalMacros += stats.macros;
    totalSkipped += stats.skipped;
    totalAdjusted += stats.adjusted;
    perTeacherDecisions[teacherKind] += stats.decisions;
    perTeacherMacros[teacherKind] += stats.macros;
    if (stats.truncated) truncatedGames++;
    if (stats.winnerId) { decidedGames++; if (stats.teacherWon) teacherWins++; }
    for (const [reason, count] of Object.entries(stats.skipReasons)) {
      skipReasons[reason] = (skipReasons[reason] ?? 0) + count;
    }

    if ((g + 1) % 25 === 0 || g === args.games - 1) {
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      console.log(`[record] ${g + 1}/${args.games} games | decisions=${totalDecisions} ` +
        `skipped=${totalSkipped} adjusted=${totalAdjusted} truncated=${truncatedGames} (${elapsed}s)`);
    }
  }

  if (isV3) {
    closeSync(ctxFd);
    closeSync(cardsFd);
    closeSync(candsFd);
    closeSync(candIdxFd);
    writeFileSync(join(args.out, 'card-off.i32'), Buffer.from(Int32Array.from(cardOffsets).buffer));
    writeFileSync(join(args.out, 'cand-off.i32'), Buffer.from(Int32Array.from(candOffsets).buffer));
  } else {
    closeSync(obsFd);
    closeSync(maskFd);
  }
  closeSync(actFd);

  const meta = {
    format: isV3 ? 'monopdeal-demos-v3' : 'monopdeal-demos-v1',
    createdAt: new Date().toISOString(),
    command: `record.ts --games ${args.games} --out ${args.out} --teacher ${args.teacher} --format ${args.format}`,
    count: totalDecisions,
    maxActions: MAX_ACTIONS,
    ...(isV3
      ? {
          cardRaw: CARD_RAW,
          ctxRaw: CTX_RAW,
          candRaw: CAND_RAW,
          files: {
            ctx: `ctx.f32 — little-endian float32, count*${CTX_RAW}`,
            cards: `cards.f32 — float32, totalCards*${CARD_RAW} (ragged)`,
            cardOffsets: 'card-off.i32 — int32, count+1 cumulative card offsets',
            cands: `cands.f32 — float32, totalCands*${CAND_RAW} (ragged)`,
            candOffsets: 'cand-off.i32 — int32, count+1 cumulative candidate offsets',
            candIdx: 'cand-idx.i32 — int32, totalCands primitive action indices',
            actions: 'actions.i32 — little-endian int32, count',
          },
        }
      : {
          featureSize: FEATURE_SIZE,
          files: {
            obs: 'obs.f32 — little-endian float32, count*288',
            actions: 'actions.i32 — little-endian int32, count',
            masks: 'masks.u8 — uint8, count*128 (1 = valid action)',
          },
        }),
    games: args.games,
    playerCounts,
    teachers: perTeacherDecisions,
    teacherMacros: perTeacherMacros,
    skipped: totalSkipped,
    skipReasons,
    adjusted: totalAdjusted,
    skipRate: totalMacros > 0 ? totalSkipped / totalMacros : 0,
    truncatedGames,
    decidedGames,
    teacherWins,
  };
  writeFileSync(join(args.out, 'meta.json'), JSON.stringify(meta, null, 2));

  console.log('\n[record] done.');
  console.log(`  dataset           : ${args.out}`);
  console.log(`  format            : ${meta.format}`);
  console.log(`  decisions (N)     : ${totalDecisions}`);
  console.log(`  teacher macros    : ${totalMacros}`);
  console.log(`  skipped macros    : ${totalSkipped} (skip rate ${(meta.skipRate * 100).toFixed(2)}%)`);
  console.log(`  adjusted macros   : ${totalAdjusted}`);
  console.log(`  truncated games   : ${truncatedGames}/${args.games}`);
  console.log(`  teacher wins      : ${teacherWins}/${decidedGames} decided games`);
  console.log('  per-teacher decisions:', JSON.stringify(perTeacherDecisions));
  if (totalSkipped > 0) console.log('  skip reasons       :', JSON.stringify(skipReasons));
}

main();
