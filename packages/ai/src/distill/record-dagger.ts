/**
 * record-dagger.ts — DAgger-style dataset recorder (behavior cloning iteration).
 *
 * The STUDENT (a monopdeal-ppo-v2 policy, greedy argmax via DecisionDriver +
 * InferNetwork — same driving as arena deployment) occupies one seat and ACTS.
 * At each of the student's macro-boundary decision points (turn-action /
 * respond / discard), the teacher (improved HeuristicAI) is queried for the
 * action it would take in that exact state, mapped to the primitive action
 * index via ActionMapper.label() — WITHOUT applying anything to the engine.
 * Each labeled step records (obs, mask, teacherLabel). The student's own
 * argmax action is then applied, so the visited state distribution is the
 * student's — that is what makes this DAgger rather than plain BC: it fixes
 * the compounding-error gap of plain behavior cloning (student val acc ~75%
 * but ~30% win rate vs teacher, with argmax cycles).
 *
 * Mid-chain decision points (param / payment / rearrange) are not labeled
 * (counted as chainSteps): the teacher thinks in macros, and those mechanical
 * steps are already covered by the regular teacher demos (record.ts).
 *
 * Output: same binary format as record.ts (obs.f32 / actions.i32 / masks.u8
 * + meta.json, format "monopdeal-demos-v1"), directly consumable by
 * pretrain.py and concat-enable with teacher demos. encodeState is called
 * with the discard pile (5 args) — same features as training/inference.
 *
 * Usage:
 *   npx tsx packages/ai/src/distill/record-dagger.ts --games N --out DIR --student PATH [--teacher heuristic]
 */

import { openSync, mkdirSync, writeFileSync, writeSync, closeSync, readFileSync } from 'node:fs';
import { resolve, join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { GameEngine } from '../../../server/src/game/GameEngine.js';
import type { AnyCard, GameState, PendingAction } from '@monopoly-deal/shared';
import { DecisionDriver } from '../../../server/src/game/ai/decisions/DecisionDriver.js';
import { payablePool } from '../../../server/src/game/ai/decisions/contexts.js';
import {
  IDX_PARAM_CANCEL, IDX_PAY_FINISH, IDX_REARRANGE_SKIP,
  type DecisionPoint,
} from '../../../server/src/game/ai/decisions/types.js';
import type { AIStrategy } from '../../../server/src/game/ai/types.js';
import { HeuristicAI } from '../../../server/src/game/ai/HeuristicAI.js';
import { MediumAI } from '../../../server/src/game/ai/MediumAI.js';
import { AggressiveAI } from '../../../server/src/game/ai/AggressiveAI.js';
import { HoarderAI } from '../../../server/src/game/ai/HoarderAI.js';
import { EasyAI } from '../../../server/src/game/ai/EasyAI.js';
import { encodeState } from '../features/FeatureEncoder.js';
import { InferNetwork } from '../infer/InferNetwork.js';
import {
  ActionMapper, intentFromAction, intentFromResponse, intentFromDiscard,
  decisionInfoOf, type TeacherIntent,
} from './mapAction.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

const MAX_ITERATIONS = 3000;

interface DaggerGameStats {
  labeled: number;
  skipped: number;
  chainSteps: number;
  truncated: boolean;
  studentWon: boolean;
  turns: number;
}

/** Feed the full public discard pile to strategies that support card counting. */
function feedDiscardPile(engine: GameEngine, strategy: AIStrategy): void {
  const s = strategy as AIStrategy & { setDiscardPile?: (cards: AnyCard[]) => void };
  if (typeof s.setDiscardPile === 'function') s.setDiscardPile(engine.getFullDiscardPile());
}

function fallbackRespond(engine: GameEngine, playerId: string): { error?: string } {
  const me = engine.getState().players.find(p => p.id === playerId);
  if (!me) return { error: 'player not found' };
  const pool = payablePool(me).map(c => c.id);
  let r = engine.respond(playerId, true, pool);
  if (r.error) r = engine.respond(playerId, true, []);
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

function makeOpponent(gameIdx: number, seat: number): AIStrategy {
  const pool = [MediumAI, AggressiveAI, HoarderAI, EasyAI];
  const Ctor = pool[(gameIdx + seat) % pool.length];
  return new Ctor();
}

function playOneDaggerGame(opts: {
  gameIdx: number;
  playerCount: number;
  studentSeat: number;
  net: InferNetwork;
  onRecord: (obs: Float32Array, mask: boolean[], action: number) => void;
}): DaggerGameStats {
  const { gameIdx, playerCount, studentSeat, net, onRecord } = opts;
  const players = Array.from({ length: playerCount }, (_, i) => ({ id: `p${i}`, name: `P${i}` }));
  const engine = new GameEngine(players);
  const studentId = players[studentSeat].id;
  const driver = new DecisionDriver(engine, studentId);
  const mapper = new ActionMapper(driver, engine, studentId);
  const teacher = new HeuristicAI(); // fresh per game (stateful card counting)
  const opponents = new Map<string, AIStrategy>();
  for (let i = 0; i < playerCount; i++) {
    if (i !== studentSeat) opponents.set(players[i].id, makeOpponent(gameIdx, i));
  }

  const stats: DaggerGameStats = {
    labeled: 0, skipped: 0, chainSteps: 0,
    truncated: false, studentWon: false, turns: 0,
  };

  /** Student acts greedily (argmax) — same driving as arena deployment. */
  const studentAct = (dp: DecisionPoint): void => {
    const state = engine.getState();
    const hand = engine.getHand(studentId);
    const obs = encodeState(state, hand, studentId, decisionInfoOf(dp), engine.getFullDiscardPile());
    const { probs } = net.forward(obs, dp.mask);
    const idx = net.argmaxAction(probs, dp.mask);
    let res = driver.choose(idx);
    if (res.error) {
      const first = dp.mask.indexOf(true);
      if (first >= 0 && first !== idx) res = driver.choose(first);
    }
    if (res.error) {
      switch (dp.kind) {
        case 'turn-action': res = engine.endTurn(studentId); break;
        case 'param': res = driver.choose(IDX_PARAM_CANCEL); break;
        case 'payment': res = driver.choose(IDX_PAY_FINISH); break;
        case 'respond': res = engine.respond(studentId, false); break;
        case 'discard': {
          const h = engine.getHand(studentId);
          res = h.length > 0 ? engine.discard(studentId, [h[0].id]) : engine.endTurn(studentId);
          break;
        }
        case 'rearrange': res = driver.choose(IDX_REARRANGE_SKIP); break;
      }
    }
    if (res.error) stats.skipped++;
  };

  /** Label the student's current decision point with the teacher's intent (no apply). */
  const labelCurrent = (dp: DecisionPoint, state: GameState): void => {
    const hand = engine.getHand(studentId);
    let intent: TeacherIntent | null = null;
    if (dp.kind === 'turn-action') {
      feedDiscardPile(engine, teacher);
      intent = intentFromAction(teacher.chooseAction(state, hand, studentId));
    } else if (dp.kind === 'respond') {
      const pa = state.pendingAction;
      if (pa) {
        feedDiscardPile(engine, teacher);
        intent = intentFromResponse(teacher.chooseResponse(state, hand, studentId, pa));
      }
    } else if (dp.kind === 'discard') {
      intent = intentFromDiscard(teacher.chooseDiscard(hand));
    }
    if (!intent) { stats.chainSteps++; return; } // param/payment/rearrange mid-chain: not labeled
    const label = mapper.label(intent);
    if (label < 0) { stats.skipped++; return; }
    const obs = encodeState(state, hand, studentId, decisionInfoOf(dp), engine.getFullDiscardPile());
    onRecord(obs, dp.mask, label);
    stats.labeled++;
  };

  let iterations = 0;
  while (iterations++ < MAX_ITERATIONS) {
    let state = engine.getState();
    if (state.phase === 'finished') break;
    const pa = state.pendingAction;

    // 1. Pending action NOT involving the student -> resolve with heuristics.
    if (pa) {
      const studentInvolved = pa.jsnChain
        ? pa.jsnChain.awaitingCounterFrom === studentId
        : pa.targetPlayerIds.some(id => !pa.respondedPlayerIds.includes(id) && id === studentId);
      if (!studentInvolved) {
        if (pa.jsnChain) {
          const r = engine.respond(pa.jsnChain.awaitingCounterFrom, false);
          if (r.error) { stats.truncated = true; break; }
        } else {
          const targetId = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
          if (!targetId) { stats.truncated = true; break; }
          const r = heuristicRespond(engine, opponents.get(targetId)!, targetId, pa, state);
          if (r.error) { stats.truncated = true; break; }
        }
        continue;
      }
      // else: student involved -> fall through to the student branch below
    }

    const cur = engine.getState();
    const currentId = cur.players[cur.currentPlayerIndex].id;
    const paNow = cur.pendingAction;
    const studentResponding = !!paNow && (paNow.jsnChain
      ? paNow.jsnChain.awaitingCounterFrom === studentId
      : paNow.targetPlayerIds.some(id => !paNow.respondedPlayerIds.includes(id) && id === studentId));

    // 2. Student decision (own turn, or respond/counter on a pending action).
    if (currentId === studentId || studentResponding) {
      const dp = driver.current();
      if (!dp) {
        // Transitional phase without a driver decision point (mirror record.ts).
        if (cur.turnPhase === 'action') { engine.endTurn(studentId); continue; }
        if (cur.turnPhase === 'draw') { engine.draw(studentId); continue; }
        if (cur.turnPhase === 'discard') {
          const r = fallbackDiscard(engine, studentId);
          if (r.error) { stats.truncated = true; break; }
          continue;
        }
        stats.truncated = true;
        break;
      }
      labelCurrent(dp, cur);
      studentAct(dp);
      continue;
    }

    // 3. Opponent seat, driven Simulator-style (mirror record.ts).
    const strategy = opponents.get(currentId)!;
    const hand = engine.getHand(currentId);
    if (cur.turnPhase === 'draw') { engine.draw(currentId); continue; }
    if (cur.turnPhase === 'discard') {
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
    if (cur.turnPhase === 'action') {
      if (cur.actionsRemaining <= 0) { engine.endTurn(currentId); continue; }
      if (strategy.chooseRearrange) {
        for (let r = 0; r < 5; r++) {
          const st = engine.getState();
          if (st.phase === 'finished') break;
          const moves = strategy.chooseRearrange(st, engine.getHand(currentId), currentId);
          if (!moves || moves.length === 0) break;
          const rr = engine.rearrange(currentId, moves[0].cardId, moves[0].toColor);
          if (rr.error) break;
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
  stats.turns = finalState.turnNumber;
  stats.studentWon = finalState.winnerId === studentId;
  if (iterations >= MAX_ITERATIONS || finalState.phase !== 'finished') stats.truncated = true;
  return stats;
}

// ─── CLI ────────────────────────────────────────────────────────────────────

interface CliArgs {
  games: number;
  out: string;
  student: string;
  teacher: string;
}

function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = { games: 200, out: resolve(__dirname, '../../data/demos-dagger'), student: '', teacher: 'heuristic' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const eq = a.indexOf('=');
    const key = eq >= 0 ? a.slice(0, eq) : a;
    const val = eq >= 0 ? a.slice(eq + 1) : argv[++i];
    switch (key) {
      case '--games': args.games = Math.max(1, parseInt(val, 10) || 200); break;
      case '--out': args.out = resolve(val); break;
      case '--student': args.student = resolve(val); break;
      case '--teacher': args.teacher = val; break;
      case '--help':
        console.log('usage: record-dagger.ts --games N --out DIR --student PATH [--teacher heuristic]');
        process.exit(0);
        break;
      default:
        throw new Error(`Unknown argument '${a}'`);
    }
  }
  if (!args.student) throw new Error('--student PATH is required (monopdeal-ppo-v2 weights JSON)');
  return args;
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  mkdirSync(args.out, { recursive: true });

  const doc = JSON.parse(readFileSync(args.student, 'utf8'));
  const net = InferNetwork.fromJSON(doc);
  console.log(`[dagger] student: ${args.student} (checkpointId=${doc.checkpointId ?? '?'})`);
  console.log(`[dagger] teacher: ${args.teacher} (improved HeuristicAI)`);

  const obsFd = openSync(join(args.out, 'obs.f32'), 'w');
  const actFd = openSync(join(args.out, 'actions.i32'), 'w');
  const maskFd = openSync(join(args.out, 'masks.u8'), 'w');

  let totalLabeled = 0;
  let totalSkipped = 0;
  let totalChainSteps = 0;
  let truncatedGames = 0;
  let studentWins = 0;
  let decidedGames = 0;
  const playerCounts: Record<string, number> = { '2': 0, '4': 0 };
  const t0 = Date.now();

  // Per-game buffers, flushed to disk at each game end (bounded memory).
  let obsBuf: Float32Array[] = [];
  let actBuf: number[] = [];
  let maskBuf: boolean[] = [];
  const flush = () => {
    for (const obs of obsBuf) writeSync(obsFd, Buffer.from(obs.buffer, obs.byteOffset, obs.byteLength));
    if (actBuf.length) writeSync(actFd, Buffer.from(new Int32Array(actBuf).buffer));
    if (maskBuf.length) writeSync(maskFd, Buffer.from(maskBuf.map(b => (b ? 1 : 0))));
    obsBuf = []; actBuf = []; maskBuf = [];
  };
  const onRecord = (obs: Float32Array, mask: boolean[], action: number) => {
    obsBuf.push(obs);
    actBuf.push(action);
    for (let i = 0; i < mask.length; i++) maskBuf.push(mask[i]);
  };

  for (let g = 0; g < args.games; g++) {
    const playerCount = g % 2 === 0 ? 2 : 4;
    const studentSeat = g % playerCount;
    playerCounts[String(playerCount)]++;
    const stats = playOneDaggerGame({ gameIdx: g, playerCount, studentSeat, net, onRecord });
    flush();
    totalLabeled += stats.labeled;
    totalSkipped += stats.skipped;
    totalChainSteps += stats.chainSteps;
    if (stats.truncated) truncatedGames++;
    else decidedGames++;
    if (stats.studentWon) studentWins++;
    if ((g + 1) % 100 === 0) {
      const el = ((Date.now() - t0) / 1000).toFixed(0);
      console.log(`[dagger] ${g + 1}/${args.games} games | labeled=${totalLabeled} skipped=${totalSkipped} chain=${totalChainSteps} trunc=${truncatedGames} studentWins=${studentWins} | ${el}s`);
    }
  }

  closeSync(obsFd); closeSync(actFd); closeSync(maskFd);

  const meta = {
    format: 'monopdeal-demos-v1',
    mode: 'dagger',
    createdAt: new Date().toISOString(),
    command: `record-dagger.ts --games ${args.games} --out ${args.out} --student ${args.student} --teacher ${args.teacher}`,
    count: totalLabeled,
    featureSize: 288,
    maxActions: 128,
    files: {
      obs: 'obs.f32 — little-endian float32, count*288',
      actions: 'actions.i32 — little-endian int32, count (teacher labels)',
      masks: 'masks.u8 — uint8, count*128 (1 = valid action)',
    },
    games: args.games,
    playerCounts,
    student: args.student,
    studentCheckpointId: doc.checkpointId ?? null,
    teachers: { heuristic: totalLabeled },
    labeled: totalLabeled,
    skipped: totalSkipped,
    chainSteps: totalChainSteps,
    truncatedGames,
    decidedGames,
    studentWins,
    elapsedSec: (Date.now() - t0) / 1000,
  };
  writeFileSync(join(args.out, 'meta.json'), JSON.stringify(meta, null, 2));
  console.log(`[dagger] Done. labeled=${totalLabeled} skipped=${totalSkipped} chainSteps=${totalChainSteps} truncatedGames=${truncatedGames}/${args.games} studentWins=${studentWins} -> ${args.out}`);
}

main();
