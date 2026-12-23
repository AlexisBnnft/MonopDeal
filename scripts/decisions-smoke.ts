/**
 * Headless smoke test for the DecisionDriver (spec sections 2-3).
 *
 * Run from the repo root:  npx -y tsx scripts/decisions-smoke.ts
 *
 * Plays 20 full 4-player games. Seat 0 ("Driver") is driven exclusively
 * through DecisionDriver with a random-valid-action chooser (seeded RNG);
 * seats 1-3 are driven by heuristic AIs (RandomAI / MediumAI / HoarderAI)
 * via a Simulator-style loop (adapted from packages/ai/src/Simulator.ts).
 *
 * Asserts every game ends with a winner or a clean iteration-cap exit,
 * counts and logs ANY error returned by driver.choose or engine calls,
 * and prints win counts and average turns.
 */

import { GameEngine } from '../packages/server/src/game/GameEngine.js';
import {
  DecisionDriver, MAX_ACTIONS, payablePool,
} from '../packages/server/src/game/ai/decisions/index.js';
import { RandomAI } from '../packages/server/src/game/ai/RandomAI.js';
import { MediumAI } from '../packages/server/src/game/ai/MediumAI.js';
import { HoarderAI } from '../packages/server/src/game/ai/HoarderAI.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';
import type { GameState } from '@monopoly-deal/shared';

const NUM_GAMES = 20;
const MAX_STEPS = 10000; // iteration cap per game (clean cap exit is allowed)
const DRIVER_ID = 'p0';

// Seeded RNG (mulberry32) for reproducible random-valid-action choices.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface GameOutcome {
  winnerId: string | null;
  turns: number;
  steps: number;
  capped: boolean;
  driverErrors: string[];
  engineErrors: string[];
  stuck: string | null;
}

function playGame(seed: number): GameOutcome {
  const rng = mulberry32(seed);
  const engine = new GameEngine([
    { id: 'p0', name: 'Driver' },
    { id: 'p1', name: 'Random' },
    { id: 'p2', name: 'Medium' },
    { id: 'p3', name: 'Hoarder' },
  ]);
  const driver = new DecisionDriver(engine, DRIVER_ID);
  const heuristics = new Map<string, AIStrategy>([
    ['p1', new RandomAI()],
    ['p2', new MediumAI()],
    ['p3', new HoarderAI()],
  ]);

  const driverErrors: string[] = [];
  const engineErrors: string[] = [];
  let stuck: string | null = null;
  let steps = 0;

  const logEngine = (where: string, r: { error?: string }) => {
    if (r.error) engineErrors.push(`${where}: ${r.error}`);
  };

  while (steps < MAX_STEPS) {
    const state: GameState = engine.getState();
    if (state.phase === 'finished') break;
    steps++;

    // ── Seat 0: DecisionDriver with random-valid-action chooser ──
    const dp = driver.current();
    if (dp) {
      const valid: number[] = [];
      for (let i = 0; i < MAX_ACTIONS; i++) if (dp.mask[i]) valid.push(i);
      if (valid.length === 0) {
        driverErrors.push(`empty mask at ${dp.kind}${dp.paramKind ? `/${dp.paramKind}` : ''}`);
        stuck = 'driver decision point with empty mask';
        break;
      }
      const idx = valid[Math.floor(rng() * valid.length)];
      const res = driver.choose(idx);
      if (res.error) {
        driverErrors.push(
          `choose(${idx}) [${dp.kind}${dp.paramKind ? `/${dp.paramKind}` : ''}]: ${res.error}`);
        stuck = 'driver.choose error';
        break;
      }
      continue;
    }

    // ── Pending actions (heuristic targets; JSN counters auto-declined,
    //    same simplification as the old Simulator) ──
    const pa = state.pendingAction;
    if (pa) {
      if (pa.jsnChain) {
        const counterId = pa.jsnChain.awaitingCounterFrom;
        if (counterId === DRIVER_ID) {
          driverErrors.push('JSN chain awaiting p0 but driver had no decision');
          stuck = 'JSN counter routing';
          break;
        }
        logEngine(`respond(decline counter ${counterId})`, engine.respond(counterId, false));
        continue;
      }
      const targetId = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
      if (!targetId) {
        stuck = 'pendingAction with all targets responded but not cleared';
        break;
      }
      if (targetId === DRIVER_ID) {
        driverErrors.push('p0 is an unanswered target but driver had no decision');
        stuck = 'respond routing';
        break;
      }
      const strat = heuristics.get(targetId)!;
      const response = strat.chooseResponse(engine.getState(), engine.getHand(targetId), targetId, pa);
      let r = engine.respond(targetId, response.accept, response.accept ? response.paymentCardIds : undefined);
      if (r.error) {
        engineErrors.push(`respond(${targetId}) heuristic: ${r.error}`);
        // Retry once with every payable card so the game cannot stall on a
        // heuristic under-payment (engine minimum-payment enforcement).
        // payablePool excludes multicolor wildcards, which the engine
        // rejects for payment.
        const me = engine.getState().players.find(p => p.id === targetId)!;
        const allIds = payablePool(me).map(c => c.id);
        r = engine.respond(targetId, true, allIds);
        logEngine(`respond(${targetId}) forced-full-payment retry`, r);
        if (r.error) { stuck = 'heuristic respond unrecoverable'; break; }
      }
      continue;
    }

    // ── Turn housekeeping / heuristic seats (Simulator-style) ──
    const currentId = state.players[state.currentPlayerIndex].id;

    if (currentId === DRIVER_ID) {
      // Driver had no decision: only draw phase or exhausted actions remain.
      if (state.turnPhase === 'draw') {
        logEngine('draw(p0)', engine.draw(DRIVER_ID));
        continue;
      }
      if (state.turnPhase === 'action' && state.actionsRemaining <= 0) {
        logEngine('endTurn(p0, no actions)', engine.endTurn(DRIVER_ID));
        continue;
      }
      stuck = `p0 stuck: phase=${state.turnPhase} actions=${state.actionsRemaining}`;
      break;
    }

    const strat = heuristics.get(currentId)!;
    const hand = engine.getHand(currentId);

    if (state.turnPhase === 'draw') {
      logEngine(`draw(${currentId})`, engine.draw(currentId));
      continue;
    }
    if (state.turnPhase === 'discard') {
      if (hand.length > 7) {
        const ids = strat.chooseDiscard(hand);
        const r = engine.discard(currentId, ids);
        if (r.error) {
          engineErrors.push(`discard(${currentId}) heuristic: ${r.error}`);
          const fallback = hand.slice(7).map(c => c.id);
          logEngine(`discard(${currentId}) fallback`, engine.discard(currentId, fallback));
        }
      }
      continue;
    }
    if (state.turnPhase === 'action') {
      if (state.actionsRemaining <= 0) {
        logEngine(`endTurn(${currentId}, no actions)`, engine.endTurn(currentId));
        continue;
      }
      const action = strat.chooseAction(state, hand, currentId);
      if (!action || action.type === 'end-turn') {
        logEngine(`endTurn(${currentId})`, engine.endTurn(currentId));
        continue;
      }
      const r = engine.playCard(currentId, action.cardId, action.opts);
      if (r.error) {
        engineErrors.push(`playCard(${currentId}) heuristic ${action.cardId}: ${r.error}`);
        logEngine(`endTurn(${currentId}, after error)`, engine.endTurn(currentId));
      }
      continue;
    }
    stuck = `unknown phase ${state.turnPhase}`;
    break;
  }

  const final = engine.getState();
  return {
    winnerId: final.winnerId ?? null,
    turns: final.turnNumber,
    steps,
    capped: steps >= MAX_STEPS && final.phase !== 'finished',
    driverErrors,
    engineErrors,
    stuck,
  };
}

// ─── Run ───────────────────────────────────────────────────────────────────

const winCounts = new Map<string, number>();
let totalTurns = 0;
let totalDriverErrors = 0;
let totalEngineErrors = 0;
let cappedGames = 0;
let stuckGames = 0;

console.log(`Playing ${NUM_GAMES} games (seat 0 = DecisionDriver + random-valid, seeds 1..${NUM_GAMES})...`);

for (let g = 1; g <= NUM_GAMES; g++) {
  const outcome = playGame(g);
  totalTurns += outcome.turns;
  totalDriverErrors += outcome.driverErrors.length;
  totalEngineErrors += outcome.engineErrors.length;
  if (outcome.capped) cappedGames++;
  if (outcome.stuck) stuckGames++;

  const winnerName = outcome.winnerId
    ? { p0: 'Driver', p1: 'Random', p2: 'Medium', p3: 'Hoarder' }[outcome.winnerId] ?? outcome.winnerId
    : null;
  if (outcome.winnerId) {
    winCounts.set(outcome.winnerId, (winCounts.get(outcome.winnerId) ?? 0) + 1);
  }

  const flags = [
    outcome.capped ? 'CAPPED' : '',
    outcome.stuck ? `STUCK(${outcome.stuck})` : '',
    outcome.driverErrors.length ? `DRIVER_ERRORS=${outcome.driverErrors.length}` : '',
    outcome.engineErrors.length ? `engine_errors=${outcome.engineErrors.length}` : '',
  ].filter(Boolean).join(' ');

  console.log(
    `game ${String(g).padStart(2)}: winner=${winnerName ?? 'none'} turns=${outcome.turns} steps=${outcome.steps} ${flags}`);
  for (const e of outcome.driverErrors) console.log(`   DRIVER ERROR: ${e}`);
  for (const e of outcome.engineErrors.slice(0, 5)) console.log(`   engine error: ${e}`);
  if (outcome.engineErrors.length > 5) console.log(`   ... ${outcome.engineErrors.length - 5} more engine errors`);
}

console.log('\n── Summary ─────────────────────────────────────────────');
console.log(`games: ${NUM_GAMES}, capped: ${cappedGames}, stuck: ${stuckGames}`);
console.log(`win counts: ${[...winCounts.entries()].map(([id, n]) => `${id}=${n}`).join(', ') || 'none'}`);
console.log(`average turns: ${(totalTurns / NUM_GAMES).toFixed(1)}`);
console.log(`driver errors: ${totalDriverErrors}, engine errors (heuristic seats): ${totalEngineErrors}`);

const ok = stuckGames === 0 && totalDriverErrors === 0 && (cappedGames + [...winCounts.values()].reduce((a, b) => a + b, 0) === NUM_GAMES);
if (!ok) {
  console.error('\nSMOKE TEST FAILED');
  process.exit(1);
}
console.log('\nSMOKE TEST PASSED');
