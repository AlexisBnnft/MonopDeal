/**
 * Hyperparameter sweep for HeuristicAI's exported `weights` object.
 *
 * The weights object is mutated at runtime between evals (HeuristicAI reads
 * weights.* at call time — verified in packages/server/src/game/ai/HeuristicAI.ts).
 * This script runs in its OWN process: the live game server (port 3003) is
 * a separate process and is never affected. HeuristicAI.ts itself is only
 * imported, never modified.
 *
 * Protocol (per task spec, with ONE documented deviation — see PROTOCOL_NOTE):
 *  - Eval: packages/ai/src/Simulator.ts simulateGame, 2-player, seats alternate
 *    every game to cancel first-player bias. Fresh HeuristicAI per game
 *    (it holds per-game state: discard pile, last state/hand).
 *  - Training-signal panel: MediumAI, AggressiveAI, HoarderAI.
 *  - Acceptance gate: candidate's pooled Wilson 95% CI must not overlap the
 *    incumbent's (candidate entirely above) — "improvement margin exceeds noise".
 *  - Every provisionally-accepted change is CONFIRMED with fresh independent
 *    re-evals of BOTH candidate and incumbent before being kept.
 *  - Search: coordinate-wise ±10%/±25% on the high-impact weights first, then
 *    seeded random search around the best. Time-boxed and config-capped.
 *  - Final validation: best config AND default weights each get a fresh panel
 *    eval + 300-game head-to-head vs HardAI (PPO model), Wilson 95% CIs,
 *    identical protocol on both sides.
 *
 * Run: npx -y tsx scripts/sweep-heuristic.ts
 * Outputs (scripts/sweep-results/):
 *  - best-weights.json  winning vector + all measured stats
 *  - sweep-log.json     every config tried with its stats, gates, confirmations
 */
import { mkdirSync, readFileSync, writeFileSync } from 'fs';
import { dirname, resolve } from 'path';
import { fileURLToPath } from 'url';
import { simulateGame } from '../packages/ai/src/Simulator.js';
import { HeuristicAI, weights } from '../packages/server/src/game/ai/HeuristicAI.js';
import { MediumAI } from '../packages/server/src/game/ai/MediumAI.js';
import { AggressiveAI } from '../packages/server/src/game/ai/AggressiveAI.js';
import { HoarderAI } from '../packages/server/src/game/ai/HoarderAI.js';
import { HardAI } from '../packages/server/src/game/ai/HardAI.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';

// ─── Protocol constants ──────────────────────────────────────────────────
const PANEL_N = 2000;        // games per panel opponent per eval (spec: 200 — see PROTOCOL_NOTE)
const CONFIRM_N = 2000;      // fresh re-eval per opponent for confirmation (spec: 300)
const FINAL_PANEL_N = 2000; // final validation panel eval per opponent (spec: 300)
const FINAL_HARD_N = 300;   // final validation vs HardAI (spec: 300 — unchanged)
const MAX_CONFIGS = 40;      // ~20-40 configs per spec
const TOTAL_BUDGET_MS = 45 * 60 * 1000;
const FINAL_RESERVE_MS = 10 * 60 * 1000; // reserved for final validation (HardAI is slow)
const SEED = 0xC0FFEE;

const PROTOCOL_NOTE =
  'Spec suggested N=200 games/opponent for the training signal (600 games/config) and ' +
  '300/opponent for confirmation and final panel evals. Measured on this machine (background ' +
  'training run active): ~1.4 ms/game vs the heuristic panel, so N=200 would cost ~1 s/config, ' +
  'leave ~95% of the 45-min time-box unused, and give Wilson 95% CIs of ±3.8pp — too noisy for ' +
  'the specified CI-non-overlap gate to detect realistic (+2-5pp) improvements. N was therefore ' +
  'scaled to 2000/opponent (pooled n=6000/eval, Wilson ±1.2pp, ~9 s/config). Every other ' +
  'protocol element is unchanged: panel composition (Medium/Aggressive/Hoarder), seat ' +
  'alternation, Wilson 95% non-overlap acceptance gate, fresh independent confirmation ' +
  're-evals, coordinate-wise ±10%/±25% then random search, and final validation of BOTH best ' +
  'and default configs including the 300-game HardAI head-to-head.';

const COORD_WEIGHTS = [
  'W_COMPLETE', 'W_COLOR', 'W_MONEY', 'W_JSN_RENT',
  'W_DEAL_BREAKER', 'W_DENIAL', 'W_URGENCY',
] as const;
const COORD_MULTS = [0.9, 1.1, 0.75, 1.25]; // ±10%, ±25%
const RANDOM_MULTS = [0.75, 0.9, 1.1, 1.25];

// ─── Types ───────────────────────────────────────────────────────────────
type WeightVector = Record<string, number>;

interface OppStats {
  wins: number; games: number; nulls: number;
  winRate: number; wilson: [number, number];
}

interface EvalStats {
  nPerOpponent: number;
  perOpponent: Record<string, OppStats>;
  pooledWins: number; pooledGames: number; pooledNulls: number;
  winRate: number; wilson: [number, number]; avgTurns: number;
}

interface HardStats {
  wins: number; games: number; nulls: number;
  winRate: number; wilson: [number, number]; avgTurns: number;
}

interface GateResult {
  incumbentId: string;
  incumbentWinRate: number;
  incumbentWilson: [number, number];
  diff: number; z: number; pOneSided: number;
  nonOverlap: boolean; provisionalAccept: boolean;
}

interface ConfigLog {
  id: string;
  phase: 'baseline' | 'coordinate' | 'random';
  label: string;
  weights: WeightVector;
  changedVsIncumbent: Record<string, { from: number; to: number }>;
  eval: EvalStats;
  gate: GateResult;
  confirmation?: {
    candidateFresh: EvalStats; incumbentFresh: EvalStats;
    diff: number; z: number; nonOverlap: boolean; kept: boolean;
  };
  kept: boolean;
  elapsedMs: number;
}

// ─── Setup ───────────────────────────────────────────────────────────────
const OUT_DIR = resolve(dirname(fileURLToPath(import.meta.url)), 'sweep-results');
mkdirSync(OUT_DIR, { recursive: true });

const DEFAULT_WEIGHTS: WeightVector = { ...(weights as unknown as WeightVector) };
const WEIGHT_KEYS = Object.keys(DEFAULT_WEIGHTS);

const PANEL: Record<string, () => AIStrategy> = {
  MediumAI: () => new MediumAI(),
  AggressiveAI: () => new AggressiveAI(),
  HoarderAI: () => new HoarderAI(),
};

const T0 = Date.now();
const SEARCH_DEADLINE_MS = TOTAL_BUDGET_MS - FINAL_RESERVE_MS;
const elapsed = () => Date.now() - T0;

// Seeded PRNG (mulberry32) for reproducible random search.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(SEED);

// ─── Stats helpers ───────────────────────────────────────────────────────
function wilson(wins: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

/** Standard normal CDF (Abramowitz-Stegun 26.2.17). */
function phi(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp((-z * z) / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - p : p;
}

const round6 = (x: number) => Number(x.toPrecision(6));
const pct = (x: number) => (x * 100).toFixed(1) + '%';
const ci = (w: [number, number]) => `[${pct(w[0])}, ${pct(w[1])}]`;

function applyWeights(v: WeightVector): void {
  const w = weights as unknown as WeightVector;
  for (const k of WEIGHT_KEYS) w[k] = v[k] ?? DEFAULT_WEIGHTS[k];
}

function vectorsEqual(a: WeightVector, b: WeightVector): boolean {
  return WEIGHT_KEYS.every(k => a[k] === b[k]);
}

// ─── Eval harness ────────────────────────────────────────────────────────
function evalPanel(v: WeightVector, nPerOpp: number): EvalStats {
  applyWeights(v);
  const perOpponent: Record<string, OppStats> = {};
  let pooledWins = 0, pooledGames = 0, pooledNulls = 0, totalTurns = 0;

  for (const [oppName, makeOpp] of Object.entries(PANEL)) {
    let wins = 0, games = 0, nulls = 0, turns = 0;
    for (let i = 0; i < nPerOpp; i++) {
      const h = new HeuristicAI(); // fresh per game (per-game state)
      const o = makeOpp();
      const entries = i % 2 === 0
        ? [{ id: 'p1', name: 'H', strategy: h }, { id: 'p2', name: oppName, strategy: o }]
        : [{ id: 'p1', name: oppName, strategy: o }, { id: 'p2', name: 'H', strategy: h }];
      const res = simulateGame(entries);
      if (!res) { nulls++; continue; } // stalemate cap — excluded from denominator
      games++; turns += res.turns;
      if (res.winnerName === 'H') wins++;
    }
    perOpponent[oppName] = { wins, games, nulls, winRate: games ? wins / games : 0, wilson: wilson(wins, games) };
    pooledWins += wins; pooledGames += games; pooledNulls += nulls; totalTurns += turns;
  }

  return {
    nPerOpponent: nPerOpp,
    perOpponent,
    pooledWins, pooledGames, pooledNulls,
    winRate: pooledGames ? pooledWins / pooledGames : 0,
    wilson: wilson(pooledWins, pooledGames),
    avgTurns: pooledGames ? totalTurns / pooledGames : 0,
  };
}

// One shared HardAI instance across all games: PPOStrategy's only per-game
// state (discardPile) is overwritten by the Simulator before every decision,
// so reuse is safe and avoids re-parsing the 16MB PPO model per game.
let sharedHard: HardAI | null = null;
function evalHard(v: WeightVector, n: number): HardStats {
  applyWeights(v);
  if (!sharedHard) sharedHard = new HardAI();
  let wins = 0, games = 0, nulls = 0, turns = 0;
  for (let i = 0; i < n; i++) {
    const h = new HeuristicAI();
    const entries = i % 2 === 0
      ? [{ id: 'p1', name: 'H', strategy: h as AIStrategy }, { id: 'p2', name: 'HardAI', strategy: sharedHard as AIStrategy }]
      : [{ id: 'p1', name: 'HardAI', strategy: sharedHard as AIStrategy }, { id: 'p2', name: 'H', strategy: h as AIStrategy }];
    const res = simulateGame(entries);
    if (!res) { nulls++; continue; }
    games++; turns += res.turns;
    if (res.winnerName === 'H') wins++;
  }
  return {
    wins, games, nulls,
    winRate: games ? wins / games : 0,
    wilson: wilson(wins, games),
    avgTurns: games ? turns / games : 0,
  };
}

// ─── Acceptance gate ─────────────────────────────────────────────────────
function gate(cand: EvalStats, inc: EvalStats, incumbentId: string): GateResult {
  const diff = cand.winRate - inc.winRate;
  const se = Math.sqrt(
    (cand.winRate * (1 - cand.winRate)) / Math.max(1, cand.pooledGames) +
    (inc.winRate * (1 - inc.winRate)) / Math.max(1, inc.pooledGames),
  );
  const z = se > 0 ? diff / se : 0;
  const nonOverlap = cand.wilson[0] > inc.wilson[1]; // Wilson 95% CI overlap check
  return {
    incumbentId,
    incumbentWinRate: inc.winRate,
    incumbentWilson: inc.wilson,
    diff, z, pOneSided: 1 - phi(z),
    nonOverlap,
    provisionalAccept: nonOverlap && diff > 0,
  };
}

// ─── Sweep state ─────────────────────────────────────────────────────────
interface Incumbent { id: string; vector: WeightVector; stats: EvalStats }
let incumbent: Incumbent;
const configs: ConfigLog[] = [];
let configCount = 0;

function log(msg: string): void {
  console.log(`[${((Date.now() - T0) / 1000).toFixed(1)}s] ${msg}`);
}

function persist(final: boolean, extra: Record<string, unknown> = {}): void {
  const base = {
    generatedAt: new Date().toISOString(),
    wallTimeMs: elapsed(),
    protocol: {
      panelN: PANEL_N, confirmN: CONFIRM_N, finalPanelN: FINAL_PANEL_N, finalHardN: FINAL_HARD_N,
      maxConfigs: MAX_CONFIGS, totalBudgetMs: TOTAL_BUDGET_MS, seed: SEED,
      gate: 'Wilson 95% CI non-overlap (candidate entirely above incumbent); accepted changes confirmed by fresh independent re-evals of BOTH candidate and incumbent',
      note: PROTOCOL_NOTE,
    },
    defaultWeights: DEFAULT_WEIGHTS,
    incumbent: { id: incumbent.id, weights: incumbent.vector, panelWinRate: incumbent.stats.winRate, wilson: incumbent.stats.wilson },
    configsTried: configCount,
    ...extra,
  };
  writeFileSync(resolve(OUT_DIR, 'sweep-log.json'), JSON.stringify({ ...base, final, configs }, null, 2));
  writeFileSync(resolve(OUT_DIR, 'best-weights.json'), JSON.stringify({
    ...base,
    final,
    bestWeights: incumbent.vector,
    improvedOverDefault: !vectorsEqual(incumbent.vector, DEFAULT_WEIGHTS),
    note: final ? 'Final validated result' : 'IN-PROGRESS snapshot (final validation pending)',
  }, null, 2));
}

function tryCandidate(
  phase: ConfigLog['phase'],
  label: string,
  vec: WeightVector,
  changed: Record<string, { from: number; to: number }>,
): void {
  configCount++;
  const id = `c${configCount}`;
  const stats = evalPanel(vec, PANEL_N);
  const g = gate(stats, incumbent.stats, incumbent.id);
  const entry: ConfigLog = {
    id, phase, label, weights: vec, changedVsIncumbent: changed,
    eval: stats,
    gate: g,
    kept: false,
    elapsedMs: elapsed(),
  };
  log(`#${id} ${phase} ${label}: panel ${pct(stats.winRate)} ${ci(stats.wilson)} (n=${stats.pooledGames}, nulls=${stats.pooledNulls}) vs inc ${incumbent.id} ${pct(g.incumbentWinRate)} → diff ${(g.diff * 100).toFixed(2)}pp z=${g.z.toFixed(2)} nonOverlap=${g.nonOverlap}`);

  if (g.provisionalAccept) {
    // Confirm with fresh independent re-evals of BOTH sides.
    const candFresh = evalPanel(vec, CONFIRM_N);
    const incFresh = evalPanel(incumbent.vector, CONFIRM_N);
    const g2 = gate(candFresh, incFresh, incumbent.id);
    const kept = g2.nonOverlap && g2.diff > 0;
    entry.confirmation = {
      candidateFresh: candFresh, incumbentFresh: incFresh,
      diff: g2.diff, z: g2.z, nonOverlap: g2.nonOverlap, kept,
    };
    entry.kept = kept;
    log(`   confirm (fresh n=${candFresh.pooledGames} vs ${incFresh.pooledGames}): cand ${pct(candFresh.winRate)} ${ci(candFresh.wilson)} vs inc ${pct(incFresh.winRate)} ${ci(incFresh.wilson)} → diff ${(g2.diff * 100).toFixed(2)}pp z=${g2.z.toFixed(2)} → ${kept ? 'KEPT' : 'rejected'}`);
    if (kept) {
      incumbent = { id, vector: { ...vec }, stats: candFresh };
      log(`   new incumbent: ${id}`);
    }
  }
  configs.push(entry);
  persist(false);
}

// ─── Main ────────────────────────────────────────────────────────────────
function phase1(): void {
  log('=== HeuristicAI weights sweep (phase 1) ===');
  log(`protocol: panel N=${PANEL_N}/opp, confirm N=${CONFIRM_N}/opp, final panel N=${FINAL_PANEL_N}/opp + ${FINAL_HARD_N} vs HardAI, max ${MAX_CONFIGS} configs, budget ${TOTAL_BUDGET_MS / 60000}min (final-validation reserve ${FINAL_RESERVE_MS / 60000}min)`);
  log(`NOTE: ${PROTOCOL_NOTE}`);
  log(`default weights: ${JSON.stringify(DEFAULT_WEIGHTS)}`);

  // Baseline: default weights through the training-signal eval.
  configCount++;
  const baselineStats = evalPanel(DEFAULT_WEIGHTS, PANEL_N);
  incumbent = { id: 'c1-default', vector: { ...DEFAULT_WEIGHTS }, stats: baselineStats };
  const baselineEntry: ConfigLog = {
    id: 'c1', phase: 'baseline', label: 'default weights',
    weights: { ...DEFAULT_WEIGHTS }, changedVsIncumbent: {},
    eval: baselineStats,
    gate: { incumbentId: 'c1-default', incumbentWinRate: baselineStats.winRate, incumbentWilson: baselineStats.wilson, diff: 0, z: 0, pOneSided: 0.5, nonOverlap: false, provisionalAccept: false },
    kept: false, elapsedMs: elapsed(),
  };
  configs.push(baselineEntry);
  log(`#c1 baseline (default): panel ${pct(baselineStats.winRate)} ${ci(baselineStats.wilson)} (n=${baselineStats.pooledGames}, nulls=${baselineStats.pooledNulls}, avgTurns=${baselineStats.avgTurns.toFixed(1)})`);
  for (const [opp, s] of Object.entries(baselineStats.perOpponent)) {
    log(`   vs ${opp}: ${pct(s.winRate)} ${ci(s.wilson)} (n=${s.games}, nulls=${s.nulls})`);
  }
  persist(false);

  const searchOpen = () => configCount < MAX_CONFIGS && elapsed() < SEARCH_DEADLINE_MS;

  // Phase 1: coordinate-wise ±10%/±25% on the high-impact weights.
  log('--- phase: coordinate-wise ---');
  outer: for (const w of COORD_WEIGHTS) {
    for (const mult of COORD_MULTS) {
      if (!searchOpen()) break outer;
      const from = incumbent.vector[w];
      const to = round6(from * mult);
      if (to === from) continue;
      const vec = { ...incumbent.vector, [w]: to };
      tryCandidate('coordinate', `${w}×${mult}`, vec, { [w]: { from, to } });
    }
  }

  // Phase 2: seeded random search around the best.
  log('--- phase: random search around best ---');
  const sweepable = WEIGHT_KEYS.filter(k => k !== 'W_WIN');
  while (searchOpen()) {
    const vec = { ...incumbent.vector };
    const changed: Record<string, { from: number; to: number }> = {};
    const k = 2 + Math.floor(rnd() * 3); // perturb 2-4 weights
    const picked = new Set<string>();
    while (picked.size < k) picked.add(sweepable[Math.floor(rnd() * sweepable.length)]);
    for (const key of picked) {
      const mult = RANDOM_MULTS[Math.floor(rnd() * RANDOM_MULTS.length)];
      const from = vec[key];
      const to = round6(from * mult);
      if (to !== from) { vec[key] = to; changed[key] = { from, to }; }
    }
    if (Object.keys(changed).length === 0) continue;
    const label = 'rand:' + Object.entries(changed).map(([key, c]) => `${key}×${(c.to / c.from).toFixed(2)}`).join(',');
    tryCandidate('random', label, vec, changed);
  }

  log(`--- search done: ${configCount} configs, incumbent ${incumbent.id} at ${pct(incumbent.stats.winRate)} ${ci(incumbent.stats.wilson)} ---`);

  // ─── Final validation: best AND default, identical fresh protocol ───
  log('--- final validation (fresh games): best config ---');
  const bestPanel = evalPanel(incumbent.vector, FINAL_PANEL_N);
  log(`best panel: ${pct(bestPanel.winRate)} ${ci(bestPanel.wilson)} (n=${bestPanel.pooledGames}, nulls=${bestPanel.pooledNulls})`);
  log('best vs HardAI (PPO) — expect one [HardAI] Loaded PPO model log line, ignore it');
  const hardT0 = Date.now();
  const bestHard = evalHard(incumbent.vector, FINAL_HARD_N);
  log(`best vs HardAI: ${pct(bestHard.winRate)} ${ci(bestHard.wilson)} (n=${bestHard.games}, nulls=${bestHard.nulls}, ${((Date.now() - hardT0) / 1000).toFixed(1)}s)`);

  let defaultPanel: EvalStats;
  let defaultHard: HardStats;
  if (vectorsEqual(incumbent.vector, DEFAULT_WEIGHTS)) {
    log('best == default (no change accepted): reusing the same fresh measurement for both sides');
    defaultPanel = bestPanel;
    defaultHard = bestHard;
  } else {
    log('--- final validation (fresh games): default weights ---');
    defaultPanel = evalPanel(DEFAULT_WEIGHTS, FINAL_PANEL_N);
    log(`default panel: ${pct(defaultPanel.winRate)} ${ci(defaultPanel.wilson)} (n=${defaultPanel.pooledGames}, nulls=${defaultPanel.pooledNulls})`);
    const hardT1 = Date.now();
    defaultHard = evalHard(DEFAULT_WEIGHTS, FINAL_HARD_N);
    log(`default vs HardAI: ${pct(defaultHard.winRate)} ${ci(defaultHard.wilson)} (n=${defaultHard.games}, nulls=${defaultHard.nulls}, ${((Date.now() - hardT1) / 1000).toFixed(1)}s)`);
  }

  const panelDiff = bestPanel.winRate - defaultPanel.winRate;
  const hardDiff = bestHard.winRate - defaultHard.winRate;
  const panelNonOverlap = bestPanel.wilson[0] > defaultPanel.wilson[1];
  const hardNonOverlap = bestHard.wilson[0] > defaultHard.wilson[1];

  const finalValidation = {
    best: { configId: incumbent.id, weights: incumbent.vector, panel: bestPanel, hardAI: bestHard },
    default: { configId: 'c1-default', weights: DEFAULT_WEIGHTS, panel: defaultPanel, hardAI: defaultHard },
    comparison: {
      panelDiff, panelNonOverlap,
      hardDiff, hardNonOverlap,
      panelZ: (() => {
        const se = Math.sqrt(bestPanel.winRate * (1 - bestPanel.winRate) / Math.max(1, bestPanel.pooledGames) + defaultPanel.winRate * (1 - defaultPanel.winRate) / Math.max(1, defaultPanel.pooledGames));
        return se > 0 ? panelDiff / se : 0;
      })(),
      hardZ: (() => {
        const se = Math.sqrt(bestHard.winRate * (1 - bestHard.winRate) / Math.max(1, bestHard.games) + defaultHard.winRate * (1 - defaultHard.winRate) / Math.max(1, defaultHard.games));
        return se > 0 ? hardDiff / se : 0;
      })(),
    },
  };

  persist(true, { finalValidation });

  // ─── Summary ───
  console.log('\n=== SWEEP COMPLETE ===');
  console.log(`wall time: ${(elapsed() / 1000).toFixed(1)}s (${(elapsed() / 60000).toFixed(1)} min), configs tried: ${configCount}`);
  console.log(`accepted changes: ${configs.filter(c => c.kept).map(c => c.id).join(', ') || 'none'}`);
  console.log(`\nbest weights (${incumbent.id}):`);
  console.log(JSON.stringify(incumbent.vector, null, 2));
  console.log(`\nfinal validation (fresh games, Wilson 95% CIs):`);
  console.log(`  panel   best ${pct(bestPanel.winRate)} ${ci(bestPanel.wilson)}  vs  default ${pct(defaultPanel.winRate)} ${ci(defaultPanel.wilson)}  → diff ${(panelDiff * 100).toFixed(2)}pp, non-overlap=${panelNonOverlap}`);
  console.log(`  HardAI  best ${pct(bestHard.winRate)} ${ci(bestHard.wilson)}  vs  default ${pct(defaultHard.winRate)} ${ci(defaultHard.wilson)}  → diff ${(hardDiff * 100).toFixed(2)}pp, non-overlap=${hardNonOverlap}`);
  console.log(`\nresults written to ${OUT_DIR}/best-weights.json and sweep-log.json`);
}

// ─── Phase 2: high-N follow-up using the unused time budget ─────────────
// Phase 1 finished in ~1.2 min of the 45-min box (panel games ~0.2 ms each),
// and its strict non-overlap gate (needs ~+2.4pp at n=6000) accepted nothing
// despite several near-misses at z≈1.4-1.8. This phase re-tests the top
// near-miss directions at 5x N (pooled n=30000, Wilson ±0.5pp) and tries
// cumulative combos of the consistent directions — same Wilson non-overlap
// gate + fresh dual confirmation protocol, so false positives stay controlled.
const P2_N = 10000;
const P2_CONFIRM_N = 10000;
const P2_FINAL_PANEL_N = 10000;
const P2_FINAL_HARD_N = 300;
const P2_MAX_CONFIGS = 16;
const P2_TOP_RETESTS = 8;

function phase2(): void {
  const phase1Log = JSON.parse(readFileSync(resolve(OUT_DIR, 'sweep-log.json'), 'utf-8'));
  const p1Configs = (phase1Log.configs as ConfigLog[]).filter(c => c.phase !== 'baseline');
  const T2 = Date.now();
  const el2 = () => Date.now() - T2;
  const log2 = (m: string) => console.log(`[p2 +${(el2() / 1000).toFixed(1)}s] ${m}`);

  let inc2: Incumbent = null as unknown as Incumbent;
  const configs2: ConfigLog[] = [];
  let count2 = 0;

  const persist2 = (final: boolean, extra: Record<string, unknown> = {}): void => {
    writeFileSync(resolve(OUT_DIR, 'sweep-log-phase2.json'), JSON.stringify({
      generatedAt: new Date().toISOString(),
      phase: 2,
      wallTimeMs: el2(),
      protocol: {
        panelN: P2_N, confirmN: P2_CONFIRM_N, finalPanelN: P2_FINAL_PANEL_N, finalHardN: P2_FINAL_HARD_N,
        maxConfigs: P2_MAX_CONFIGS,
        gate: 'Wilson 95% CI non-overlap vs current incumbent; accepted changes confirmed by fresh independent re-evals of BOTH sides (same as phase 1)',
        note: 'Follow-up phase using phase 1\'s unused time budget (phase 1 used ~1.2 min of the 45-min box). Top phase-1 near-misses re-tested at 5x N (pooled n=30000/eval, Wilson ±0.5pp) plus cumulative combos of phase-1 positive directions. JSN rent thresholds snapped to integers in combos (rent amounts are integers, so only integer thresholds change behavior).',
      },
      defaultWeights: DEFAULT_WEIGHTS,
      incumbent: { id: inc2.id, weights: inc2.vector, panelWinRate: inc2.stats.winRate, wilson: inc2.stats.wilson },
      configsTried: count2,
      ...extra,
      final,
      configs: configs2,
    }, null, 2));
  };

  const tryCandidate2 = (phase: ConfigLog['phase'], label: string, vec: WeightVector, changed: Record<string, { from: number; to: number }>): void => {
    count2++;
    const id = `p2-${count2}`;
    const stats = evalPanel(vec, P2_N);
    const g = gate(stats, inc2.stats, inc2.id);
    const entry: ConfigLog = { id, phase, label, weights: vec, changedVsIncumbent: changed, eval: stats, gate: g, kept: false, elapsedMs: el2() };
    log2(`#${id} ${label}: panel ${pct(stats.winRate)} ${ci(stats.wilson)} (n=${stats.pooledGames}) vs inc ${inc2.id} ${pct(g.incumbentWinRate)} → diff ${(g.diff * 100).toFixed(2)}pp z=${g.z.toFixed(2)} nonOverlap=${g.nonOverlap}`);
    if (g.provisionalAccept) {
      const candFresh = evalPanel(vec, P2_CONFIRM_N);
      const incFresh = evalPanel(inc2.vector, P2_CONFIRM_N);
      const g2 = gate(candFresh, incFresh, inc2.id);
      const kept = g2.nonOverlap && g2.diff > 0;
      entry.confirmation = { candidateFresh: candFresh, incumbentFresh: incFresh, diff: g2.diff, z: g2.z, nonOverlap: g2.nonOverlap, kept };
      entry.kept = kept;
      log2(`   confirm: cand ${pct(candFresh.winRate)} ${ci(candFresh.wilson)} vs inc-fresh ${pct(incFresh.winRate)} ${ci(incFresh.wilson)} → diff ${(g2.diff * 100).toFixed(2)}pp z=${g2.z.toFixed(2)} → ${kept ? 'KEPT' : 'rejected'}`);
      if (kept) { inc2 = { id, vector: { ...vec }, stats: candFresh }; log2(`   new incumbent: ${id}`); }
    }
    configs2.push(entry);
    persist2(false);
  };

  log2(`phase 2 start. phase-1 wall time was ${(phase1Log.wallTimeMs / 1000).toFixed(1)}s; loaded ${p1Configs.length} phase-1 configs`);

  // High-N baseline: default weights.
  count2++;
  const base2 = evalPanel(DEFAULT_WEIGHTS, P2_N);
  inc2 = { id: 'p2-1-default', vector: { ...DEFAULT_WEIGHTS }, stats: base2 };
  configs2.push({
    id: 'p2-1', phase: 'baseline', label: `default weights @N=${P2_N}`,
    weights: { ...DEFAULT_WEIGHTS }, changedVsIncumbent: {}, eval: base2,
    gate: { incumbentId: 'p2-1-default', incumbentWinRate: base2.winRate, incumbentWilson: base2.wilson, diff: 0, z: 0, pOneSided: 0.5, nonOverlap: false, provisionalAccept: false },
    kept: false, elapsedMs: el2(),
  });
  log2(`baseline default @N=${P2_N}/opp: panel ${pct(base2.winRate)} ${ci(base2.wilson)} (n=${base2.pooledGames}, nulls=${base2.pooledNulls})`);
  for (const [opp, s] of Object.entries(base2.perOpponent)) log2(`   vs ${opp}: ${pct(s.winRate)} ${ci(s.wilson)} (n=${s.games})`);
  persist2(false);

  // ── Candidate generation ──
  const candidates: { phase: ConfigLog['phase']; label: string; vec: WeightVector; changed: Record<string, { from: number; to: number }> }[] = [];

  // (a) re-test top phase-1 near-misses by one-sided z
  const ranked = [...p1Configs].sort((a, b) => b.gate.z - a.gate.z);
  for (const c of ranked.slice(0, P2_TOP_RETESTS)) {
    candidates.push({
      phase: c.phase,
      label: `retest:${c.label} (p1 z=${c.gate.z.toFixed(2)}, diff ${(c.gate.diff * 100).toFixed(2)}pp)`,
      vec: { ...c.weights },
      changed: c.changedVsIncumbent,
    });
  }

  // (b) cumulative combos of phase-1 positive directions (coordinate configs only)
  const bestDir = new Map<string, { mult: number; diff: number }>();
  for (const c of p1Configs) {
    if (c.phase !== 'coordinate') continue;
    const key = Object.keys(c.changedVsIncumbent)[0];
    if (!key) continue;
    const ch = c.changedVsIncumbent[key];
    const mult = ch.to / ch.from;
    const cur = bestDir.get(key);
    if (!cur || c.gate.diff > cur.diff) bestDir.set(key, { mult, diff: c.gate.diff });
  }
  const dirs = [...bestDir.entries()].filter(([, d]) => d.diff > 0).sort((a, b) => b[1].diff - a[1].diff);
  log2('phase-1 positive directions: ' + (dirs.map(([k, d]) => `${k}×${d.mult.toFixed(3)}(${(d.diff * 100).toFixed(2)}pp)`).join(', ') || 'none'));
  const snap = (key: string, v: number): number => (key.startsWith('W_JSN_RENT') ? Math.round(v) : round6(v));
  for (let k = 2; k <= Math.min(5, dirs.length); k++) {
    const vec = { ...DEFAULT_WEIGHTS };
    const changed: Record<string, { from: number; to: number }> = {};
    const parts: string[] = [];
    for (let i = 0; i < k; i++) {
      const [key, d] = dirs[i];
      const to = snap(key, DEFAULT_WEIGHTS[key] * d.mult);
      if (to === vec[key]) continue;
      changed[key] = { from: vec[key], to };
      vec[key] = to;
      parts.push(`${key}×${d.mult.toFixed(2)}`);
    }
    if (parts.length >= 2) candidates.push({ phase: 'random', label: `combo${k}:${parts.join('+')}`, vec, changed });
  }

  // Dedupe, drop default-equal vectors, cap.
  const seen = new Set<string>();
  const unique = candidates.filter(c => {
    const s = JSON.stringify(c.vec);
    if (seen.has(s) || vectorsEqual(c.vec, DEFAULT_WEIGHTS)) return false;
    seen.add(s);
    return true;
  });
  log2(`evaluating ${Math.min(unique.length, P2_MAX_CONFIGS - 1)} candidates (deduped from ${candidates.length})`);

  for (const cand of unique.slice(0, P2_MAX_CONFIGS - 1)) {
    tryCandidate2(cand.phase, cand.label, cand.vec, cand.changed);
  }

  log2(`search done: ${count2} configs, incumbent ${inc2.id} at ${pct(inc2.stats.winRate)} ${ci(inc2.stats.wilson)}`);

  // ── Final validation: best AND default, identical fresh protocol ──
  log2('final validation: best config (fresh games)');
  const bestPanel2 = evalPanel(inc2.vector, P2_FINAL_PANEL_N);
  const bestHard2 = evalHard(inc2.vector, P2_FINAL_HARD_N);
  log2(`best panel: ${pct(bestPanel2.winRate)} ${ci(bestPanel2.wilson)} (n=${bestPanel2.pooledGames}, nulls=${bestPanel2.pooledNulls})`);
  log2(`best vs HardAI: ${pct(bestHard2.winRate)} ${ci(bestHard2.wilson)} (n=${bestHard2.games}, nulls=${bestHard2.nulls})`);

  let defPanel2: EvalStats;
  let defHard2: HardStats;
  if (vectorsEqual(inc2.vector, DEFAULT_WEIGHTS)) {
    log2('best == default: reusing the same fresh measurement for both sides');
    defPanel2 = bestPanel2;
    defHard2 = bestHard2;
  } else {
    log2('final validation: default weights (fresh games)');
    defPanel2 = evalPanel(DEFAULT_WEIGHTS, P2_FINAL_PANEL_N);
    defHard2 = evalHard(DEFAULT_WEIGHTS, P2_FINAL_HARD_N);
    log2(`default panel: ${pct(defPanel2.winRate)} ${ci(defPanel2.wilson)} (n=${defPanel2.pooledGames}, nulls=${defPanel2.pooledNulls})`);
    log2(`default vs HardAI: ${pct(defHard2.winRate)} ${ci(defHard2.wilson)} (n=${defHard2.games}, nulls=${defHard2.nulls})`);
  }

  const panelDiff2 = bestPanel2.winRate - defPanel2.winRate;
  const hardDiff2 = bestHard2.winRate - defHard2.winRate;
  const finalValidation2 = {
    best: { configId: inc2.id, weights: inc2.vector, panel: bestPanel2, hardAI: bestHard2 },
    default: { configId: 'default', weights: DEFAULT_WEIGHTS, panel: defPanel2, hardAI: defHard2 },
    comparison: {
      panelDiff: panelDiff2,
      panelNonOverlap: bestPanel2.wilson[0] > defPanel2.wilson[1],
      hardDiff: hardDiff2,
      hardNonOverlap: bestHard2.wilson[0] > defHard2.wilson[1],
    },
  };
  persist2(true, { finalValidation: finalValidation2 });

  // Overall best-weights.json (supersedes the phase-1 file).
  writeFileSync(resolve(OUT_DIR, 'best-weights.json'), JSON.stringify({
    generatedAt: new Date().toISOString(),
    wallTimeMsPhase1: phase1Log.wallTimeMs,
    wallTimeMsPhase2: el2(),
    protocol: {
      phase1: phase1Log.protocol,
      phase2: { panelN: P2_N, confirmN: P2_CONFIRM_N, finalPanelN: P2_FINAL_PANEL_N, finalHardN: P2_FINAL_HARD_N, maxConfigs: P2_MAX_CONFIGS },
      selectionRule: 'A config replaces the default only if its pooled panel win rate beats the incumbent with non-overlapping Wilson 95% CIs AND a fresh independent dual re-eval confirms it. Otherwise the default weights are kept.',
    },
    defaultWeights: DEFAULT_WEIGHTS,
    bestWeights: inc2.vector,
    improvedOverDefault: !vectorsEqual(inc2.vector, DEFAULT_WEIGHTS),
    phase1: {
      configsTried: phase1Log.configsTried,
      accepted: (phase1Log.configs as ConfigLog[]).filter(c => c.kept).map(c => c.id),
      baselinePanelWinRate: phase1Log.incumbent.panelWinRate,
    },
    phase2: { configsTried: count2, accepted: configs2.filter(c => c.kept).map(c => c.id) },
    finalValidation: finalValidation2,
  }, null, 2));

  console.log('\n=== PHASE 2 COMPLETE ===');
  console.log(`wall time: ${(el2() / 1000).toFixed(1)}s, configs tried: ${count2}`);
  console.log(`accepted: ${configs2.filter(c => c.kept).map(c => c.id).join(', ') || 'none'}`);
  console.log(`best weights (${inc2.id}): ${JSON.stringify(inc2.vector)}`);
  console.log(`final validation (fresh games, Wilson 95% CIs):`);
  console.log(`  panel   best ${pct(bestPanel2.winRate)} ${ci(bestPanel2.wilson)} vs default ${pct(defPanel2.winRate)} ${ci(defPanel2.wilson)} → diff ${(panelDiff2 * 100).toFixed(2)}pp nonOverlap=${finalValidation2.comparison.panelNonOverlap}`);
  console.log(`  HardAI  best ${pct(bestHard2.winRate)} ${ci(bestHard2.wilson)} vs default ${pct(defHard2.winRate)} ${ci(defHard2.wilson)} → diff ${(hardDiff2 * 100).toFixed(2)}pp nonOverlap=${finalValidation2.comparison.hardNonOverlap}`);
}

const MODE = process.argv.includes('--phase2') ? 'phase2' : 'phase1';
try {
  if (MODE === 'phase2') phase2(); else phase1();
} catch (err) {
  console.error('SWEEP FAILED:', err);
  try { persist(false, { error: String(err) }); } catch { /* ignore */ }
  process.exit(1);
}
