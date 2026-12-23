/**
 * Eval arena (docs/rl-architecture.md section 9) — independent evaluation of a
 * `monopdeal-ppo-v2` policy checkpoint against the heuristic bots.
 *
 * Plays N games (default 300) against EACH heuristic (RandomAI, EasyAI,
 * MediumAI, AggressiveAI, HoarderAI, HeuristicAI) in a 2-player setting (policy + 1
 * heuristic) and a 4-player setting (policy + 3 copies of the same heuristic),
 * in-process via the shared episode runner (arena-runner.ts). The policy seat
 * is driven greedily (argmax) through DecisionDriver + InferNetwork; heuristic
 * seats are driven Simulator-style with JSN-chain counters auto-declined.
 * The policy seat alternates position between games to cancel seat-order bias.
 *
 * Reports per opponent and setting: win rate with Wilson 95% confidence
 * interval and average turns, plus an overall summary. This is a report, not
 * a gate: exit code is 0 after any successful run regardless of win rates
 * (exit 1 only on usage/weights-load errors).
 *
 * Usage: npx -y tsx packages/ai/src/eval-arena.ts [gamesPerOpponent] [weightsPath] [--opponents A,B] [--settings 2,3,4]
 *   gamesPerOpponent  default 300
 *   weightsPath       default packages/ai/data/best-model.json (resolved
 *                     relative to this file, so any cwd works)
 *   --opponents       comma-separated subset of opponent names (default all)
 *   --settings        comma-separated player counts in {2,3,4} (default 2,3,4)
 *   --seed N          seed the deck shuffle per game (seed + game index) for
 *                     reproducible, paired comparisons between policies
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadPolicyNet, type PolicyNet } from './infer/loadPolicy.js';
import { RandomAI } from '../../server/src/game/ai/RandomAI.js';
import { EasyAI } from '../../server/src/game/ai/EasyAI.js';
import { MediumAI } from '../../server/src/game/ai/MediumAI.js';
import { AggressiveAI } from '../../server/src/game/ai/AggressiveAI.js';
import { HoarderAI } from '../../server/src/game/ai/HoarderAI.js';
import { HeuristicAI } from '../../server/src/game/ai/HeuristicAI.js';
import type { AIStrategy } from '../../server/src/game/ai/types.js';
import { playEpisode, type SeatSpec } from './arena-runner.js';

const DEFAULT_GAMES = 300;
const DEFAULT_WEIGHTS_PATH = fileURLToPath(new URL('../data/best-model.json', import.meta.url));
const Z_95 = 1.959964;

const OPPONENTS: { name: string; make: () => AIStrategy }[] = [
  { name: 'RandomAI', make: () => new RandomAI() },
  { name: 'EasyAI', make: () => new EasyAI() },
  { name: 'MediumAI', make: () => new MediumAI() },
  { name: 'AggressiveAI', make: () => new AggressiveAI() },
  { name: 'HoarderAI', make: () => new HoarderAI() },
  { name: 'HeuristicAI', make: () => new HeuristicAI() },
];

const SETTINGS = [2, 3, 4] as const;

function fail(message: string): never {
  console.error(`eval-arena: error: ${message}`);
  process.exit(1);
}

interface LoadedModel {
  net: PolicyNet;
  meta: Record<string, unknown>;
}

function loadModel(path: string): LoadedModel {
  let doc: unknown;
  try {
    doc = JSON.parse(readFileSync(path, 'utf8'));
  } catch (e) {
    fail(`cannot read weights file '${path}': ${e instanceof Error ? e.message : String(e)}`);
  }
  const format = (doc as Record<string, unknown> | null)?.format;
  if (format !== 'monopdeal-ppo-v2' && format !== 'monopdeal-ppo-v3') {
    fail(
      `weights file '${path}' has format ${JSON.stringify(format ?? null)}, expected 'monopdeal-ppo-v2' ` +
      `or 'monopdeal-ppo-v3' (docs/rl-architecture.md section 4, docs/architecture-v3.md).\n` +
      `  Note: the currently committed packages/ai/data/best-model.json is the OLD pre-v2 format\n` +
      `  (256 features / 95 actions, no "format" field) and is incompatible with the policy nets.\n` +
      `  Export a checkpoint from the Python training stack first, then pass its path as argv[2].`,
    );
  }
  try {
    return { net: loadPolicyNet(doc), meta: doc as Record<string, unknown> };
  } catch (e) {
    fail(`weights file '${path}' failed to load: ${e instanceof Error ? e.message : String(e)}`);
  }
}

/** Wilson score interval for a binomial proportion (95% when z = 1.96). */
function wilsonInterval(wins: number, games: number, z = Z_95): [number, number] {
  if (games === 0) return [0, 0];
  const p = wins / games;
  const denom = 1 + (z * z) / games;
  const centre = (p + (z * z) / (2 * games)) / denom;
  const margin = (z / denom) * Math.sqrt((p * (1 - p)) / games + (z * z) / (4 * games * games));
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

interface MatchupStats {
  games: number;
  wins: number;
  turnsSum: number;
  truncated: number;
  errors: number;
}

function runMatchup(net: PolicyNet, opponent: typeof OPPONENTS[number], playerCount: number, games: number, seedBase: number | undefined): MatchupStats {
  const stats: MatchupStats = { games: 0, wins: 0, turnsSum: 0, truncated: 0, errors: 0 };
  for (let g = 0; g < games; g++) {
    const policySeat = g % playerCount; // alternate seat to cancel order bias
    const seats: SeatSpec[] = [];
    for (let i = 0; i < playerCount; i++) {
      seats.push(i === policySeat
        ? { kind: 'policy', name: 'Policy', net }
        : { kind: 'heuristic', name: opponent.name, make: opponent.make });
    }
    // Seeded per game index: two policies run with the same --seed face
    // identical deck shuffles (paired comparison, lower variance).
    // maxIterations scales with player count: 3p/4p games legitimately need
    // more driver iterations (more seats -> more engine mutations per turn);
    // the flat 3000 cap truncated ~58% of multi-player games.
    const result = playEpisode(seats, {
      ...(seedBase === undefined ? {} : { seed: seedBase + g }),
      maxIterations: Math.round((3000 * playerCount) / 2),
    });
    stats.games++;
    if (result.winnerSeat === policySeat) stats.wins++;
    stats.turnsSum += result.turns;
    if (result.truncated) stats.truncated++;
    stats.errors += result.errors;
  }
  return stats;
}

function pct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

function reportRow(label: string, s: MatchupStats): string {
  const [lo, hi] = wilsonInterval(s.wins, s.games);
  const avgTurns = s.games > 0 ? s.turnsSum / s.games : 0;
  const flag = s.truncated > 0 || s.errors > 0
    ? `  (truncated: ${s.truncated}, fallbacks: ${s.errors})`
    : '';
  return `  ${label.padEnd(14)} ${String(s.games).padStart(5)} ${String(s.wins).padStart(5)} `
    + `${pct(s.wins / Math.max(1, s.games)).padStart(6)}  `
    + `[${pct(lo)}, ${pct(hi)}]`.padEnd(21)
    + `${avgTurns.toFixed(1).padStart(8)}${flag}`;
}

function argValue(args: string[], flag: string): string | undefined {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : undefined;
}

function main(): void {
  const args = process.argv.slice(2);
  const positional = args.filter((a) => !a.startsWith('--'));
  const gamesArg = positional[0];
  const games = gamesArg === undefined ? DEFAULT_GAMES : Number.parseInt(gamesArg, 10);
  if (!Number.isFinite(games) || games <= 0) {
    fail(`gamesPerOpponent must be a positive integer, got '${gamesArg}'`);
  }
  const weightsPath = positional[1] ?? DEFAULT_WEIGHTS_PATH;

  const oppFilter = argValue(args, '--opponents');
  const opponents = oppFilter
    ? OPPONENTS.filter((o) => oppFilter.split(',').map((s) => s.trim()).includes(o.name))
    : OPPONENTS;
  if (opponents.length === 0) fail(`--opponents matched nothing: '${oppFilter}'`);

  const settingsFilter = argValue(args, '--settings');
  const settings = settingsFilter
    ? settingsFilter.split(',').map((s) => Number.parseInt(s.trim(), 10))
    : [...SETTINGS];
  for (const pc of settings) {
    if (![2, 3, 4].includes(pc)) fail(`--settings must be player counts in {2,3,4}, got '${settingsFilter}'`);
  }

  const seedArg = argValue(args, '--seed');
  const seedBase = seedArg === undefined ? undefined : Number.parseInt(seedArg, 10);
  if (seedBase !== undefined && !Number.isFinite(seedBase)) fail(`--seed must be an integer, got '${seedArg}'`);

  const { net, meta } = loadModel(weightsPath);

  console.log('MonopDeal eval arena (docs/rl-architecture.md section 9, docs/architecture-v3.md)');
  console.log(`  weights:    ${weightsPath}`);
  console.log(`  checkpoint: ${String(meta.checkpointId ?? '(unknown)')}  trained: ${String(meta.trainedAt ?? '(unknown)')}`);
  console.log(`  policy:     greedy argmax via DecisionDriver + policy net v${net.version} (${String(meta.arch ?? 'ln-resmlp-v1')})`);
  console.log(`  games:      ${games} per opponent per setting; policy seat alternates position`);
  console.log(`  opponents:  ${opponents.map((o) => o.name).join(', ')}`);
  console.log(`  settings:   ${settings.join(', ')} player(s)`);
  console.log(`  seed:       ${seedBase === undefined ? '(unseeded)' : `${seedBase} (+game index), paired shuffles`}`);
  console.log('');

  const started = Date.now();
  const allStats: MatchupStats[] = [];
  const header = `  ${'Opponent'.padEnd(14)} ${'Games'.padStart(5)} ${'Wins'.padStart(5)} ${'Win%'.padStart(6)}  ${'Wilson 95% CI'.padEnd(21)}${'AvgTurns'.padStart(8)}`;

  for (const playerCount of settings) {
    const desc = playerCount === 2
      ? '2-player (policy vs 1 heuristic)'
      : playerCount === 3
        ? '3-player (policy + 2 copies of the same heuristic)'
        : '4-player (policy + 3 copies of the same heuristic)';
    console.log(`${desc}:`);
    console.log(header);
    for (const opponent of opponents) {
      process.stdout.write(`  ... running ${opponent.name} (${games} games)`);
      const stats = runMatchup(net, opponent, playerCount, games, seedBase);
      process.stdout.write('\r');
      console.log(reportRow(opponent.name, stats));
      allStats.push(stats);
    }
    console.log('');
  }

  // Overall summary: pooled across every opponent and setting.
  const total: MatchupStats = { games: 0, wins: 0, turnsSum: 0, truncated: 0, errors: 0 };
  for (const s of allStats) {
    total.games += s.games;
    total.wins += s.wins;
    total.turnsSum += s.turnsSum;
    total.truncated += s.truncated;
    total.errors += s.errors;
  }
  const [lo, hi] = wilsonInterval(total.wins, total.games);
  const macroWinRate = allStats.reduce((acc, s) => acc + s.wins / Math.max(1, s.games), 0) / allStats.length;
  const elapsed = ((Date.now() - started) / 1000).toFixed(1);

  console.log('Overall summary (pooled across all opponents and settings):');
  console.log(`  win rate:  ${total.wins}/${total.games} = ${pct(total.wins / Math.max(1, total.games))}  Wilson 95% CI [${pct(lo)}, ${pct(hi)}]`);
  console.log(`  macro-avg of per-matchup win rates: ${pct(macroWinRate)}`);
  console.log(`  avg turns: ${(total.turnsSum / Math.max(1, total.games)).toFixed(1)}`);
  if (total.truncated > 0 || total.errors > 0) {
    console.log(`  warnings:  ${total.truncated} truncated games, ${total.errors} defensive fallbacks`);
  }
  console.log(`  elapsed:   ${elapsed}s`);
  console.log('');
  console.log('Report only — exit code 0 regardless of win rates.');
}

main();
