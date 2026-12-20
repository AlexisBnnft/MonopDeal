/**
 * Measure a PPO checkpoint on the MERGED engine (the one the user plays on).
 * Loads the checkpoint directly (old stack) and pits it vs improved HeuristicAI + MediumAI.
 * Run: npx -y tsx scripts/measure-checkpoint.ts <checkpoint.json> [games]
 */
import { readFileSync } from 'fs';
import { simulateGame } from '../packages/ai/src/Simulator.js';
import { PPONetwork } from '../packages/ai/src/rl/PPONetwork.js';
import { PPOStrategy } from '../packages/ai/src/rl/PPOStrategy.js';
import { HeuristicAI } from '../packages/server/src/game/ai/HeuristicAI.js';
import { MediumAI } from '../packages/server/src/game/ai/MediumAI.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';

const ckptPath = process.argv[2];
const GAMES = parseInt(process.argv[3] || '300', 10);
if (!ckptPath) { console.error('usage: measure-checkpoint.ts <checkpoint.json> [games]'); process.exit(1); }

const ckpt = JSON.parse(readFileSync(ckptPath, 'utf-8'));
// two schemas: best-model.json nests under {weights: {...}, elo, ...}; raw checkpoints
// store the weight arrays at top level (w1, b1, ...).
const weights = ckpt.weights ?? (ckpt.w1 ? ckpt : null);
if (!weights) { console.error('unrecognized checkpoint schema'); process.exit(1); }
const net = PPONetwork.fromJSON(weights);
const label = ckpt.checkpointId ?? ckptPath.split('/').pop();
console.log(`checkpoint: ${label} (trained elo field: ${ckpt.elo}, games: ${ckpt.totalGames})`);

function wilson(wins: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

function matchup(name: string, makeA: () => AIStrategy, makeB: () => AIStrategy, games: number) {
  let wins = 0, n = 0;
  for (let i = 0; i < games; i++) {
    const entries = i % 2 === 0
      ? [{ id: 'p1', name: 'A', strategy: makeA() }, { id: 'p2', name: 'B', strategy: makeB() }]
      : [{ id: 'p1', name: 'B', strategy: makeB() }, { id: 'p2', name: 'A', strategy: makeA() }];
    const res = simulateGame(entries);
    if (!res) continue;
    n++;
    if (res.winnerName === 'A') wins++;
  }
  const [lo, hi] = wilson(wins, n);
  console.log(`${label} vs ${name.padEnd(14)}: ${((wins / n) * 100).toFixed(1)}% [${(lo * 100).toFixed(1)}%, ${(hi * 100).toFixed(1)}%] (n=${n})`);
}

const makePPO = () => new PPOStrategy(PPONetwork.fromJSON(weights));
matchup('HeuristicAI', makePPO, () => new HeuristicAI(), GAMES);
matchup('MediumAI   ', makePPO, () => new MediumAI(), GAMES);
