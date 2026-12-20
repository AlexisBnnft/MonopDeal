/**
 * Head-to-head arena: HeuristicAI (new, uncommitted) vs HardAI (PPO model) vs heuristics.
 * 2-player round robin, win rates + Wilson 95% CIs.
 * Run: npx -y tsx scripts/arena-heuristic-check.ts [gamesPerPair]
 */
import { simulateGame } from '../packages/ai/src/Simulator.js';
import { HeuristicAI } from '../packages/server/src/game/ai/HeuristicAI.js';
import { HardAI } from '../packages/server/src/game/ai/HardAI.js';
import { MediumAI } from '../packages/server/src/game/ai/MediumAI.js';
import { HoarderAI } from '../packages/server/src/game/ai/HoarderAI.js';
import { AggressiveAI } from '../packages/server/src/game/ai/AggressiveAI.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';

const GAMES = parseInt(process.argv[2] || '300', 10);

function wilson(wins: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

const agents: Record<string, () => AIStrategy> = {
  HeuristicAI: () => new HeuristicAI(),
  HardAI: () => new HardAI(),
  MediumAI: () => new MediumAI(),
  HoarderAI: () => new HoarderAI(),
  AggressiveAI: () => new AggressiveAI(),
};

const ids = Object.keys(agents);
console.log(`\n=== Head-to-head arena: ${GAMES} games per pair (2 players) ===\n`);

const results: Record<string, Record<string, { wins: number; games: number }>> = {};
for (const a of ids) {
  results[a] = {};
  for (const b of ids) {
    if (a === b) continue;
    let wins = 0, games = 0, turns = 0;
    for (let i = 0; i < GAMES; i++) {
      // alternate seats to cancel first-player advantage
      const entries = i % 2 === 0
        ? [{ id: 'p1', name: a, strategy: agents[a]() }, { id: 'p2', name: b, strategy: agents[b]() }]
        : [{ id: 'p1', name: b, strategy: agents[b]() }, { id: 'p2', name: a, strategy: agents[a]() }];
      const res = simulateGame(entries);
      if (!res) continue; // stalemate cap
      games++;
      turns += res.turns;
      const winnerName = res.winnerName;
      if (winnerName === a) wins++;
    }
    results[a][b] = { wins, games };
    const [lo, hi] = wilson(wins, games);
    console.log(
      `${a.padEnd(14)} vs ${b.padEnd(14)} : ${((wins / games) * 100).toFixed(1)}% win ` +
      `[${(lo * 100).toFixed(1)}%, ${(hi * 100).toFixed(1)}%]  (n=${games}, avg turns ${(turns / games).toFixed(1)})`
    );
  }
}

// Overall win rate per agent
console.log('\n=== Overall ===');
for (const a of ids) {
  let w = 0, g = 0;
  for (const b of ids) {
    if (a === b) continue;
    w += results[a][b].wins; g += results[a][b].games;
  }
  const [lo, hi] = wilson(w, g);
  console.log(`${a.padEnd(14)} : ${((w / g) * 100).toFixed(1)}% [${(lo * 100).toFixed(1)}%, ${(hi * 100).toFixed(1)}%] over ${g} games`);
}
