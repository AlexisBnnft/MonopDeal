/**
 * A/B direct : HeuristicAI (working tree) vs baseline figée (git HEAD au moment
 * de la création du fichier __baseline_HeuristicAI.ts).
 *
 * Usage :
 *   npx tsx scripts/ab-heuristic.ts [games] [--refresh-baseline]
 *
 * - games : nombre de parties (défaut 2000), sièges alternés pour annuler
 *   l'avantage du premier joueur.
 * - --refresh-baseline : ré-extrait la baseline depuis git HEAD (à utiliser
 *   uniquement quand on veut changer de référence).
 *
 * Le fichier packages/server/src/game/ai/__baseline_HeuristicAI.ts est un
 * artefact temporaire : le supprimer quand la session d'A/B est terminée.
 */
import { execSync } from 'child_process';
import { writeFileSync, existsSync } from 'fs';
import { fileURLToPath } from 'url';
import { dirname, resolve } from 'path';
import { simulateGame } from '../packages/ai/src/Simulator.js';

/** PRNG déterministe : mêmes graines pour NEW et BASE -> decks appariés. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const SEED_BASE = 123456789;

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const baselineRel = 'packages/server/src/game/ai/__baseline_HeuristicAI.ts';
const baselineAbs = resolve(root, baselineRel);

const GAMES = parseInt(process.argv[2] || '2000', 10);

if (process.argv.includes('--refresh-baseline') || !existsSync(baselineAbs)) {
  const src = execSync('git show HEAD:packages/server/src/game/ai/HeuristicAI.ts', {
    cwd: root, encoding: 'utf-8', maxBuffer: 64 * 1024 * 1024,
  });
  writeFileSync(baselineAbs, src);
  console.log(`baseline extraite de git HEAD -> ${baselineRel}`);
}

async function main() {
  const { HeuristicAI: NewAI } = await import('../packages/server/src/game/ai/HeuristicAI.js');
  const { HeuristicAI: BaseAI } = await import('../packages/server/src/game/ai/__baseline_HeuristicAI.js');

function wilson(wins: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

let wins = 0, games = 0, nulls = 0, turns = 0;
const t0 = Date.now();
for (let i = 0; i < GAMES; i++) {
  Math.random = mulberry32(SEED_BASE + i); // deck identique pour les deux bras
  const entries = i % 2 === 0
    ? [{ id: 'p1', name: 'NEW', strategy: new NewAI() }, { id: 'p2', name: 'BASE', strategy: new BaseAI() }]
    : [{ id: 'p1', name: 'BASE', strategy: new BaseAI() }, { id: 'p2', name: 'NEW', strategy: new NewAI() }];
  const res = simulateGame(entries);
  if (!res) { nulls++; continue; }
  games++;
  turns += res.turns;
  if (res.winnerName === 'NEW') wins++;
}
const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
const [lo, hi] = wilson(wins, games);
console.log(`NEW vs BASE : ${((wins / games) * 100).toFixed(1)}% [${(lo * 100).toFixed(1)}%, ${(hi * 100).toFixed(1)}%]`);
console.log(`n=${games} (nulls/stalemates=${nulls}), avg turns ${(turns / games).toFixed(1)}, ${elapsed}s`);
}

main().catch((e) => { console.error(e); process.exit(1); });
