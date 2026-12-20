/**
 * A/B contre des adversaires externes : NEW (working tree) vs BASE (baseline
 * figée), chacun affrontant HardAI (PPO) et MediumAI. Permet de détecter les
 * améliorations qui exploitent une faiblesse précise d'un adversaire, que le
 * self-play miroir lave.
 *
 * Usage : npx tsx scripts/ab-vs-field.ts [gamesParMatchup]
 *
 * HardAI/PPO et MediumAI sont sans état de partie : une instance est réutilisée
 * (chargement du modèle 16 Mo une seule fois). HeuristicAI a un état de partie
 * (discardPile…) : instance fraîche à chaque partie.
 */
import { simulateGame } from '../packages/ai/src/Simulator.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';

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

const GAMES = parseInt(process.argv[2] || '400', 10);

function wilson(wins: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

async function main() {
  const newMod = await import('../packages/server/src/game/ai/HeuristicAI.js');
  const NewAI = newMod.HeuristicAI;
  // --set KEY=VALEUR : override de weights pour le bras NEW uniquement
  // (le bras BASE utilise le module figé, avec sa propre copie des weights).
  for (const arg of process.argv.filter(a => a.startsWith('--set='))) {
    const [k, v] = arg.slice(6).split('=');
    (newMod.weights as any)[k] = parseFloat(v);
    console.log(`  [set] ${k} = ${v}`);
  }
  // --weights=fichier.json : applique un jeu de weights complet (ex. sortie de sweep-4p)
  const weightsArg = process.argv.find(a => a.startsWith('--weights='));
  if (weightsArg) {
    const { readFileSync } = await import('fs');
    const w = JSON.parse(readFileSync(weightsArg.slice(10), 'utf-8'));
    Object.assign(newMod.weights, w);
    console.log(`  [weights] chargés depuis ${weightsArg.slice(10)}`);
  }
  const { HeuristicAI: BaseAI } = await import('../packages/server/src/game/ai/__baseline_HeuristicAI.js');
  const { HardAI } = await import('../packages/server/src/game/ai/HardAI.js');
  const { MediumAI } = await import('../packages/server/src/game/ai/MediumAI.js');
  const { HoarderAI } = await import('../packages/server/src/game/ai/HoarderAI.js');
  const { AggressiveAI } = await import('../packages/server/src/game/ai/AggressiveAI.js');

  // --players N (2-5, défaut 2) ; --p4 conservé comme alias de --players 4.
  const playersArg = process.argv.find(a => a.startsWith('--players='));
  const N = playersArg ? parseInt(playersArg.split('=')[1], 10)
    : process.argv.includes('--p4') ? 4 : 2;

  // Panel mixte cyclé pour remplir N-1 sièges ; HardAI x(N-1) en face.
  const panelCycle = [() => new MediumAI(), () => new AggressiveAI(), () => new HoarderAI()];
  const field: Record<string, AIStrategy[]> = {
    [`panel x${N - 1}`]: Array.from({ length: N - 1 }, (_, i) => panelCycle[i % 3]()),
  };
  if (!process.argv.includes('--no-hardai')) {
    field[`HardAI x${N - 1}`] = Array.from({ length: N - 1 }, () => new HardAI());
  }

  async function matchup(label: string, makeHero: () => AIStrategy, foeName: string) {
    const foes = field[foeName];
    const nPlayers = foes.length + 1;
    let wins = 0, games = 0, nulls = 0;
    const t0 = Date.now();
    for (let i = 0; i < GAMES; i++) {
      Math.random = mulberry32(SEED_BASE + i); // deck identique pour NEW et BASE
      const hero = makeHero();
      // Le siège du héros tourne pour annuler l'avantage de position.
      const heroSeat = i % nPlayers;
      const entries: { id: string; name: string; strategy: AIStrategy }[] = [];
      let f = 0;
      for (let seat = 0; seat < nPlayers; seat++) {
        if (seat === heroSeat) {
          entries.push({ id: `p${seat}`, name: 'HERO', strategy: hero });
        } else {
          entries.push({ id: `p${seat}`, name: 'FOE', strategy: foes[f++] });
        }
      }
      const res = simulateGame(entries);
      if (!res) { nulls++; continue; }
      games++;
      if (res.winnerName === 'HERO') wins++;
    }
    const [lo, hi] = wilson(wins, games);
    const secs = ((Date.now() - t0) / 1000).toFixed(0);
    console.log(`${label.padEnd(5)} vs ${foeName.padEnd(13)} : ${((wins / games) * 100).toFixed(1)}% [${(lo * 100).toFixed(1)}, ${(hi * 100).toFixed(1)}] (n=${games}, nulls=${nulls}, ${secs}s)`);
    return wins / games;
  }

  console.log(`\n=== A/B vs field (${N} joueurs), ${GAMES} games par matchup ===\n`);
  for (const foe of Object.keys(field)) {
    const rNew = await matchup('NEW', () => new NewAI(), foe);
    const rBase = await matchup('BASE', () => new BaseAI(), foe);
    const delta = (rNew - rBase) * 100;
    console.log(`  -> delta NEW-BASE vs ${foe} : ${delta >= 0 ? '+' : ''}${delta.toFixed(1)}pp\n`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
