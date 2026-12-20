/**
 * Mesure la valeur de l'info confidentielle (mix des banques adverses) :
 * compare HeuristicAI avec W_FAIR_INFO=0 (état complet, défaut sim) contre
 * W_FAIR_INFO=1 (infos publiques seulement, règle 6.1), à graines appariées.
 *
 * Usage : npx tsx scripts/ab-fair.ts [gamesParMatchup] [--p4]
 */
import { simulateGame } from '../packages/ai/src/Simulator.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';

const GAMES = parseInt(process.argv[2] || '1500', 10);
const P4 = process.argv.includes('--p4');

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

function wilson(wins: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

async function main() {
  const { HeuristicAI, weights } = await import('../packages/server/src/game/ai/HeuristicAI.js');
  const { HardAI } = await import('../packages/server/src/game/ai/HardAI.js');
  const { MediumAI } = await import('../packages/server/src/game/ai/MediumAI.js');
  const { HoarderAI } = await import('../packages/server/src/game/ai/HoarderAI.js');
  const { AggressiveAI } = await import('../packages/server/src/game/ai/AggressiveAI.js');

  const field: Record<string, AIStrategy[]> = P4
    ? { 'panel(M+A+H)': [new MediumAI(), new AggressiveAI(), new HoarderAI()], 'HardAI x3': [new HardAI(), new HardAI(), new HardAI()] }
    : { HardAI: [new HardAI()], MediumAI: [new MediumAI()], AggressiveAI: [new AggressiveAI()], HoarderAI: [new HoarderAI()] };

  async function runArm(flag: number, foeName: string): Promise<number> {
    (weights as any).W_FAIR_INFO = flag;
    const foes = field[foeName];
    const nPlayers = foes.length + 1;
    let wins = 0, games = 0;
    for (let i = 0; i < GAMES; i++) {
      Math.random = mulberry32(SEED_BASE + i);
      const heroSeat = i % nPlayers;
      const entries: { id: string; name: string; strategy: AIStrategy }[] = [];
      let f = 0;
      for (let seat = 0; seat < nPlayers; seat++) {
        if (seat === heroSeat) entries.push({ id: `p${seat}`, name: 'HERO', strategy: new HeuristicAI() });
        else entries.push({ id: `p${seat}`, name: 'FOE', strategy: foes[f++] });
      }
      const res = simulateGame(entries);
      if (!res) continue;
      games++;
      if (res.winnerName === 'HERO') wins++;
    }
    return games > 0 ? wins / games : 0;
  }

  console.log(`\n=== Valeur de l'info banque (${P4 ? '4j' : '2j'}), ${GAMES} games/bras, graines appariées ===\n`);
  for (const foe of Object.keys(field)) {
    const full = await runArm(0, foe);
    const fair = await runArm(1, foe);
    const [lo, hi] = wilson(Math.round(fair * GAMES), GAMES);
    console.log(`vs ${foe.padEnd(13)} : full=${(full * 100).toFixed(1)}%  fair=${(fair * 100).toFixed(1)}% [${(lo * 100).toFixed(1)}, ${(hi * 100).toFixed(1)}]  delta=${((fair - full) * 100).toFixed(1)}pp`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
