/**
 * Sweep des weights de HeuristicAI en MULTI-JOUEURS (2j/3j/4j).
 * Descente coordonnée sur les weights clés, graines appariées (mêmes decks
 * pour chaque config), fitness = win rate moyen vs panel (Medium/Aggressive/
 * Hoarder cyclés) sur 2j, 3j et 4j. Gate : amélioration > SEUIL pp.
 *
 * Usage : npx tsx scripts/sweep-4p.ts [timeBoxMs] [gamesParEval]
 * Défauts : timeBox 20 min, 1200 games par eval et par nombre de joueurs.
 *
 * Écrit le meilleur jeu de weights dans scripts/sweep-results/sweep-4p-best.json.
 * Le module weights est muté entre les evals (lu à chaque appel par HeuristicAI).
 */
import { writeFileSync, mkdirSync } from 'fs';
import { simulateGame } from '../packages/ai/src/Simulator.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';

const TIME_BOX_MS = parseInt(process.argv[2] || '1200000', 10);
const GAMES = parseInt(process.argv[3] || '1200', 10);
const SEED_BASE = 123456789;
const ACCEPT_PP = 0.5; // amélioration minimale pour accepter un changement

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function main() {
  const { HeuristicAI, weights } = await import('../packages/server/src/game/ai/HeuristicAI.js');
  const { MediumAI } = await import('../packages/server/src/game/ai/MediumAI.js');
  const { AggressiveAI } = await import('../packages/server/src/game/ai/AggressiveAI.js');
  const { HoarderAI } = await import('../packages/server/src/game/ai/HoarderAI.js');

  const panelCycle = [() => new MediumAI(), () => new AggressiveAI(), () => new HoarderAI()];
  const t0 = Date.now();
  const log = (...args: any[]) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s]`, ...args);

  function evalVsPanel(N: number): number {
    const foes: AIStrategy[] = Array.from({ length: N - 1 }, (_, i) => panelCycle[i % 3]());
    let wins = 0, games = 0;
    for (let i = 0; i < GAMES; i++) {
      Math.random = mulberry32(SEED_BASE + i);
      const heroSeat = i % N;
      const entries: { id: string; name: string; strategy: AIStrategy }[] = [];
      let f = 0;
      for (let seat = 0; seat < N; seat++) {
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

  /** Fitness : win rate moyen sur 2j/3j/4j vs panel (graines appariées). */
  function fitness(): number {
    return (evalVsPanel(2) + evalVsPanel(3) + evalVsPanel(4)) / 3;
  }

  const SWEEP: { key: string; values: number[] }[] = [
    { key: 'W_MONEY', values: [8, 12, 16, 20] },
    { key: 'W_COMPLETE', values: [700, 1000, 1400] },
    { key: 'W_COLOR', values: [14, 20, 26] },
    { key: 'W_URGENCY', values: [1.5, 2, 2.5] },
    { key: 'W_URGENCY_THRESHOLD', values: [1.5, 2, 2.5] },
    { key: 'W_NEAR_WEIGHT', values: [0.3, 0.5, 0.8] },
    { key: 'W_PROP_GIFT', values: [20, 32, 45] },
    { key: 'W_DTR_ACTION_COST', values: [10, 20, 30] },
    { key: 'W_DEAL_BREAKER', values: [900, 1200, 1500] },
    { key: 'W_DENIAL', values: [200, 300, 450] },
    { key: 'W_STEAL_COST', values: [5, 10, 20] },
    { key: 'W_PASSGO_EARLY', values: [45, 65, 85] },
    { key: 'W_PASSGO_LATE', values: [10, 20, 30] },
    { key: 'W_JSN_RENT', values: [5, 6, 8] },
    { key: 'W_JSN_RENT_LOW', values: [3, 4, 5] },
    { key: 'W_JSN_RISK', values: [0.5, 1, 1.5] },
  ];

  const best: Record<string, number> = { ...(weights as any) };
  let bestFit = fitness();
  log(`fitness initial = ${(bestFit * 100).toFixed(2)}%`);

  for (let pass = 1; pass <= 2; pass++) {
    log(`--- passe ${pass} ---`);
    for (const { key, values } of SWEEP) {
      if (Date.now() - t0 > TIME_BOX_MS) { log('time box atteint, arrêt'); break; }
      const current = (weights as any)[key];
      let bestVal = current;
      for (const v of values) {
        if (v === current) continue;
        if (Date.now() - t0 > TIME_BOX_MS) break;
        (weights as any)[key] = v;
        const fit = fitness();
        const delta = (fit - bestFit) * 100;
        log(`${key}=${v} : fitness ${(fit * 100).toFixed(2)}% (delta ${delta >= 0 ? '+' : ''}${delta.toFixed(2)}pp)`);
        if (delta > ACCEPT_PP) { bestFit = fit; bestVal = v; }
      }
      (weights as any)[key] = bestVal;
      best[key] = bestVal;
      if (bestVal !== current) log(`  -> ${key} : ${current} => ${bestVal} (fitness ${(bestFit * 100).toFixed(2)}%)`);
    }
    if (Date.now() - t0 > TIME_BOX_MS) break;
  }

  mkdirSync('scripts/sweep-results', { recursive: true });
  writeFileSync('scripts/sweep-results/sweep-4p-best.json', JSON.stringify(best, null, 2));
  log(`TERMINÉ. fitness finale = ${(bestFit * 100).toFixed(2)}%`);
  log('best weights -> scripts/sweep-results/sweep-4p-best.json');
  console.log(JSON.stringify(best));
}

main().catch((e) => { console.error(e); process.exit(1); });
