/**
 * Diagnostic « exposition bancaire » d'HeuristicAI : mesure, en partie simulée,
 * le niveau de banque vs la valeur des propriétés sur table, et la part des
 * paiements de loyer/dette effectués avec des propriétés (cédées à l'adversaire)
 * plutôt qu'avec l'argent de la banque.
 *
 * Usage : npx tsx scripts/diag-bank.ts [games] [--players=N] [--set=K=V...]
 */
import { simulateGame } from '../packages/ai/src/Simulator.js';
import type { AIStrategy, AIAction, AIResponse } from '../packages/server/src/game/ai/types.js';
import type { GameState, AnyCard, PendingAction, PropertyColor } from '@monopoly-deal/shared';

const GAMES = parseInt(process.argv[2] || '300', 10);
const playersArg = process.argv.find(a => a.startsWith('--players='));
const N = playersArg ? parseInt(playersArg.split('=')[1], 10) : 2;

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

interface Stats {
  bankSamples: number[];
  tableSamples: number[];
  payTotal: number;
  payFromBank: number;
  payEvents: number;
  moneyInHandAtEndTurn: number;
  endTurns: number;
}

function tableValue(me: { propertySets: { cards: AnyCard[] }[] }): number {
  let v = 0;
  for (const s of me.propertySets) for (const c of s.cards) v += c.value;
  return v;
}

async function main() {
  const { HeuristicAI, weights } = await import('../packages/server/src/game/ai/HeuristicAI.js');
  const { MediumAI } = await import('../packages/server/src/game/ai/MediumAI.js');
  const { AggressiveAI } = await import('../packages/server/src/game/ai/AggressiveAI.js');
  const { HoarderAI } = await import('../packages/server/src/game/ai/HoarderAI.js');

  for (const arg of process.argv.filter(a => a.startsWith('--set='))) {
    const [k, v] = arg.slice(6).split('=');
    (weights as any)[k] = parseFloat(v);
  }

  const stats: Stats = { bankSamples: [], tableSamples: [], payTotal: 0, payFromBank: 0, payEvents: 0, moneyInHandAtEndTurn: 0, endTurns: 0 };

  /** Wrapper qui observe les décisions d'HeuristicAI sans les modifier. */
  class DiagWrap implements AIStrategy {
    constructor(private inner: HeuristicAI) {}
    setDiscardPile(cards: AnyCard[]) { this.inner.setDiscardPile(cards); }
    chooseAction(state: GameState, hand: AnyCard[], myId: string): AIAction | null {
      const me = state.players.find(p => p.id === myId);
      if (me) {
        stats.bankSamples.push(me.bankTotal);
        stats.tableSamples.push(tableValue(me));
      }
      const action = this.inner.chooseAction(state, hand, myId);
      if (action?.type === 'end-turn') {
        stats.endTurns++;
        stats.moneyInHandAtEndTurn += hand.filter(c => c.type === 'money').reduce((s, c) => s + c.value, 0);
      }
      return action;
    }
    chooseResponse(state: GameState, hand: AnyCard[], myId: string, pending: PendingAction): AIResponse {
      const res = this.inner.chooseResponse(state, hand, myId, pending);
      if (res.accept && res.paymentCardIds && res.paymentCardIds.length > 0 &&
          (pending.type === 'rent' || pending.type === 'debt_collector' || pending.type === 'its_my_birthday')) {
        const me = state.players.find(p => p.id === myId);
        const bankIds = new Set((me?.bank ?? []).map(c => c.id));
        stats.payEvents++;
        stats.payTotal += res.paymentCardIds.length;
        stats.payFromBank += res.paymentCardIds.filter(id => bankIds.has(id)).length;
      }
      return res;
    }
    chooseDiscard(hand: AnyCard[]): string[] { return this.inner.chooseDiscard(hand); }
    chooseRearrange(state: GameState, hand: AnyCard[], myId: string) { return this.inner.chooseRearrange(state, hand, myId); }
  }

  const panelCycle = [() => new MediumAI(), () => new AggressiveAI(), () => new HoarderAI()];
  let heroWins = 0, games = 0;
  for (let i = 0; i < GAMES; i++) {
    Math.random = mulberry32(SEED_BASE + i);
    const heroSeat = i % N;
    const entries: { id: string; name: string; strategy: AIStrategy }[] = [];
    let f = 0;
    for (let seat = 0; seat < N; seat++) {
      if (seat === heroSeat) entries.push({ id: `p${seat}`, name: 'HERO', strategy: new DiagWrap(new HeuristicAI()) });
      else entries.push({ id: `p${seat}`, name: 'FOE', strategy: panelCycle[f++ % 3]() });
    }
    const res = simulateGame(entries);
    if (!res) continue;
    games++;
    if (res.winnerName === 'HERO') heroWins++;
  }

  const avg = (a: number[]) => a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0;
  console.log(`\n=== Diag banque/exposition — ${N}j, ${games} parties vs panel ===`);
  console.log(`win rate héros          : ${((heroWins / games) * 100).toFixed(1)}%`);
  console.log(`banque moyenne          : ${avg(stats.bankSamples).toFixed(1)}M  (échantillons: ${stats.bankSamples.length})`);
  console.log(`valeur table moyenne    : ${avg(stats.tableSamples).toFixed(1)}M`);
  console.log(`ratio banque/table      : ${(avg(stats.bankSamples) / Math.max(1, avg(stats.tableSamples))).toFixed(2)}`);
  console.log(`paiements loyer/dette   : ${stats.payEvents} événements, ${stats.payTotal} cartes payées dont ${stats.payFromBank} depuis la banque (${stats.payTotal ? ((stats.payFromBank / stats.payTotal) * 100).toFixed(0) : 0}%)`);
  console.log(`argent en main à fin de tour : ${(stats.moneyInHandAtEndTurn / Math.max(1, stats.endTurns)).toFixed(1)}M en moyenne (${stats.endTurns} fins de tour)`);
}

main().catch((e) => { console.error(e); process.exit(1); });
