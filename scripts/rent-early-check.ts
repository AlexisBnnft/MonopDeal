/**
 * rent-early-check.ts — mesure les « loyers précoces à banques vides » :
 * la policy joue une carte loyer alors que TOUS les adversaires ont une
 * banque vide (bankTotal == 0). C'est l'observation utilisateur qui a motivé
 * le fix du reward loyer (bonus payé au play-time au lieu de la collecte).
 *
 * La policy est pilotée via DecisionDriver + loadPolicyNet (même chemin que
 * le worker/arena) ; les adversaires sont des HeuristicAI pilotés
 * Simulator-style. Sortie : taux de loyers précoces à vide par format.
 *
 * Usage : npx tsx scripts/rent-early-check.ts <weights.json> [gamesParFormat]
 */

import { readFileSync } from 'node:fs';
import { GameEngine } from '../packages/server/src/game/GameEngine.js';
import { DecisionDriver } from '../packages/server/src/game/ai/decisions/DecisionDriver.js';
import { sortHand } from '../packages/server/src/game/ai/decisions/sortHand.js';
import { IDX_PLAY_SLOT_BASE } from '../packages/server/src/game/ai/decisions/types.js';
import { HeuristicAI } from '../packages/server/src/game/ai/HeuristicAI.js';
import type { AIStrategy } from '../packages/server/src/game/ai/types.js';
import type { AnyCard } from '@monopoly-deal/shared';

// Import dynamique : loadPolicy n'existe pas dans toutes les lignées du repo
// (ex. worktree feat/ui-revamp) et n'est de toute façon inutile en mode --heuristic.
let loadPolicyNet: any = null;
let encodeForPolicy: any = null;
let argmaxPolicy: any = null;

const args = process.argv.slice(2);
const heuristicMode = args.includes('--heuristic');
const positional = args.filter(a => a !== '--heuristic');
const weightsPath = positional[0];
const gamesPerFormat = parseInt(positional[1] ?? '20', 10);
if (!heuristicMode && !weightsPath) {
  console.error('usage: npx tsx scripts/rent-early-check.ts <weights.json|--heuristic> [gamesParFormat]');
  process.exit(2);
}
let net: any = null;

/** mulberry32 — même PRNG que arena-runner/episode. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function feedDiscard(strategy: AIStrategy, engine: GameEngine): void {
  const s = strategy as AIStrategy & { setDiscardPile?: (cards: AnyCard[]) => void };
  if (typeof s.setDiscardPile === 'function') s.setDiscardPile(engine.getFullDiscardPile());
}

function payableIds(engine: GameEngine, playerId: string): string[] {
  const me = engine.getState().players.find(p => p.id === playerId);
  if (!me) return [];
  const ids = me.bank.map(c => c.id);
  for (const s of me.propertySets) for (const c of s.cards) ids.push(c.id);
  for (const c of me.orphans ?? []) ids.push(c.id);
  return ids;
}

function playGame(playerCount: number, seed: number) {
  const original = Math.random;
  Math.random = mulberry32(seed);
  try {
    const players = [{ id: 'p0', name: heuristicMode ? 'HEUR' : 'PPO' }];
    for (let i = 1; i < playerCount; i++) players.push({ id: `p${i}`, name: `H${i}` });
    const engine = new GameEngine(players);
    const driver = new DecisionDriver(engine, 'p0');
    const opponents = new Map<string, AIStrategy>();
    for (let i = 1; i < playerCount; i++) opponents.set(`p${i}`, new HeuristicAI());
    // En mode --heuristic, p0 est piloté comme les adversaires (Simulator-style).
    const p0Strategy: AIStrategy | null = heuristicMode ? new HeuristicAI() : null;

    let earlyRentEmpty = 0;
    let earlyRentEmptyRound = 0;
    let rentsPlayed = 0;
    let decisions = 0;
    let iterations = 0;
    const maxIterations = Math.round((3000 * playerCount) / 2);

    // Compte un loyer joué par p0 (via playCard direct ou via driver.choose).
    // turnNumber s'incrémente À CHAQUE tour de joueur (advanceTurn) : le
    // « tour 1 » ressenti par un joueur en 4j est turnNumber 2–4. On compte
    // donc aussi le premier ROUND (turnNumber <= playerCount).
    const noteRentPlay = (state: ReturnType<GameEngine['getState']>, card: AnyCard | undefined) => {
      if (card?.type !== 'rent') return;
      rentsPlayed++;
      const opponentsEmpty = state.players.filter(p => p.id !== 'p0').every(p => p.bankTotal === 0);
      if (opponentsEmpty && state.turnNumber === 1) earlyRentEmpty++;
      if (opponentsEmpty && state.turnNumber <= playerCount) earlyRentEmptyRound++;
    };

    const s0 = engine.getState();
    engine.draw(s0.players[s0.currentPlayerIndex].id);

    while (iterations++ < maxIterations) {
      const state = engine.getState();
      if (state.phase === 'finished' || state.winnerId) break;

      const dp = p0Strategy ? null : driver.current();
      if (dp) {
        decisions++;
        const input = encodeForPolicy(net!, state, engine.getHand('p0'), 'p0', dp, engine.getFullDiscardPile());
        const idx = argmaxPolicy(net!, input);
        // Inspection AVANT l'application : play slot d'une carte loyer ?
        if (idx >= IDX_PLAY_SLOT_BASE && idx < IDX_PLAY_SLOT_BASE + 15) {
          noteRentPlay(state, sortHand(engine.getHand('p0'))[idx - IDX_PLAY_SLOT_BASE]);
        }
        const res = driver.choose(idx);
        if (res.error) engine.endTurn('p0');
        continue;
      }

      const pa = state.pendingAction;
      if (pa) {
        if (pa.jsnChain) {
          const counterId = pa.jsnChain.awaitingCounterFrom;
          if (counterId === 'p0' && p0Strategy) {
            feedDiscard(p0Strategy, engine);
            const response = p0Strategy.chooseResponse(state, engine.getHand('p0'), 'p0', pa);
            engine.respond('p0', response.accept, response.accept ? response.paymentCardIds : undefined);
          } else {
            engine.respond(counterId, false);
          }
          continue;
        }
        const targetId = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
        if (!targetId) break;
        const strat = targetId === 'p0' ? p0Strategy : opponents.get(targetId);
        if (!strat) { engine.respond(targetId, false); continue; }
        feedDiscard(strat, engine);
        const response = strat.chooseResponse(state, engine.getHand(targetId), targetId, pa);
        const r = engine.respond(targetId, response.accept, response.accept ? response.paymentCardIds : undefined);
        if (r.error) engine.respond(targetId, true, payableIds(engine, targetId));
        continue;
      }

      const currentId = state.players[state.currentPlayerIndex]?.id;
      if (!currentId) break;
      if (state.turnPhase === 'draw') { engine.draw(currentId); continue; }
      const strat = currentId === 'p0' ? p0Strategy : opponents.get(currentId);
      if (!strat) { engine.endTurn(currentId); continue; } // p0 piloté par le net sans dp : fin de tour
      if (state.turnPhase === 'discard') {
        const hand = engine.getHand(currentId);
        if (hand.length > 7) {
          feedDiscard(strat, engine);
          const ids = strat.chooseDiscard(hand);
          const r = engine.discard(currentId, ids);
          if (r.error) engine.discard(currentId, hand.slice(7).map(c => c.id));
        } else {
          engine.discard(currentId, []);
        }
        continue;
      }
      if (state.turnPhase === 'action') {
        if (state.actionsRemaining <= 0) { engine.endTurn(currentId); continue; }
        feedDiscard(strat, engine);
        decisions++;
        const hand = engine.getHand(currentId);
        const action = strat.chooseAction(state, hand, currentId);
        if (!action || action.type === 'end-turn') { engine.endTurn(currentId); continue; }
        if (currentId === 'p0') {
          noteRentPlay(state, hand.find(c => c.id === action.cardId));
        }
        const r = engine.playCard(currentId, action.cardId, action.opts);
        if (r.error) engine.endTurn(currentId);
        continue;
      }
      break;
    }
    return { earlyRentEmpty, earlyRentEmptyRound, rentsPlayed, decisions };
  } finally {
    Math.random = original;
  }
}

async function main(): Promise<void> {
  if (!heuristicMode) {
    ({ loadPolicyNet, encodeForPolicy, argmaxPolicy } = await import('../packages/ai/src/infer/loadPolicy.js'));
    net = loadPolicyNet(JSON.parse(readFileSync(weightsPath, 'utf8')));
  }
  console.log(heuristicMode ? 'policy: HeuristicAI (mode --heuristic)' : `policy: v${net.version} — ${weightsPath}`);

  for (const playerCount of [2, 3, 4]) {
  let early = 0, earlyRound = 0, rents = 0, decisions = 0;
  for (let g = 0; g < gamesPerFormat; g++) {
    const r = playGame(playerCount, 1000 + g * 7 + playerCount);
    early += r.earlyRentEmpty;
    earlyRound += r.earlyRentEmptyRound;
    rents += r.rentsPlayed;
    decisions += r.decisions;
  }
  console.log(
    `${playerCount}j : ${gamesPerFormat} parties | loyers=${rents} | ` +
    `loyer tour 1 strict à banques vides=${early} | premier ROUND à banques vides=${earlyRound} ` +
    `(${(earlyRound / Math.max(gamesPerFormat, 1)).toFixed(2)}/partie) | décisions=${decisions}`,
  );
}
}

main().catch((e) => { console.error(e); process.exit(1); });
