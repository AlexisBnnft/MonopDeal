import {
  SET_SIZE, RENT_VALUES, PROPERTY_COLORS,
  type AnyCard, type PendingAction,
  type PropertyColor, type Player, type PropertySet, type WildcardCard, type RentCard,
  type ActionCard, type GameState,
} from '@monopoly-deal/shared';
import { buildDeck } from '../deck.js';
import type { AIStrategy, AIAction, AIResponse, PlayCardOpts } from './types.js';

/**
 * Heuristic bot: card-counting color focus, scored candidate actions,
 * threat-based Just Say No, and harm-aware payments.
 *
 * Design notes (weaknesses of MediumAI this exploits):
 * - Focuses on a few colors (cheap 2-card sets first) instead of spreading
 *   properties across all 10 colors, using card counting (full discard pile
 *   + visible table/banks) to detect dead colors.
 * - Uses Forced Deal and Sly Deal to complete sets (MediumAI never swaps).
 * - Plays Just Say No on big rents / debt collector (MediumAI only JSNs
 *   Deal Breaker and some Sly Deals).
 * - Pays with bank cards first, minimizes overpayment, and never hands the
 *   opponent a property that completes (or wins) one of their sets.
 * - Scores every legal candidate action and plays the best one, so the
 *   3-action budget goes to the highest-value plays (win > complete set >
 *   steal > rent > progress > bank).
 */

// ─── Tunable weights (exported so arena/tuning scripts can sweep them) ──
export const weights = {
  W_WIN: 1_000_000,        // a move that wins the game now
  W_COMPLETE: 1000,        // completing a set (non-winning)
  W_COLOR: 26,              // multiplier on colorValue for property plays (sweepé 4j : 20 => 26)
  W_MONEY: 12,             // points per M of expected income
  W_DTR_ACTION_COST: 20,   // opportunity cost per extra Double-the-Rent
  W_DEAL_BREAKER: 1200,    // stealing a complete set
  W_DENIAL: 300,           // extra Deal Breaker value vs a 2-set opponent
  W_STEAL_COST: 10,        // card cost for Sly/Forced Deal
  W_PASSGO_EARLY: 65,
  W_PASSGO_LATE: 20,
  W_URGENCY: 2,              // multiplier on completion/denial scores when the race is threatened
  W_URGENCY_THRESHOLD: 2,    // opponent threat (complete + W_NEAR_WEIGHT*near-complete) that triggers urgency
  W_NEAR_WEIGHT: 0.5,        // threat weight of a set one card away from completion
  W_USE_REARRANGE: 1,        // 1 = use free wildcard rearrangement, 0 = disabled (A/B testing)
  W_HAND_AWARE: 1,          // 1 = count own hand cards when judging color completability
  W_PROP_GIFT: 32,          // value per M of properties an opponent will pay with (I receive them)
  W_JSN_RENT: 6,             // JSN any rent >= this
  W_JSN_RENT_LOW: 4,         // JSN rent >= this when bank can't cover it
  W_JSN_RENT_DESPERATE: 4,   // JSN rent >= this vs a 2-set opponent
  W_JSN_RISK: 1.5,          // scaler on the estimated P(opponent holds a JSN) — 0 disables JSN-aware discounting (sweepé 4j : 1 => 1.5)
  W_FAIR_INFO: 0,            // 1 = exclut les banques adverses du card counting. Défaut 0 : la banque est publique depuis le retrait de la règle 6.1 (argent face visible), donc l'info est légitime et alignée sim/live
  W_BANK_TARGET: 8,          // cible de buffer bancaire (M) : en dessous, banquer de l'argent est sur-valorisé (défense contre les loyers payés en propriétés)
  W_BANK_BUFFER: 8,          // points par M de buffer manquant ajoutés au score de bancarisation d'une carte argent
};

// ─── Deck profile (static, for card counting) ───────────────────────────
interface DeckProfile {
  realProps: Record<PropertyColor, number>;
  wcPerColor: Record<PropertyColor, number>;
  jsn: number;
}

function emptyColorRecord(): Record<PropertyColor, number> {
  const r = {} as Record<PropertyColor, number>;
  for (const c of PROPERTY_COLORS) r[c] = 0;
  return r;
}

function computeDeckProfile(): DeckProfile {
  const realProps = emptyColorRecord();
  const wcPerColor = emptyColorRecord();
  let jsn = 0;
  for (const c of buildDeck()) {
    if (c.type === 'property') realProps[c.color]++;
    else if (c.type === 'property_wildcard') {
      const wc = c as WildcardCard;
      const colors = wc.colors === 'all' ? PROPERTY_COLORS : wc.colors;
      for (const col of colors) wcPerColor[col]++;
    } else if (c.type === 'action' && (c as ActionCard).actionType === 'just_say_no') {
      jsn++;
    }
  }
  return { realProps, wcPerColor, jsn };
}

const DECK_PROFILE = computeDeckProfile();

// ─── Small helpers ──────────────────────────────────────────────────────
function countProps(set: PropertySet): number {
  return set.cards.filter(c => c.type === 'property' || c.type === 'property_wildcard').length;
}

function cardColor(card: AnyCard): PropertyColor | null {
  if (card.type === 'property') return card.color;
  if (card.type === 'property_wildcard') return (card as WildcardCard).currentColor;
  return null;
}

/** Cards a player could pay with (mirrors GameEngine.getPlayerTotalValue).
 *  Utilise le total public bankTotal (règle 6.1) plutôt que le contenu de la
 *  banque : identique en sim, et correct même avec un état filtré en live. */
function payableValue(p: Player): number {
  let total = p.bankTotal ?? p.bank.reduce((s, c) => s + c.value, 0);
  for (const s of p.propertySets) {
    for (const c of s.cards) {
      if (c.type === 'property_wildcard' && (c as WildcardCard).colors === 'all') continue;
      total += c.value;
    }
  }
  for (const c of p.orphans) total += c.value;
  return total;
}

/** Total public de la banque (règle 6.1) — pas le contenu, confidentiel. */
function bankTotal(p: Player): number {
  return p.bankTotal ?? p.bank.reduce((s, c) => s + c.value, 0);
}

function completeSetCount(p: Player): number {
  return p.propertySets.filter(s => s.isComplete).length;
}

/** Menace d'un joueur : sets complets + sets à une carte de la complétion. */
function threatLevel(p: Player): number {
  const complete = completeSetCount(p);
  const near = p.propertySets.filter(s => !s.isComplete && countProps(s) >= SET_SIZE[s.color] - 1).length;
  return complete + weights.W_NEAR_WEIGHT * near;
}

/** Props in the non-complete set of `color` (0 if none — a new set would start). */
function effectiveCount(me: Player, color: PropertyColor): number {
  const s = me.propertySets.find(s => s.color === color && !s.isComplete);
  return s ? countProps(s) : 0;
}

function rentAmountFor(set: PropertySet): number {
  const n = countProps(set);
  if (n === 0) return 0;
  const idx = Math.min(n, RENT_VALUES[set.color].length) - 1;
  let amt = RENT_VALUES[set.color][idx] || 0;
  if (set.hasHouse) amt += 3;
  if (set.hasHotel) amt += 4;
  return amt;
}

function rentCovers(rc: RentCard, color: PropertyColor): boolean {
  return rc.colors === 'all' || rc.colors.includes(color);
}

interface Analysis {
  colorVal: Record<PropertyColor, number>;
  avail: Record<PropertyColor, number>;
  handCnt: Record<PropertyColor, number>;
  /** Just Say No cards already seen (discard, table, banks, my hand). */
  jsnSeen: number;
}

export class HeuristicAI implements AIStrategy {
  private discardPile: AnyCard[] = [];
  private lastState: GameState | null = null;
  private lastHand: AnyCard[] = [];
  private lastMyId: string | null = null;

  /** Called by the simulator with the full (public) discard pile. */
  setDiscardPile(cards: AnyCard[]): void {
    this.discardPile = cards;
  }

  // ─── Action selection ─────────────────────────────────────────────────

  chooseAction(state: GameState, hand: AnyCard[], myId: string): AIAction | null {
    if (hand.length === 0) return { type: 'end-turn' };
    this.lastState = state;
    this.lastHand = hand;
    this.lastMyId = myId;

    const me = state.players.find(p => p.id === myId);
    if (!me) return { type: 'end-turn' };
    const opponents = state.players.filter(p => p.id !== myId);
    const myComplete = completeSetCount(me);
    // Race threat: complete sets + sets one card away from completion.
    const oppThreat = opponents.reduce((m, o) => Math.max(m, threatLevel(o)), 0);
    // Urgency: an opponent close to winning changes our priorities.
    const urgency = oppThreat >= weights.W_URGENCY_THRESHOLD ? weights.W_URGENCY : 1;
    const { colorVal, avail, handCnt, jsnSeen } = this.analyze(state, hand, myId);
    const actionsLeft = state.actionsRemaining;

    interface Cand { score: number; action: AIAction }
    const cands: Cand[] = [];
    const add = (score: number, action: AIAction) => cands.push({ score, action });

    // ── Property / wildcard plays ──
    for (const card of hand) {
      if (card.type !== 'property' && card.type !== 'property_wildcard') continue;
      let colors: PropertyColor[];
      if (card.type === 'property') {
        colors = [card.color];
      } else {
        const wcColors = (card as WildcardCard).colors;
        colors = wcColors === 'all' ? PROPERTY_COLORS : wcColors;
      }
      for (const C of colors) {
        const count = effectiveCount(me, C);
        const completes = count + 1 >= SET_SIZE[C];
        const wins = completes && myComplete + 1 >= 3;
        let score: number;
        if (wins) {
          score = weights.W_WIN;
        } else {
          score = (completes ? weights.W_COMPLETE * urgency : 0) + colorVal[C] * weights.W_COLOR;
          if (!completes && count + handCnt[C] + avail[C] < SET_SIZE[C]) score -= 200; // dead color
          const incompleteSets = me.propertySets.filter(s => !s.isComplete).length;
          if (count === 0 && incompleteSets >= 3) score -= 30; // avoid spreading thin
          // Rule 7.4: a set holding only multicolor wildcards cannot charge rent.
          if (card.type === 'property_wildcard' && (card as WildcardCard).colors === 'all' && !completes) {
            const dest = me.propertySets.find(s => s.color === C && !s.isComplete);
            const hasReal = dest?.cards.some(c => c.type === 'property' || (c.type === 'property_wildcard' && (c as WildcardCard).colors !== 'all')) ?? false;
            if (!hasReal) score -= 15;
          }
        }
        const opts: PlayCardOpts = card.type === 'property' ? {} : { color: C };
        add(score, { type: 'play-card', cardId: card.id, opts });
      }
    }

    // ── Rent (with optional Double the Rent stacking) ──
    const dtrCards = hand.filter(c => c.type === 'action' && c.actionType === 'double_the_rent');
    for (const card of hand) {
      if (card.type !== 'rent') continue;
      const rc = card as RentCard;
      const colors = rc.colors === 'all' ? PROPERTY_COLORS : rc.colors;
      for (const C of colors) {
        const set = me.propertySets.find(s => s.color === C);
        if (!set || set.cards.length === 0) continue;
        const hasReal = set.cards.some(c =>
          c.type === 'property' ||
          (c.type === 'property_wildcard' && (c as WildcardCard).colors !== 'all'));
        if (!hasReal) continue; // rule 7.4: multicolor-wildcard-only sets can't charge rent
        const base = rentAmountFor(set);
        if (base <= 0) continue;

        // Payeurs potentiels : tous les adversaires solvables. Pour un loyer
        // sauvage (une seule cible), le choix de la cible est optimisé plus bas.
        const payers = opponents.filter(o => payableValue(o) > 0);
        if (payers.length === 0) continue;

        const maxDtr = Math.min(dtrCards.length, actionsLeft - 1);
        // Chaque payeur peut détenir un Just Say No : on décompte son paiement espéré.
        const payerRisk = new Map(payers.map(p => [p.id, this.jsnRisk(state, myId, p.id, jsnSeen)]));
        let bestScore = -Infinity;
        let bestK = 0;
        let bestTarget: string | undefined;
        // Loyer sauvage : un seul payeur (la cible choisie) ; loyer 2 couleurs : tous.
        const targetCandidates = rc.colors === 'all' ? payers : [null];
        for (const cand of targetCandidates) {
          const effectivePayers = cand ? [cand] : payers;
          for (let k = 0; k <= maxDtr; k++) {
            const amount = base * Math.pow(2, k);
            const expected = effectivePayers.reduce((s, p) => s + Math.min(amount, payableValue(p)) * (1 - (payerRisk.get(p.id) ?? 0)), 0);
            // Payers who can't cover from their bank pay with properties — which I receive.
            const gift = effectivePayers.reduce((s, p) => s + Math.max(0, Math.min(amount, payableValue(p)) - bankTotal(p)) * (1 - (payerRisk.get(p.id) ?? 0)), 0);
            const score = expected * weights.W_MONEY + gift * weights.W_PROP_GIFT - k * weights.W_DTR_ACTION_COST;
            if (score > bestScore) { bestScore = score; bestK = k; bestTarget = cand?.id; }
          }
        }
        if (bestScore <= 0) continue;

        const opts: PlayCardOpts = { color: C };
        if (rc.colors === 'all' && bestTarget) opts.targetPlayerId = bestTarget;
        if (bestK > 0) opts.doubleTheRentCardIds = dtrCards.slice(0, bestK).map(c => c.id);
        add(bestScore, { type: 'play-card', cardId: card.id, opts });
      }
    }

    // ── Sly Deal ──
    const slyDeal = hand.find(c => c.type === 'action' && c.actionType === 'sly_deal');
    if (slyDeal) {
      for (const opp of opponents) {
        const pJsn = this.jsnRisk(state, myId, opp.id, jsnSeen);
        for (const set of opp.propertySets) {
          if (set.isComplete) continue;
          for (const card of set.cards) {
            if (card.type !== 'property' && card.type !== 'property_wildcard') continue;
            const C = cardColor(card);
            if (!C) continue;
            const count = effectiveCount(me, C);
            const completes = count + 1 >= SET_SIZE[C];
            const wins = completes && myComplete + 1 >= 3;
            let score = wins ? weights.W_WIN : (completes ? weights.W_COMPLETE * urgency : 0) + colorVal[C] * weights.W_COLOR;
            if (countProps(set) >= SET_SIZE[set.color] - 1) score += 120 * urgency; // denial
            score = score * (1 - pJsn) - weights.W_STEAL_COST;
            add(score, {
              type: 'play-card', cardId: slyDeal.id,
              opts: { targetPlayerId: opp.id, targetCardId: card.id },
            });
          }
        }
      }
    }

    // ── Forced Deal ──
    const forcedDeal = hand.find(c => c.type === 'action' && c.actionType === 'forced_deal');
    if (forcedDeal) {
      const myOfferable: { card: AnyCard; color: PropertyColor }[] = [];
      for (const set of me.propertySets) {
        if (set.isComplete) continue;
        for (const card of set.cards) {
          if (card.type !== 'property' && card.type !== 'property_wildcard') continue;
          const C = cardColor(card);
          if (C) myOfferable.push({ card, color: C });
        }
      }
      if (myOfferable.length > 0) {
        for (const opp of opponents) {
          const oppComplete = completeSetCount(opp);
          const pJsn = this.jsnRisk(state, myId, opp.id, jsnSeen);
          for (const set of opp.propertySets) {
            if (set.isComplete) continue;
            for (const card of set.cards) {
              if (card.type !== 'property' && card.type !== 'property_wildcard') continue;
              const theirC = cardColor(card);
              if (!theirC) continue;
              for (const off of myOfferable) {
                const count = effectiveCount(me, theirC);
                const completes = count + 1 >= SET_SIZE[theirC];
                const wins = completes && myComplete + 1 >= 3;
                let score = wins
                  ? weights.W_WIN
                  : (completes ? weights.W_COMPLETE * urgency : 0) + colorVal[theirC] * weights.W_COLOR - colorVal[off.color] * weights.W_COLOR * 0.8;
                // Danger: the card I offer must not complete (or win) one of their sets.
                if (effectiveCount(opp, off.color) + 1 >= SET_SIZE[off.color]) {
                  score -= (oppComplete + 1 >= 3) ? weights.W_WIN : 400;
                }
                score = score * (1 - pJsn) - weights.W_STEAL_COST;
                add(score, {
                  type: 'play-card', cardId: forcedDeal.id,
                  opts: { targetPlayerId: opp.id, targetCardId: card.id, offeredCardId: off.card.id },
                });
              }
            }
          }
        }
      }
    }

    // ── Deal Breaker ──
    const dealBreaker = hand.find(c => c.type === 'action' && c.actionType === 'deal_breaker');
    if (dealBreaker) {
      for (const opp of opponents) {
        const oppComplete = completeSetCount(opp);
        const pJsn = this.jsnRisk(state, myId, opp.id, jsnSeen);
        for (const set of opp.propertySets) {
          if (!set.isComplete) continue;
          const wins = myComplete + 1 >= 3;
          let score = wins
            ? weights.W_WIN * (1 - pJsn)
            : (weights.W_DEAL_BREAKER + colorVal[set.color] * 5) * (1 - pJsn);
          if (oppComplete >= 2) score += weights.W_DENIAL * (1 - pJsn);
          score -= 40; // card cost + JSN risk
          add(score, {
            type: 'play-card', cardId: dealBreaker.id,
            opts: { targetPlayerId: opp.id, targetSetColor: set.color },
          });
        }
      }
    }

    // ── Debt Collector ──
    const debtCollector = hand.find(c => c.type === 'action' && c.actionType === 'debt_collector');
    if (debtCollector) {
      // Cible = gain espéré net de risque JSN (pas seulement le plus riche).
      let bestScore = -Infinity;
      let bestTarget: string | undefined;
      for (const opp of opponents) {
        if (payableValue(opp) <= 0) continue;
        const pJsn = this.jsnRisk(state, myId, opp.id, jsnSeen);
        const gain = Math.min(5, payableValue(opp)) * (1 - pJsn);
        const gift = Math.max(0, Math.min(5, payableValue(opp)) - bankTotal(opp)) * (1 - pJsn);
        const score = gain * weights.W_MONEY + gift * weights.W_PROP_GIFT - 15;
        if (score > bestScore) { bestScore = score; bestTarget = opp.id; }
      }
      if (bestTarget && bestScore > 0) {
        add(bestScore, {
          type: 'play-card', cardId: debtCollector.id,
          opts: { targetPlayerId: bestTarget },
        });
      }
    }

    // ── It's My Birthday ──
    const birthday = hand.find(c => c.type === 'action' && c.actionType === 'its_my_birthday');
    if (birthday) {
      const payers = opponents.filter(o => payableValue(o) > 0);
      if (payers.length > 0) {
        const gain = payers.reduce((s, p) => s + Math.min(2, payableValue(p)) * (1 - this.jsnRisk(state, myId, p.id, jsnSeen)), 0);
        const gift = payers.reduce((s, p) => s + Math.max(0, Math.min(2, payableValue(p)) - bankTotal(p)) * (1 - this.jsnRisk(state, myId, p.id, jsnSeen)), 0);
        add(gain * weights.W_MONEY + gift * weights.W_PROP_GIFT - 10, { type: 'play-card', cardId: birthday.id, opts: {} });
      }
    }

    // ── Pass Go (card advantage) ──
    const passGo = hand.find(c => c.type === 'action' && c.actionType === 'pass_go');
    if (passGo) {
      const early = state.turnNumber <= 16 || hand.length <= 5;
      add(early ? weights.W_PASSGO_EARLY : weights.W_PASSGO_LATE, { type: 'play-card', cardId: passGo.id, opts: {} });
    }

    // ── House / Hotel ──
    const house = hand.find(c => c.type === 'action' && c.actionType === 'house');
    if (house) {
      for (const set of me.propertySets) {
        if (!set.isComplete || set.hasHouse) continue;
        if (set.color === 'railroad' || set.color === 'utility') continue;
        const hasRentFor = hand.some(c => c.type === 'rent' && rentCovers(c as RentCard, set.color));
        add(hasRentFor ? 30 : 12, { type: 'play-card', cardId: house.id, opts: { color: set.color } });
      }
    }
    const hotel = hand.find(c => c.type === 'action' && c.actionType === 'hotel');
    if (hotel) {
      for (const set of me.propertySets) {
        if (!set.isComplete || !set.hasHouse || set.hasHotel) continue;
        if (set.color === 'railroad' || set.color === 'utility') continue;
        const hasRentFor = hand.some(c => c.type === 'rent' && rentCovers(c as RentCard, set.color));
        add(hasRentFor ? 40 : 15, { type: 'play-card', cardId: hotel.id, opts: { color: set.color } });
      }
    }

    // ── Bank money ──
    const bufferMissing = Math.max(0, weights.W_BANK_TARGET - bankTotal(me));
    for (const card of hand) {
      if (card.type === 'money') {
        // Buffer défensif : tant que la banque ne couvre pas un loyer type,
        // banquer de l'argent vaut plus que sa valeur faciale — payer un loyer
        // avec des propriétés cède des cartes à la table de l'adversaire.
        add(card.value * 1.5 + 5 + bufferMissing * weights.W_BANK_BUFFER, { type: 'play-card', cardId: card.id, opts: { asMoney: true } });
      }
    }

    // ── End turn ──
    add(0, { type: 'end-turn' });

    let best = cands[0];
    for (const c of cands) if (c.score > best.score) best = c;
    return best.action;
  }

  // ─── Free wildcard rearrangement (engine rule Fix 10, no action cost) ──

  chooseRearrange(state: GameState, hand: AnyCard[], myId: string): { cardId: string; toColor: PropertyColor }[] {
    if (!weights.W_USE_REARRANGE) return [];
    if (state.phase === 'finished' || state.winnerId) return [];
    const me = state.players.find(p => p.id === myId);
    if (!me) return [];
    const myComplete = completeSetCount(me);
    const { colorVal } = this.analyze(state, hand, myId);

    let best: { cardId: string; toColor: PropertyColor; score: number } | null = null;

    for (const set of me.propertySets) {
      for (const card of set.cards) {
        if (card.type !== 'property_wildcard') continue;
        const wc = card as WildcardCard;
        const colors = wc.colors === 'all' ? PROPERTY_COLORS : wc.colors;
        for (const C of colors) {
          if (C === set.color) continue;
          const destCount = effectiveCount(me, C);
          const destCompletes = destCount + 1 >= SET_SIZE[C];
          const srcCountAfter = countProps(set) - 1;
          const srcBreaks = set.isComplete && srcCountAfter < SET_SIZE[set.color];
          const completeAfter = myComplete - (srcBreaks ? 1 : 0) + (destCompletes ? 1 : 0);
          const wins = destCompletes && completeAfter >= 3;

          let score: number;
          if (wins) {
            score = weights.W_WIN;
          } else {
            score = 0;
            if (destCompletes && !srcBreaks) score += weights.W_COMPLETE; // net +1 set, free
            score += (colorVal[C] - colorVal[set.color]) * weights.W_COLOR * 0.5; // better color alignment
            if (srcBreaks) score -= 200; // never break a complete set unless it wins
            if (!destCompletes && destCount === 0) score -= 20; // don't scatter wildcards into new sets
          }
          if (score > (best?.score ?? 0)) best = { cardId: card.id, toColor: C, score };
        }
      }
    }

    return best && best.score > 0 ? [{ cardId: best.cardId, toColor: best.toColor }] : [];
  }

  // ─── Responses ────────────────────────────────────────────────────────

  chooseResponse(state: GameState, hand: AnyCard[], myId: string, pending: PendingAction): AIResponse {
    this.lastState = state;
    this.lastHand = hand;
    this.lastMyId = myId;

    const me = state.players.find(p => p.id === myId);
    if (!me) return { accept: true, paymentCardIds: [] };

    const hasJSN = hand.some(c => c.type === 'action' && c.actionType === 'just_say_no');
    if (hasJSN && this.shouldJSN(state, hand, me, pending)) {
      return { accept: false };
    }

    if (pending.type === 'deal_breaker' || pending.type === 'sly_deal' || pending.type === 'forced_deal') {
      return { accept: true, paymentCardIds: [] };
    }

    const amount = pending.amount ?? 0;
    return { accept: true, paymentCardIds: this.selectPayment(state, me, amount, pending.sourcePlayerId) };
  }

  private shouldJSN(state: GameState, hand: AnyCard[], me: Player, pending: PendingAction): boolean {
    const source = state.players.find(p => p.id === pending.sourcePlayerId);
    const sourceComplete = source ? completeSetCount(source) : 0;
    const { colorVal } = this.analyze(state, hand, me.id);

    switch (pending.type) {
      case 'deal_breaker':
        // A pending Deal Breaker means they target one of my complete sets.
        // A full set swing is always worth more than a JSN card.
        return true;

      case 'sly_deal': {
        const target = this.findMyCard(me, pending.targetCardId);
        if (!target) return false;
        const set = me.propertySets.find(s => s.cards.some(c => c.id === target.id));
        if (!set) return false; // orphan house/hotel — not worth a JSN
        const cnt = countProps(set);
        if (cnt >= SET_SIZE[set.color] - 1 && cnt >= 2) return true; // breaks a near-complete set
        if (sourceComplete >= 2) return true; // desperation: slow down a 2-set opponent
        return false;
      }

      case 'forced_deal': {
        const myCard = this.findMyCard(me, pending.requestedCardId);
        if (!myCard) return false;
        const mySet = me.propertySets.find(s => s.cards.some(c => c.id === myCard.id));
        if (!mySet) return false;
        const cnt = countProps(mySet);
        const myColor = cardColor(myCard);
        const theirCard = source ? this.findCard(source, pending.offeredCardId) : null;
        const theirColor = theirCard ? cardColor(theirCard) : null;
        const myLoss = myColor ? colorVal[myColor] * (cnt >= SET_SIZE[mySet.color] - 1 ? 3 : 1) : 0;
        const myGain = theirColor ? colorVal[theirColor] : 0;
        if (cnt >= SET_SIZE[mySet.color] - 1 && cnt >= 2 && myLoss > myGain) return true;
        if (sourceComplete >= 2 && myLoss > myGain) return true;
        return false;
      }

      case 'rent': {
        const amount = pending.amount ?? 0;
        const bank = bankTotal(me);
        if (amount >= weights.W_JSN_RENT) return true;
        if (amount >= weights.W_JSN_RENT_LOW && bank < amount) return true; // would have to pay with properties
        if (sourceComplete >= 2 && amount >= weights.W_JSN_RENT_DESPERATE) return true;
        return false;
      }

      case 'debt_collector': {
        const amount = pending.amount ?? 5;
        return bankTotal(me) < amount;
      }

      case 'its_my_birthday':
        return false; // 2M is not worth a 4M JSN card
    }
  }

  /**
   * Chooses payment cards: bank first, minimal overpayment, and never a card
   * that completes (or wins) one of the RECEIVER's sets (payment only ever goes
   * to the pending action's source).
   */
  private selectPayment(state: GameState, me: Player, amount: number, sourceId: string): string[] {
    interface PayCard { id: string; value: number; harm: number }
    const cards: PayCard[] = [];

    for (const c of me.bank) cards.push({ id: c.id, value: c.value, harm: 0 });

    for (const s of me.propertySets) {
      const cnt = countProps(s);
      for (const c of s.cards) {
        if (c.type === 'property_wildcard' && (c as WildcardCard).colors === 'all') continue; // illegal to pay
        if (c.type !== 'property' && c.type !== 'property_wildcard' &&
            !(c.type === 'action' && (c.actionType === 'house' || c.actionType === 'hotel'))) continue;
        let harm: number;
        if (s.isComplete) harm = 100; // breaks one of my complete sets
        else {
          const C = cardColor(c);
          harm = C && cnt >= SET_SIZE[s.color] - 1 ? 50 : 10;
        }
        const C = cardColor(c);
        if (C) {
          // Le paiement ne va qu'au source de l'action : seul son jeu compte.
          const receiver = state.players.find(p => p.id === sourceId);
          if (receiver && receiver.id !== me.id) {
            const oppCount = effectiveCount(receiver, C);
            if (oppCount + 1 >= SET_SIZE[C]) {
              harm += (completeSetCount(receiver) + 1 >= 3) ? 1000 : 200; // completes / wins their set
            } else if (oppCount > 0) {
              harm += 30;
            }
          }
        }
        cards.push({ id: c.id, value: c.value, harm });
      }
    }

    for (const c of me.orphans) cards.push({ id: c.id, value: c.value, harm: 5 });

    const totalPayable = cards.reduce((s, c) => s + c.value, 0);
    const need = Math.min(amount, totalPayable);
    if (need <= 0) return [];

    // Greedy: lowest harm first, then lowest value; stop once covered.
    const sorted = [...cards].sort((a, b) => a.harm - b.harm || a.value - b.value);
    const selected: PayCard[] = [];
    let sum = 0;
    for (const c of sorted) {
      if (sum >= need) break;
      selected.push(c);
      sum += c.value;
    }

    // Trim overpayment: drop cards while the rest still covers the need.
    let improved = true;
    while (improved) {
      improved = false;
      for (let i = selected.length - 1; i >= 0; i--) {
        if (sum - selected[i].value >= need) {
          sum -= selected[i].value;
          selected.splice(i, 1);
          improved = true;
          break;
        }
      }
    }

    return selected.map(c => c.id);
  }

  // ─── Discard ──────────────────────────────────────────────────────────

  chooseDiscard(hand: AnyCard[]): string[] {
    const excess = hand.length - 7;
    if (excess <= 0) return [];

    const state = this.lastState;
    const myId = this.lastMyId;
    const me = state && myId ? state.players.find(p => p.id === myId) : undefined;
    const colorVal = state && myId ? this.analyze(state, this.lastHand, myId).colorVal : null;

    const keep = (card: AnyCard): number => {
      if (card.type === 'money') return 30 + card.value * 3;
      const hasRent = hand.some(c => c.type === 'rent');

      if (card.type === 'action') {
        switch (card.actionType) {
          case 'just_say_no': return 100;
          case 'deal_breaker': return 90;
          case 'sly_deal': return 50;
          case 'forced_deal': return 50;
          case 'double_the_rent': return hasRent ? 45 : 15;
          case 'pass_go': return 40;
          case 'debt_collector': return 35;
          case 'its_my_birthday': return 30;
          case 'house':
            return me?.propertySets.some(s => s.isComplete && !s.hasHouse && s.color !== 'railroad' && s.color !== 'utility') ? 60 : 8;
          case 'hotel':
            return me?.propertySets.some(s => s.isComplete && s.hasHouse && !s.hasHotel && s.color !== 'railroad' && s.color !== 'utility') ? 65 : 8;
        }
      }

      if (card.type === 'rent') {
        if (me) {
          const rc = card as RentCard;
          const colors = rc.colors === 'all' ? PROPERTY_COLORS : rc.colors;
          if (colors.some(C => me.propertySets.some(s => s.color === C && s.cards.length > 0))) return 55;
        }
        return 12;
      }

      if (card.type === 'property' || card.type === 'property_wildcard') {
        let colors: PropertyColor[];
        if (card.type === 'property') {
          colors = [card.color];
        } else {
          const wcColors = (card as WildcardCard).colors;
          colors = wcColors === 'all' ? PROPERTY_COLORS : wcColors;
        }
        let best = 0;
        for (const C of colors) {
          let v = colorVal ? colorVal[C] * 12 : 10;
          if (me) {
            const cnt = effectiveCount(me, C);
            if (cnt + 1 >= SET_SIZE[C]) v += 80; // completes a set
            else if (cnt > 0) v += 20;
          }
          if (v > best) best = v;
        }
        return best;
      }

      return 10;
    };

    const scored = hand.map(c => ({ card: c, keep: keep(c) }));
    scored.sort((a, b) => a.keep - b.keep);
    return scored.slice(0, excess).map(s => s.card.id);
  }

  // ─── Analysis helpers ─────────────────────────────────────────────────

  private findCard(p: Player, cardId: string | undefined): AnyCard | null {
    if (!cardId) return null;
    for (const s of p.propertySets) {
      const c = s.cards.find(c => c.id === cardId);
      if (c) return c;
    }
    return p.orphans.find(c => c.id === cardId) ?? null;
  }

  private findMyCard(me: Player, cardId: string | undefined): AnyCard | null {
    return this.findCard(me, cardId);
  }

  /** Remaining (unseen) cards per color: real properties + usable wildcards.
   *  W_FAIR_INFO=1 : les banques adverses (confidentielles, règle 6.1) sont
   *  exclues du comptage — seul le contenu public (table, orphelins, défausse,
   *  ma main, ma banque) est compté. */
  private seenCounts(state: GameState, hand: AnyCard[], myId: string): { real: Record<PropertyColor, number>; wc: Record<PropertyColor, number>; jsnSeen: number } {
    const real = { ...DECK_PROFILE.realProps };
    const wc = { ...DECK_PROFILE.wcPerColor };
    let jsnSeen = 0;
    const seen: AnyCard[] = [...this.discardPile, ...hand];
    for (const p of state.players) {
      if (!weights.W_FAIR_INFO || p.id === myId) seen.push(...p.bank);
      seen.push(...p.orphans);
      for (const s of p.propertySets) seen.push(...s.cards);
    }
    for (const c of seen) {
      if (c.type === 'property') real[c.color]--;
      else if (c.type === 'property_wildcard') {
        const w = c as WildcardCard;
        const colors = w.colors === 'all' ? PROPERTY_COLORS : w.colors;
        for (const col of colors) wc[col]--;
      } else if (c.type === 'action' && (c as ActionCard).actionType === 'just_say_no') {
        jsnSeen++;
      }
    }
    return { real, wc, jsnSeen };
  }

  /**
   * Estimated probability that `targetId` holds at least one Just Say No.
   * Only 3 JSN exist in the deck; unseen JSN are distributed among the unseen
   * cards (draw pile + opponents' hands — my own hand is already counted as
   * seen). Hypergeometric approximated by independent draws.
   */
  private jsnRisk(state: GameState, myId: string, targetId: string, jsnSeen: number): number {
    if (weights.W_JSN_RISK <= 0) return 0;
    const unseenJsn = Math.max(0, DECK_PROFILE.jsn - jsnSeen);
    if (unseenJsn === 0) return 0;
    const target = state.players.find(p => p.id === targetId);
    const handCount = target?.handCount ?? 0;
    if (handCount === 0) return 0;
    let unseenCards = state.drawPileCount;
    for (const p of state.players) {
      if (p.id === myId) continue;
      unseenCards += p.handCount;
    }
    if (unseenCards <= unseenJsn) return Math.min(1, weights.W_JSN_RISK);
    const pNone = Math.pow((unseenCards - unseenJsn) / unseenCards, handCount);
    return Math.min(1, Math.max(0, (1 - pNone) * weights.W_JSN_RISK));
  }

  private analyze(state: GameState, hand: AnyCard[], myId: string): Analysis {
    const me = state.players.find(p => p.id === myId);
    const seen = this.seenCounts(state, hand, myId);
    const colorVal = emptyColorRecord();
    const avail = emptyColorRecord();
    const handCnt = emptyColorRecord();
    if (!me) return { colorVal, avail, handCnt, jsnSeen: seen.jsnSeen };

    // Cards in my own hand also make a color completable (they are subtracted
    // from the deck profile in seenCounts, so count them separately).
    if (weights.W_HAND_AWARE) {
      for (const c of hand) {
        if (c.type === 'property') handCnt[c.color]++;
        else if (c.type === 'property_wildcard') {
          const w = c as WildcardCard;
          const colors = w.colors === 'all' ? PROPERTY_COLORS : w.colors;
          for (const col of colors) handCnt[col]++;
        }
      }
    }

    for (const C of PROPERTY_COLORS) {
      const size = SET_SIZE[C];
      const count = effectiveCount(me, C);
      const complete = me.propertySets.some(s => s.color === C && s.isComplete);
      const a = Math.max(0, seen.real[C]) + Math.max(0, seen.wc[C]);
      avail[C] = a;
      const alive = count + handCnt[C] + a >= size;
      const maxRent = RENT_VALUES[C][RENT_VALUES[C].length - 1];

      let v = 0;
      v += (count / size) * 3;                       // my progress
      v += alive ? 1 : -2;                            // still completable?
      v += size === 2 ? 1.2 : size === 3 ? 0.6 : 0.3; // cheap sets first
      v += maxRent / 8;                               // rent potential
      v += Math.min(a / size, 1) * 0.5;               // availability
      if (complete) v += 0.5;                         // doubling up is possible
      colorVal[C] = v;
    }
    return { colorVal, avail, handCnt, jsnSeen: seen.jsnSeen };
  }
}
