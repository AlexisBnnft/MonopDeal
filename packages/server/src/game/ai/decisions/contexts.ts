import {
  PROPERTY_COLORS,
  type AnyCard, type GameState, type Player, type PropertyColor,
  type PropertySet, type WildcardCard,
} from '@monopoly-deal/shared';
import type { PlayCardOpts } from '../types.js';
import { sortHand } from './sortHand.js';
import {
  IDX_BANK_SLOT_BASE, IDX_DISCARD_SLOT_BASE, IDX_END_TURN, IDX_ENTER_REARRANGE,
  IDX_PARAM_SLOT_BASE, IDX_PAY_FINISH, IDX_PAY_SLOT_BASE, IDX_PLAY_SLOT_BASE,
  IDX_REARRANGE_SKIP, IDX_REARRANGE_SLOT_BASE, IDX_RESPOND_ACCEPT, IDX_RESPOND_REJECT,
  MAX_HAND_SLOTS, MAX_PARAM_SLOTS, MAX_POOL_SLOTS,
  type DecisionCandidate, type ParamCandidate, type ParamKind,
} from './types.js';

// ─── Pure decision-context enumeration (spec sections 2.1-2.2) ─────────────
// Everything here is a pure function of (state, hand, myId) plus explicitly
// passed driver-transient state. DecisionDriver (engine-backed) and
// DriverPolicyStrategy (state-snapshot-backed) both build on these so the
// action space has a single source of truth.

export function propCount(set: PropertySet): number {
  let n = 0;
  for (const c of set.cards) {
    if (c.type === 'property' || c.type === 'property_wildcard') n++;
  }
  return n;
}

/** Règle 7.4 (miroir du moteur, GameEngine.playRent) : un set ne contenant
 *  que des jokers multicolores ('all') ne peut pas charger de loyer — il faut
 *  au moins une vraie propriété ou un joker 2-couleurs dans le set. */
export function hasRealProperty(set: PropertySet): boolean {
  return set.cards.some(c =>
    c.type === 'property' ||
    (c.type === 'property_wildcard' && (c as WildcardCard).colors !== 'all'));
}

export function opponentsOf(state: GameState, myId: string): Player[] {
  return state.players.filter(p => p.id !== myId);
}

/** Property/wildcard cards not in a complete set (stealable / swappable /
 *  offerable all share this definition, matching engine validation). */
export function loosePropertyCards(p: Player): AnyCard[] {
  const out: AnyCard[] = [];
  for (const set of p.propertySets) {
    if (set.isComplete) continue;
    for (const c of set.cards) {
      if (c.type === 'property' || c.type === 'property_wildcard') out.push(c);
    }
  }
  return out;
}

export function completeSetColors(p: Player): PropertyColor[] {
  return PROPERTY_COLORS.filter(c =>
    p.propertySets.some(s => s.color === c && s.isComplete));
}

/** Eligible house/hotel target set colors, PROPERTY_COLORS order.
 *  Mirrors the engine exactly (playAction house/hotel): find ANY set of the
 *  color matching all conditions (isComplete && !hasHouse for a house,
 *  isComplete && hasHouse && !hasHotel for a hotel). Duplicate-color sets are
 *  legal engine state (addPropertyToSets creates a new set when the existing
 *  one is complete), so checking only the FIRST set of the color would
 *  under-offer colors the engine would accept. */
export function eligibleUpgradeColors(me: Player, needsHouse: boolean): PropertyColor[] {
  return PROPERTY_COLORS.filter(c => {
    if (c === 'railroad' || c === 'utility') return false;
    return me.propertySets.some(s => s.color === c && s.isComplete
      && (needsHouse ? (s.hasHouse && !s.hasHotel) : !s.hasHouse));
  });
}

/** Colors a rent card can charge on, PROPERTY_COLORS order.
 *  Mirrors the engine EXACTLY (GameEngine.playRent): the FIRST set of the
 *  color is the one validated (non-empty + rule 7.4 hasRealProperty) and
 *  charged. Duplicate-color sets are legal engine state (addPropertyToSets
 *  creates a new set of a color when the existing one is complete), so a
 *  `some()` over all sets of the color would offer colors the engine rejects
 *  (it validates the first set only) — the PPO launch crash. */
export function rentColorsFor(card: AnyCard, me: Player): PropertyColor[] {
  if (card.type !== 'rent') return [];
  const valid = card.colors === 'all' ? PROPERTY_COLORS : card.colors;
  return PROPERTY_COLORS.filter(c => {
    if (!(valid as PropertyColor[]).includes(c)) return false;
    const set = me.propertySets.find(s => s.color === c);
    return !!set && set.cards.length > 0 && hasRealProperty(set);
  });
}

export interface TableWildcard {
  card: WildcardCard;
  setColor: PropertyColor;
}

/** Wildcards on my table, set order then card order. */
export function tableWildcards(me: Player): TableWildcard[] {
  const out: TableWildcard[] = [];
  for (const set of me.propertySets) {
    for (const c of set.cards) {
      if (c.type === 'property_wildcard') out.push({ card: c as WildcardCard, setColor: set.color });
    }
  }
  return out;
}

/** Valid rearrange target colors for a wildcard, excluding its current set
 *  color, PROPERTY_COLORS order. */
export function rearrangeColorCandidates(wc: WildcardCard, currentSetColor: PropertyColor): ParamCandidate[] {
  const valid = wc.colors === 'all' ? PROPERTY_COLORS : wc.colors;
  return PROPERTY_COLORS
    .filter(c => (valid as PropertyColor[]).includes(c) && c !== currentSetColor)
    .map(c => ({ label: `color ${c}`, color: c }));
}

/** Table wildcards that have at least one valid rearrange target. */
export function rearrangeableWildcards(me: Player): TableWildcard[] {
  return tableWildcards(me).filter(w =>
    rearrangeColorCandidates(w.card, w.setColor).length > 0);
}

// ─── Default-mode param chains (spec section 2.2) ──────────────────────────

/** Param chain for playing `card` in default mode, or null if the card is
 *  not playable in default mode (bank only). Empty array = immediate play. */
export function defaultChainFor(card: AnyCard): ParamKind[] | null {
  switch (card.type) {
    case 'money': return [];
    case 'property': return [];
    case 'property_wildcard': return ['wildcard-color'];
    case 'rent':
      return card.colors === 'all'
        ? ['rent-color', 'rent-target', 'rent-dtr']
        : ['rent-color', 'rent-dtr'];
    case 'action':
      switch (card.actionType) {
        case 'pass_go':
        case 'its_my_birthday': return [];
        case 'house':
        case 'hotel': return ['upgrade-set'];
        case 'debt_collector': return ['target-opponent'];
        case 'sly_deal': return ['target-opponent', 'steal-card'];
        case 'deal_breaker': return ['target-opponent', 'db-set'];
        case 'forced_deal': return ['target-opponent', 'fd-their-card', 'fd-my-card'];
        case 'just_say_no':
        case 'double_the_rent': return null; // reactive / combo only
      }
  }
}

export interface ParamContextInput {
  kind: ParamKind;
  card: AnyCard;              // the card being played
  state: GameState;
  hand: AnyCard[];
  myId: string;
  opts: PlayCardOpts;         // assembled so far
  selectedDtrIds: string[];   // DTRs already stacked in this chain
}

/** Candidates for a param context, in spec order. The caller maps them
 *  positionally onto slots 32..46. Only valid candidates are returned. */
export function paramCandidates(input: ParamContextInput): ParamCandidate[] {
  const { kind, card, state, hand, myId, opts, selectedDtrIds } = input;
  const me = state.players.find(p => p.id === myId);
  if (!me) return [];
  const opponents = opponentsOf(state, myId);

  switch (kind) {
    case 'wildcard-color': {
      if (card.type !== 'property_wildcard') return [];
      const wc = card as WildcardCard;
      // spec: wc.colors (tuple order), or all 10 in PROPERTY_COLORS order
      const colors = wc.colors === 'all' ? PROPERTY_COLORS : wc.colors;
      return (colors as PropertyColor[]).map(c => ({ label: `color ${c}`, color: c }));
    }
    case 'upgrade-set': {
      if (card.type !== 'action') return [];
      const needsHouse = card.actionType === 'hotel';
      return eligibleUpgradeColors(me, needsHouse)
        .map(c => ({ label: `set ${c}`, color: c }));
    }
    case 'target-opponent': {
      if (card.type !== 'action') return [];
      let eligible: Player[];
      switch (card.actionType) {
        case 'debt_collector':
          eligible = opponents;
          break;
        case 'sly_deal':
          eligible = opponents.filter(o => loosePropertyCards(o).length > 0);
          break;
        case 'deal_breaker':
          eligible = opponents.filter(o => completeSetColors(o).length > 0);
          break;
        case 'forced_deal':
          eligible = loosePropertyCards(me).length > 0
            ? opponents.filter(o => loosePropertyCards(o).length > 0)
            : [];
          break;
        default:
          return [];
      }
      return eligible.map(o => ({ label: `target ${o.name}`, targetPlayerId: o.id }));
    }
    case 'steal-card': {
      const target = state.players.find(p => p.id === opts.targetPlayerId);
      if (!target) return [];
      return loosePropertyCards(target)
        .map(c => ({ label: c.name, targetCardId: c.id }));
    }
    case 'db-set': {
      const target = state.players.find(p => p.id === opts.targetPlayerId);
      if (!target) return [];
      return completeSetColors(target)
        .map(c => ({ label: `set ${c}`, targetSetColor: c }));
    }
    case 'fd-their-card': {
      const target = state.players.find(p => p.id === opts.targetPlayerId);
      if (!target) return [];
      return loosePropertyCards(target)
        .map(c => ({ label: c.name, targetCardId: c.id }));
    }
    case 'fd-my-card': {
      return loosePropertyCards(me)
        .map(c => ({ label: c.name, offeredCardId: c.id }));
    }
    case 'rent-color': {
      return rentColorsFor(card, me)
        .map(c => ({ label: `color ${c}`, color: c }));
    }
    case 'rent-target': {
      return opponents.map(o => ({ label: `target ${o.name}`, targetPlayerId: o.id }));
    }
    case 'rent-dtr': {
      const out: ParamCandidate[] = [{
        label: selectedDtrIds.length > 0
          ? `finish (keep ${selectedDtrIds.length} DTR)`
          : 'no DTR',
        finishDtr: true,
      }];
      const actionsRemaining = state.actionsRemaining;
      for (const c of sortHand(hand)) {
        if (c.type !== 'action' || c.actionType !== 'double_the_rent') continue;
        if (selectedDtrIds.includes(c.id)) continue;
        // masked if 1+count > actionsRemaining, where count = DTRs that would
        // be used including this one (rent itself costs 1 action)
        const count = selectedDtrIds.length + 1;
        if (1 + count > actionsRemaining) continue;
        out.push({ label: `DTR ${c.name}`, dtrCardId: c.id });
      }
      return out;
    }
    case 'rearrange-color':
      return []; // handled via rearrangeColorCandidates (no play card)
  }
}

/** True if at least one full parameter chain for this card can complete
 *  (spec section 2.2: a hand slot candidate exists only then). */
export function chainCompletable(
  card: AnyCard, chain: ParamKind[], state: GameState, hand: AnyCard[], myId: string,
): boolean {
  if (chain.length === 0) return true;
  const first = paramCandidates({
    kind: chain[0], card, state, hand, myId, opts: {}, selectedDtrIds: [],
  });
  if (first.length === 0) return false;
  // wild rent additionally needs at least one opponent for rent-target
  if (chain.includes('rent-target') && opponentsOf(state, myId).length === 0) return false;
  // remaining steps are non-empty by construction whenever the first step
  // is (eligibility rules guarantee it), so no deeper simulation is needed.
  return true;
}

// ─── Context candidate builders ────────────────────────────────────────────

export function turnActionCandidates(state: GameState, hand: AnyCard[], myId: string): DecisionCandidate[] {
  const me = state.players.find(p => p.id === myId);
  if (!me) return [];
  const cands: DecisionCandidate[] = [{ index: IDX_END_TURN, label: 'end-turn' }];
  const sorted = sortHand(hand);
  const n = Math.min(sorted.length, MAX_HAND_SLOTS);
  for (let i = 0; i < n; i++) {
    const card = sorted[i];
    const chain = defaultChainFor(card);
    if (chain && chainCompletable(card, chain, state, hand, myId)) {
      cands.push({ index: IDX_PLAY_SLOT_BASE + i, label: `play ${card.name}`, sem: { cardId: card.id } });
    }
    if (card.type !== 'property' && card.type !== 'property_wildcard') {
      cands.push({ index: IDX_BANK_SLOT_BASE + i, label: `bank ${card.name}`, sem: { cardId: card.id } });
    }
  }
  if (tableWildcards(me).length > 0) {
    cands.push({ index: IDX_ENTER_REARRANGE, label: 'rearrange wildcards' });
  }
  return cands;
}

export function respondCandidates(hand: AnyCard[], isJsnCounter: boolean): DecisionCandidate[] {
  const hasJSN = hand.some(c => c.type === 'action' && c.actionType === 'just_say_no');
  const cands: DecisionCandidate[] = [];
  if (isJsnCounter) {
    // 79 = play JSN (masked unless held), 80 = decline (always)
    if (hasJSN) cands.push({ index: IDX_RESPOND_ACCEPT, label: 'counter with Just Say No' });
    cands.push({ index: IDX_RESPOND_REJECT, label: 'decline counter' });
  } else {
    cands.push({ index: IDX_RESPOND_ACCEPT, label: 'accept' });
    if (hasJSN) cands.push({ index: IDX_RESPOND_REJECT, label: 'reject with Just Say No' });
  }
  return cands;
}

// ─── Payment pool (spec section 2.2) ───────────────────────────────────────
// Bank cards + table cards + orphan pile (posed houses/hotels are payable,
// rule 8.1), excluding multicolor wildcards (the engine rejects those for
// payment and excludes them from total value). Sort: type order
// money/property/wildcard/action/rent, then value, then id.

const POOL_TYPE_ORDER: Record<string, number> = {
  money: 0, property: 1, property_wildcard: 2, action: 3, rent: 4,
};

export function payablePool(me: Player): AnyCard[] {
  const cards: AnyCard[] = [...me.bank];
  for (const set of me.propertySets) {
    for (const c of set.cards) {
      if (c.type === 'property_wildcard' && (c as WildcardCard).colors === 'all') continue;
      cards.push(c);
    }
  }
  // Rule 8.1: orphans (posed houses/hotels) are payable candidates, same
  // multicolor-wildcard exclusion as bank/property cards (rule 7.4).
  for (const c of me.orphans ?? []) {
    if (c.type === 'property_wildcard' && (c as WildcardCard).colors === 'all') continue;
    cards.push(c);
  }
  cards.sort((a, b) =>
    (POOL_TYPE_ORDER[a.type] ?? 5) - (POOL_TYPE_ORDER[b.type] ?? 5) ||
    a.value - b.value ||
    (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return cards;
}

export function paymentCandidates(
  pool: AnyCard[], selectedIds: Set<string>, paidSoFar: number, amountOwed: number,
): DecisionCandidate[] {
  const cands: DecisionCandidate[] = [];
  const selectable = pool.slice(0, MAX_POOL_SLOTS);
  let unselectedSelectable = false;
  for (let i = 0; i < selectable.length; i++) {
    if (selectedIds.has(selectable[i].id)) continue;
    unselectedSelectable = true;
    cands.push({ index: IDX_PAY_SLOT_BASE + i, label: `pay ${selectable[i].name}`, sem: { cardId: selectable[i].id } });
  }
  // Finish is masked unless paidSoFar >= amountOwed or no selectable cards
  // remain. Guard: an empty selection is only finishable when the pool is
  // empty (the engine rejects empty payments when the player has value).
  const finishOk =
    (paidSoFar >= amountOwed && (selectedIds.size > 0 || pool.length === 0)) ||
    !unselectedSelectable;
  if (finishOk) cands.push({ index: IDX_PAY_FINISH, label: 'finish payment' });
  return cands;
}

// ─── Discard / rearrange ───────────────────────────────────────────────────

export function discardCandidates(hand: AnyCard[]): DecisionCandidate[] {
  const sorted = sortHand(hand);
  const n = Math.min(sorted.length, MAX_HAND_SLOTS);
  const cands: DecisionCandidate[] = [];
  for (let i = 0; i < n; i++) {
    cands.push({ index: IDX_DISCARD_SLOT_BASE + i, label: `discard ${sorted[i].name}`, sem: { cardId: sorted[i].id } });
  }
  return cands;
}

export function rearrangeCandidates(me: Player): { candidates: DecisionCandidate[]; wildcards: TableWildcard[] } {
  const wildcards = rearrangeableWildcards(me).slice(0, MAX_HAND_SLOTS);
  const cands: DecisionCandidate[] = [{ index: IDX_REARRANGE_SKIP, label: 'skip rearrange' }];
  for (let i = 0; i < wildcards.length; i++) {
    cands.push({ index: IDX_REARRANGE_SLOT_BASE + i, label: `rearrange ${wildcards[i].card.name}`, sem: { cardId: wildcards[i].card.id } });
  }
  return { candidates: cands, wildcards };
}

/** Map param candidates positionally onto slots 32..46 (truncated to the
 *  15 available slots — known limitation, same as hand slots). Carries the
 *  ParamCandidate semantics into DecisionCandidate.sem for the v3 encoder. */
export function paramSlotCandidates(cands: ParamCandidate[]): DecisionCandidate[] {
  return cands.slice(0, MAX_PARAM_SLOTS).map((c, k) => ({
    index: IDX_PARAM_SLOT_BASE + k,
    label: c.label,
    sem: {
      color: c.color,
      targetPlayerId: c.targetPlayerId,
      targetCardId: c.targetCardId,
      offeredCardId: c.offeredCardId,
      targetSetColor: c.targetSetColor,
      dtrCardId: c.dtrCardId,
      finishDtr: c.finishDtr,
    },
  }));
}
