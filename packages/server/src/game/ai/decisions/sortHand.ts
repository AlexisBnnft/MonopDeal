import {
  PROPERTY_COLORS,
  type AnyCard, type WildcardCard,
} from '@monopoly-deal/shared';

// ─── Deterministic hand sorting ───────────────────────────────────────────
// Moved from packages/ai/src/rl/ActionSpace.ts (spec section 2).
// Hand slots throughout the DecisionDriver index layout are positions in
// sortHand(hand), so this ordering is part of the action-space contract.

const TYPE_ORDER: Record<string, number> = {
  money: 0, property: 1, property_wildcard: 2, rent: 3, action: 4,
};
const ACTION_TYPE_ORDER: Record<string, number> = {
  pass_go: 0, deal_breaker: 1, sly_deal: 2, forced_deal: 3,
  debt_collector: 4, its_my_birthday: 5, house: 6, hotel: 7,
  just_say_no: 8, double_the_rent: 9,
};
const COLOR_ORDER: Record<string, number> = Object.fromEntries(
  PROPERTY_COLORS.map((c, i) => [c, i]),
);

export function cardSortKey(card: AnyCard): number {
  const typeOrd = TYPE_ORDER[card.type] ?? 5;
  let sub = 0;
  if (card.type === 'money') sub = card.value;
  else if (card.type === 'property') sub = COLOR_ORDER[card.color] ?? 0;
  else if (card.type === 'property_wildcard') {
    const wc = card as WildcardCard;
    sub = wc.currentColor ? COLOR_ORDER[wc.currentColor] : 0;
  } else if (card.type === 'action') sub = ACTION_TYPE_ORDER[card.actionType] ?? 0;
  else if (card.type === 'rent') {
    const colors = card.colors === 'all' ? PROPERTY_COLORS : card.colors;
    sub = COLOR_ORDER[colors[0]] ?? 0;
  }
  return typeOrd * 1000 + sub;
}

export function sortHand(hand: AnyCard[]): AnyCard[] {
  return [...hand].sort((a, b) => cardSortKey(a) - cardSortKey(b));
}
