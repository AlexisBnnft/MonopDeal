import { displayName, type AnyCard } from '@monopoly-deal/shared';
import { MONEY_TINT } from './cards/Card.tsx';

interface Props {
  cards: AnyCard[];
}

/**
 * Compact bank representation for opponents: small value chips instead of
 * full cards. Shows the denomination breakdown at a glance without taking
 * the space of a full card fan. Money cards get their bill tint; banked
 * action/rent cards get a neutral chip.
 */
export function BankChips({ cards }: Props) {
  if (cards.length === 0) {
    return <span className="bank-chips-empty">Vide</span>;
  }

  // Group by value, show count when duplicates: "4M×2" instead of "4M 4M".
  const groups = new Map<number, { count: number; cards: AnyCard[] }>();
  for (const c of cards) {
    const g = groups.get(c.value);
    if (g) { g.count++; g.cards.push(c); }
    else groups.set(c.value, { count: 1, cards: [c] });
  }

  const sorted = [...groups.entries()].sort((a, b) => a[0] - b[0]);

  return (
    <div className="bank-chips">
      {sorted.map(([value, { count, cards: groupCards }]) => {
        const isMoney = groupCards[0].type === 'money';
        const tint = isMoney ? (MONEY_TINT[value] ?? MONEY_TINT[1]) : 'var(--cream-2)';
        const title = groupCards.map(c => displayName(c)).join(', ');
        return (
          <span
            key={value}
            className="bank-chip"
            style={{ background: tint }}
            title={title}
          >
            {value}M{count > 1 ? `×${count}` : ''}
          </span>
        );
      })}
    </div>
  );
}
