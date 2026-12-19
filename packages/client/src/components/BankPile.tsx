import { motion, AnimatePresence } from 'framer-motion';
import { displayName, type AnyCard } from '@monopoly-deal/shared';
import { Card, type CardSize } from './cards/Card.tsx';

interface Props {
  cards: AnyCard[];
  size: CardSize;
  emptyLabel: string;
}

/** A player's bank, shown as a fanned pile of cards with its total. */
export function BankPile({ cards, size, emptyLabel }: Props) {
  const total = cards.reduce((s, c) => s + c.value, 0);
  const sorted = [...cards].sort((a, b) => a.value - b.value);

  return (
    <div className={`bank-pile bank-pile-${size}`}>
      <div className="bank-pile-head">
        <span className="bank-pile-label">Banque</span>
        <span className="bank-pile-total">{total}M</span>
      </div>
      <div className="bank-pile-cards">
        <AnimatePresence>
          {sorted.map((c, i) => (
            <motion.div
              key={c.id}
              layoutId={c.id}
              className="bank-pile-card"
              style={{ zIndex: i }}
              title={`${displayName(c)} (${c.value}M)`}
              initial={{ scale: 0.4, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.4, opacity: 0, transition: { duration: 0.2 } }}
              transition={{ type: 'spring', stiffness: 500, damping: 28 }}
            >
              <Card card={c} size={size} />
            </motion.div>
          ))}
        </AnimatePresence>
        {cards.length === 0 && <div className={`card-slot card-slot-${size}`}>{emptyLabel}</div>}
      </div>
    </div>
  );
}
