import { useLayoutEffect, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { displayName, type AnyCard } from '@monopoly-deal/shared';
import { Card, type CardSize } from './cards/Card.tsx';

interface Props {
  cards: AnyCard[];
  size: CardSize;
  emptyLabel: string;
}

/**
 * A player's bank, shown as a fanned pile of cards with its total.
 * The fan overlap is computed from the available width (same technique as
 * the hand): single row, never wraps, and a "+N" chip when cards overflow.
 * Animations are local enter/exit only — no shared-layout transitions,
 * so websocket state updates never make rectangles fly across the screen.
 */
export function BankPile({ cards, size, emptyLabel }: Props) {
  const total = cards.reduce((s, c) => s + c.value, 0);
  const sorted = [...cards].sort((a, b) => a.value - b.value);

  const ref = useRef<HTMLDivElement>(null);
  const [overlap, setOverlap] = useState(0);
  const [visible, setVisible] = useState(sorted.length);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const compute = () => {
      const n = sorted.length;
      const cardEl = el.querySelector<HTMLElement>('.mcard');
      if (!cardEl || n < 2) {
        setOverlap((p) => (p === 0 ? p : 0));
        setVisible((p) => (p === n ? p : n));
        return;
      }
      const cw = cardEl.offsetWidth;
      const avail = el.clientWidth;
      if (cw === 0 || avail === 0) return;
      const minOverlap = -cw * 0.8; // keep at least 20% of each card visible
      const maxOverlap = -cw * 0.04;
      const fit = (avail - n * cw) / (n - 1);
      const o = Math.max(minOverlap, Math.min(maxOverlap, fit));
      // How many cards fit on one row at min overlap, "+N" chip included.
      const chipW = cw * 0.55;
      const maxCards = Math.max(1, Math.floor((avail - chipW - cw) / (cw + minOverlap)) + 1);
      const nextOverlap = Math.floor(n > maxCards ? minOverlap : o);
      const nextVisible = n > maxCards ? maxCards : n;
      // Only update state on actual change: the ResizeObserver can fire on
      // every board reflow, and redundant updates would re-render the fan.
      setOverlap((p) => (p === nextOverlap ? p : nextOverlap));
      setVisible((p) => (p === nextVisible ? p : nextVisible));
    };
    compute();
    const ro = new ResizeObserver(compute);
    ro.observe(el);
    return () => ro.disconnect();
  }, [sorted.length, size]);

  const shown = sorted.slice(0, visible);
  const hidden = sorted.length - shown.length;

  return (
    <div className={`bank-pile bank-pile-${size}`}>
      <div className="bank-pile-head">
        <span className="bank-pile-label">Banque</span>
        <span className="bank-pile-total">{total}M</span>
      </div>
      <div className="bank-pile-cards" ref={ref}>
        <AnimatePresence initial={false}>
          {shown.map((c, i) => (
            <motion.div
              key={c.id}
              className="bank-pile-card"
              style={{ marginLeft: i === 0 ? 0 : overlap, zIndex: i }}
              title={`${displayName(c)} (${c.value}M)`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, transition: { duration: 0.12 } }}
              transition={{ duration: 0.15, ease: 'easeOut' }}
            >
              <Card card={c} size={size} />
            </motion.div>
          ))}
        </AnimatePresence>
        {hidden > 0 && (
          <div
            className="bank-pile-more"
            style={{ marginLeft: shown.length === 0 ? 0 : overlap, zIndex: shown.length }}
            title={`${hidden} carte${hidden > 1 ? 's' : ''} de plus dans la banque`}
          >
            +{hidden}
          </div>
        )}
        {cards.length === 0 && <div className={`card-slot card-slot-${size}`}>{emptyLabel}</div>}
      </div>
    </div>
  );
}
