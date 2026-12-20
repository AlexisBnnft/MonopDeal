import { useLayoutEffect, useRef, useState } from 'react';
import { SortableContext, useSortable, type SortingStrategy } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { motion, AnimatePresence } from 'framer-motion';
import type { AnyCard } from '@monopoly-deal/shared';
import { Card } from '../cards/Card.tsx';
import type { HandSort } from '../../store/useStore.ts';

interface HandProps {
  cards: AnyCard[];
  selectedId: string | null;
  /** Cartes supplémentaires surlignées (ex. multi-sélection de défausse). */
  extraSelectedIds?: string[];
  freshIds: string[];
  discardMode: boolean;
  onCardClick: (card: AnyCard) => void;
}

/**
 * No make-room shifting: while reordering, only the held card moves.
 * The default sorting strategy shifts every other card to open a gap, which
 * makes the whole fan react during a drag in a tightly overlapped hand.
 */
const noShiftStrategy: SortingStrategy = () => null;

/**
 * The player's hand. Each card is sortable: dragging it inside the hand reorders it,
 * dragging it onto the table plays it (handled by the parent DndContext).
 * Cards overlap just enough to fit the available width, fanned like a real hand.
 */
export function Hand({ cards, selectedId, extraSelectedIds, freshIds, discardMode, onCardClick }: HandProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [overlap, setOverlap] = useState(-12);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const compute = () => {
      const card = el.querySelector<HTMLElement>('.mcard');
      const n = cards.length;
      if (!card || n < 2) { setOverlap((p) => (p === 0 ? p : 0)); return; }
      const cw = card.offsetWidth;
      const ch = card.offsetHeight;
      const styles = getComputedStyle(el);
      // The outermost cards are rotated by the fan: keep room for their corners.
      const maxFan = ((n - 1) / 2) * fanStep(n) * (Math.PI / 180);
      const spill = Math.sin(maxFan) * ch * 1.1;
      const avail = el.clientWidth - parseFloat(styles.paddingLeft) - parseFloat(styles.paddingRight) - 2 * spill;
      const fit = (avail - n * cw) / (n - 1);
      const next = Math.floor(Math.max(-cw * 0.76, Math.min(-cw * 0.06, fit)));
      setOverlap((p) => (p === next ? p : next));
    };
    compute();
    const ro = new ResizeObserver(compute);
    ro.observe(el);
    return () => ro.disconnect();
  }, [cards.length]);

  const fresh = new Set(freshIds);
  const mid = (cards.length - 1) / 2;
  const step = fanStep(cards.length);

  return (
    <div
      ref={ref}
      className="hand"
      style={{ '--overlap': `${overlap}px`, '--arc-max': `${arcAt(0, mid, step)}px` } as React.CSSProperties}
    >
      <SortableContext items={cards.map(c => c.id)} strategy={noShiftStrategy}>
        <AnimatePresence initial={false}>
          {cards.map((card, i) => (
            <HandCard
              key={card.id}
              card={card}
              selected={card.id === selectedId || (extraSelectedIds?.includes(card.id) ?? false)}
              fresh={fresh.has(card.id)}
              discardMode={discardMode}
              fan={(i - mid) * step}
              arc={arcAt(i, mid, step)}
              onClick={() => onCardClick(card)}
            />
          ))}
        </AnimatePresence>
      </SortableContext>
      {cards.length === 0 && <div className="empty-text">Pas de cartes en main</div>}
    </div>
  );
}

/** Vertical drop of a card along the fan's arc, in px. */
function arcAt(i: number, mid: number, step: number): number {
  return Math.round(Math.abs(i - mid) ** 2 * step * 0.4);
}

/** Rotation between two neighbouring cards, in degrees. */
function fanStep(n: number): number {
  return n > 1 ? Math.min(2.2, 14 / n) : 0;
}

function HandCard({ card, selected, fresh, discardMode, fan, arc, onClick }: {
  card: AnyCard;
  selected: boolean;
  fresh: boolean;
  discardMode: boolean;
  fan: number;
  arc: number;
  onClick: () => void;
}) {
  const { attributes, listeners, setNodeRef, transform, transition, isDragging } = useSortable({
    id: card.id,
    data: { source: 'hand', card },
  });

  const classes = [
    'hand-card',
    selected ? 'selected' : '',
    isDragging ? 'dragging' : '',
    fresh ? 'fresh' : '',
    discardMode ? 'hand-card-discard' : '',
  ].filter(Boolean).join(' ');

  return (
    <div
      ref={setNodeRef}
      className={`hand-slot ${isDragging ? 'hand-slot-dragging' : ''}`}
      style={{
        transform: CSS.Translate.toString(transform),
        transition,
        '--fan': `${fan}deg`,
        '--arc': `${arc}px`,
      } as React.CSSProperties}
      {...attributes}
      {...listeners}
    >
      <motion.div
        initial={{ y: 80, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        exit={{ y: -40, opacity: 0, scale: 0.8, transition: { duration: 0.2 } }}
        transition={{ type: 'spring', stiffness: 380, damping: 30 }}
      >
        <div className={classes} onClick={onClick}>
          <Card card={card} size="md" />
        </div>
      </motion.div>
    </div>
  );
}

export function CardGhost({ card, activeColor }: { card: AnyCard; activeColor?: Parameters<typeof Card>[0]['activeColor'] }) {
  return (
    <div className="card-ghost">
      <Card card={card} size="md" activeColor={activeColor} />
    </div>
  );
}

const SORTS: { id: Exclude<HandSort, 'manual'>; label: string }[] = [
  { id: 'type', label: 'Type' },
  { id: 'color', label: 'Couleur' },
  { id: 'value', label: 'Valeur' },
];

/** Segmented control: the chosen sort stays applied as new cards arrive. */
export function HandSortControl({ value, onChange }: { value: HandSort; onChange: (v: HandSort) => void }) {
  return (
    <div className="hand-sort" role="group" aria-label="Trier la main">
      <span className="hand-sort-label hide-mobile">Trier</span>
      {SORTS.map(s => (
        <button
          key={s.id}
          className={`hand-sort-btn ${value === s.id ? 'active' : ''}`}
          aria-pressed={value === s.id}
          onClick={() => onChange(value === s.id ? 'manual' : s.id)}
          title={value === s.id ? 'Repasser en ordre libre' : `Garder la main triée par ${s.label.toLowerCase()}`}
        >
          {s.label}
        </button>
      ))}
    </div>
  );
}
