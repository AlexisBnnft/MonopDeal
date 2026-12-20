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
  // offsetWidth/getComputedStyle force a layout: cache the metrics and only
  // re-read them when the hand's width changes (card size is viewport-responsive).
  const metricsRef = useRef<{ width: number; cardW: number; cardH: number; padX: number } | null>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const compute = () => {
      const n = cards.length;
      if (n < 2) { setOverlap((p) => (p === 0 ? p : 0)); return; }
      const width = el.clientWidth;
      let m = metricsRef.current;
      if (!m || m.width !== width) {
        const card = el.querySelector<HTMLElement>('.mcard');
        if (!card) { setOverlap((p) => (p === 0 ? p : 0)); return; }
        const styles = getComputedStyle(el);
        m = {
          width,
          cardW: card.offsetWidth,
          cardH: card.offsetHeight,
          padX: parseFloat(styles.paddingLeft) + parseFloat(styles.paddingRight),
        };
        metricsRef.current = m;
      }
      const { cardW: cw, cardH: ch, padX } = m;
      // The outermost cards are rotated by the fan: keep room for their corners.
      const maxFan = ((n - 1) / 2) * fanStep(n) * (Math.PI / 180);
      const spill = Math.sin(maxFan) * ch * 1.1;
      const avail = width - padX - 2 * spill;
      const fit = (avail - n * cw) / (n - 1);
      // Cap overlap so the left corner (color spine + value badge) stays visible.
      // On narrow screens, cap harder: at least ~32% of each card must show.
      const isNarrow = width < 760;
      const maxOverlap = isNarrow ? -cw * 0.68 : -cw * 0.76;
      const next = Math.floor(Math.max(maxOverlap, Math.min(-cw * 0.06, fit)));
      setOverlap((p) => (p === next ? p : next));
    };
    // Coalesce ResizeObserver bursts into a single computation per frame.
    const schedule = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        compute();
      });
    };
    compute();
    const ro = new ResizeObserver(schedule);
    ro.observe(el);
    return () => {
      ro.disconnect();
      if (raf) cancelAnimationFrame(raf);
    };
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

/** Sort control: segmented on desktop, single compact cycling icon on mobile.
 *  The chosen sort stays applied as new cards arrive. */
export function HandSortControl({ value, onChange }: { value: HandSort; onChange: (v: HandSort) => void }) {
  const cycleOrder: HandSort[] = ['manual', 'type', 'color', 'value'];
  const currentIdx = cycleOrder.indexOf(value);
  const nextSort = cycleOrder[(currentIdx + 1) % cycleOrder.length];
  const currentLabel = value === 'manual' ? 'Libre'
    : SORTS.find(s => s.id === value)?.label ?? 'Libre';

  return (
    <div className="hand-sort" role="group" aria-label="Trier la main">
      {/* Desktop: segmented control with all options visible. */}
      <div className="hand-sort-desktop">
        <span className="hand-sort-label">Trier</span>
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
      {/* Mobile: single compact cycling icon button. */}
      <button
        className={`hand-sort-cycle ${value !== 'manual' ? 'active' : ''}`}
        onClick={() => onChange(nextSort)}
        title={`Tri : ${currentLabel} — appuyer pour changer`}
        aria-label={`Trier la main, mode actuel : ${currentLabel}`}
      >
        &#8645;
      </button>
    </div>
  );
}
