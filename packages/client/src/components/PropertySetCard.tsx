import { motion, AnimatePresence } from 'framer-motion';
import { useDraggable } from '@dnd-kit/core';
import {
  COLOR_HEX, COLOR_NAMES, SET_SIZE, RENT_VALUES,
  type AnyCard, type PropertySet, type PropertyColor,
} from '@monopoly-deal/shared';
import { Card } from './cards/Card.tsx';

interface Props {
  set: PropertySet;
  compact?: boolean;
  targetable?: boolean;
  highlighted?: boolean;
  dimmed?: boolean;
  onClickCard?: (cardId: string) => void;
  onClickSet?: (color: PropertyColor) => void;
  selectableCardIds?: Set<string>;
  /** My own wildcards: click to flip / pick a color, drag to another set. */
  wildcardsInteractive?: boolean;
  onWildcardClick?: (card: AnyCard, setColor: PropertyColor) => void;
}

export function PropertySetCard({
  set, compact, targetable, highlighted, dimmed,
  onClickCard, onClickSet, selectableCardIds, wildcardsInteractive, onWildcardClick,
}: Props) {
  const needed = SET_SIZE[set.color];
  const properties = set.cards.filter(c => c.type === 'property' || c.type === 'property_wildcard');
  const buildings = set.cards.filter(c => c.type === 'action' && (c.actionType === 'house' || c.actionType === 'hotel'));
  const propCount = properties.length;

  const rentIdx = Math.min(propCount, RENT_VALUES[set.color].length) - 1;
  let currentRent = rentIdx >= 0 ? RENT_VALUES[set.color][rentIdx] : 0;
  if (set.hasHouse) currentRent += 3;
  if (set.hasHotel) currentRent += 4;

  const isOrphan = (actionType: string) =>
    (actionType === 'house' && !set.hasHouse) || (actionType === 'hotel' && !set.hasHotel);

  const classes = [
    'pset',
    set.isComplete ? 'pset-complete' : '',
    compact ? 'pset-compact' : '',
    targetable ? 'pset-targetable' : '',
    highlighted ? 'pset-highlighted' : '',
    dimmed ? 'pset-dimmed' : '',
  ].filter(Boolean).join(' ');

  const size = compact ? 'xs' : 'sm';

  return (
    <motion.div
      className={classes}
      style={{ '--set-color': COLOR_HEX[set.color] } as React.CSSProperties}
      onClick={() => onClickSet?.(set.color)}
      layout
      initial={{ scale: 0.9, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      transition={{ type: 'spring', stiffness: 500, damping: 30 }}
      title={`${COLOR_NAMES[set.color]} — ${propCount}/${needed} — loyer ${currentRent}M`}
    >
      <div className={`pset-cascade pset-cascade-${size}`}>
        <AnimatePresence>
          {properties.map((c, i) => {
            const isSelectable = selectableCardIds?.has(c.id);
            const isWild = c.type === 'property_wildcard';
            const interactiveWild = isWild && wildcardsInteractive && !isSelectable;
            return (
              <motion.div
                key={c.id}
                layoutId={c.id}
                initial={isWild ? { y: -10, opacity: 0, rotate: -180 } : { y: -20, opacity: 0 }}
                animate={{ y: 0, opacity: 1, rotate: 0 }}
                exit={{ y: 20, opacity: 0, transition: { duration: 0.2 } }}
                transition={{ type: 'spring', stiffness: 500, damping: 30, delay: i * 0.03 }}
                className={`pset-card ${isSelectable ? 'pset-card-selectable' : ''} ${interactiveWild ? 'pset-card-wild' : ''}`}
                onClick={(e) => {
                  if (isSelectable && onClickCard) {
                    e.stopPropagation();
                    onClickCard(c.id);
                  } else if (interactiveWild && onWildcardClick) {
                    e.stopPropagation();
                    onWildcardClick(c, set.color);
                  }
                }}
              >
                {interactiveWild
                  ? <DraggableWildcard card={c} setColor={set.color} size={size} />
                  : <Card card={c} size={size} activeColor={set.color} />}
              </motion.div>
            );
          })}
          {buildings.map(c => (
            <motion.div
              key={c.id}
              layoutId={c.id}
              initial={{ y: -20, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ opacity: 0 }}
              className={`pset-card pset-building ${c.type === 'action' && isOrphan(c.actionType) ? 'pset-orphan' : ''}`}
            >
              <Card card={c} size={size} />
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
      <div className="pset-meta">
        <span className="pset-count">{propCount}/{needed}</span>
        <span className="pset-rent">{currentRent}M</span>
      </div>
      <AnimatePresence>
        {set.isComplete && (
          <motion.div
            className="pset-complete-tag"
            initial={{ opacity: 0, scale: 0.5 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0 }}
            transition={{ type: 'spring', stiffness: 400, damping: 20 }}
          >
            COMPLET
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}

function DraggableWildcard({ card, setColor, size }: { card: AnyCard; setColor: PropertyColor; size: 'xs' | 'sm' }) {
  const { attributes, listeners, setNodeRef, isDragging } = useDraggable({
    id: `table-${card.id}`,
    data: { source: 'table', card, fromColor: setColor },
  });
  const isDuo = card.type === 'property_wildcard' && card.colors !== 'all';
  return (
    <div
      ref={setNodeRef}
      className={`table-wild ${isDragging ? 'dragging' : ''}`}
      title={isDuo ? 'Clique pour retourner le joker, ou glisse-le vers un autre set' : 'Clique ou glisse pour changer la couleur du joker'}
      {...attributes}
      {...listeners}
    >
      <Card card={card} size={size} activeColor={setColor} title="" />
      <span className="table-wild-badge" aria-hidden>{isDuo ? '\u21BB' : '\u21C4'}</span>
    </div>
  );
}
