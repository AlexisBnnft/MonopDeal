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
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0, transition: { duration: 0.15 } }}
      transition={{ duration: 0.18, ease: 'easeOut' }}
      title={`${COLOR_NAMES[set.color]} — ${propCount}/${needed} — loyer ${currentRent}M`}
    >
      <div className={`pset-cascade pset-cascade-${size}`}>
        <AnimatePresence>
          {properties.map((c) => {
            const isSelectable = selectableCardIds?.has(c.id);
            const isWild = c.type === 'property_wildcard';
            const interactiveWild = isWild && wildcardsInteractive && !isSelectable;
            const handleClick = (e: React.MouseEvent) => {
              if (isSelectable && onClickCard) {
                e.stopPropagation();
                onClickCard(c.id);
              } else if (interactiveWild && onWildcardClick) {
                e.stopPropagation();
                onWildcardClick(c, set.color);
              }
            };
            const className = `pset-card ${isSelectable ? 'pset-card-selectable' : ''} ${interactiveWild ? 'pset-card-wild' : ''}`;
            const content = interactiveWild
              ? <DraggableWildcard card={c} setColor={set.color} size={size} />
              : isWild
                ? (
                  <span className="table-wild">
                    <Card card={c} size={size} activeColor={set.color} />
                    <span
                      className="table-wild-dot"
                      style={{ background: COLOR_HEX[set.color] }}
                      title={`Compte comme : ${COLOR_NAMES[set.color]}`}
                      aria-hidden
                    />
                  </span>
                )
                : <Card card={c} size={size} />;
            if (!isWild) {
              return (
                <motion.div
                  key={c.id}
                  initial={{ y: -8, opacity: 0 }}
                  animate={{ y: 0, opacity: 1 }}
                  exit={{ opacity: 0, transition: { duration: 0.12 } }}
                  transition={{ duration: 0.15, ease: 'easeOut' }}
                  className={className}
                  onClick={handleClick}
                >
                  {content}
                </motion.div>
              );
            }
            // Wildcards: shared-layout flight between sets + animated 180° flip,
            // so rearranging reads like turning a physical card over. Scoped to
            // wildcards only — other cards never fly across the screen.
            const flip = c.colors !== 'all' && set.color === c.colors[1];
            return (
              <motion.div
                key={c.id}
                layoutId={`wc-${c.id}`}
                initial={false}
                exit={{ opacity: 0, transition: { duration: 0.12 } }}
                className={className}
                onClick={handleClick}
              >
                <motion.div
                  initial={{ rotate: 0, opacity: 0 }}
                  animate={{ rotate: flip ? 180 : 0, opacity: 1 }}
                  transition={{ duration: 0.35, ease: 'easeInOut' }}
                >
                  {content}
                </motion.div>
              </motion.div>
            );
          })}
          {buildings.map(c => (
            <motion.div
              key={c.id}
              initial={{ y: -8, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ opacity: 0, transition: { duration: 0.12 } }}
              transition={{ duration: 0.15, ease: 'easeOut' }}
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
            transition={{ duration: 0.2, ease: 'easeOut' }}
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
      title={isDuo
        ? `Joker comptant comme ${COLOR_NAMES[setColor]} — clique pour le retourner, ou glisse-le vers un autre set`
        : `Joker multicolore comptant comme ${COLOR_NAMES[setColor]} — clique ou glisse pour changer sa couleur`}
      {...attributes}
      {...listeners}
    >
      <Card card={card} size={size} activeColor={setColor} title="" />
      <span
        className="table-wild-dot"
        style={{ background: COLOR_HEX[setColor] }}
        title={`Compte comme : ${COLOR_NAMES[setColor]}`}
        aria-hidden
      />
      <span className="table-wild-badge" aria-hidden>{isDuo ? '\u21BB' : '\u21C4'}</span>
    </div>
  );
}
