import { useDraggable } from '@dnd-kit/core';
import { useSortable } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { motion } from 'framer-motion';
import type { AnyCard } from '@monopoly-deal/shared';
import { Card } from './cards/Card.tsx';

interface Props {
  card: AnyCard;
  selected: boolean;
  onClick: () => void;
  isDragDisabled?: boolean;
  index?: number;
  discardMode?: boolean;
}

export function CardInHand({ card, selected, onClick, isDragDisabled, index = 0, discardMode }: Props) {
  const { attributes, listeners, setNodeRef, transform, isDragging } = useDraggable({
    id: `hand-${card.id}`,
    data: { card },
    disabled: isDragDisabled,
  });

  const style: React.CSSProperties = {
    transform: CSS.Translate.toString(transform),
    opacity: isDragging ? 0.3 : 1,
  };

  return (
    <motion.div
      ref={setNodeRef}
      style={style}
      className="hand-slot"
      layoutId={card.id}
      initial={{ y: 60, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      exit={{ scale: 0.7, opacity: 0, transition: { duration: 0.25 } }}
      transition={{ type: 'spring', stiffness: 400, damping: 30, delay: index * 0.04 }}
      {...attributes}
      {...listeners}
    >
      <HandCard card={card} selected={selected} onClick={onClick} isDragging={isDragging} discardMode={discardMode} />
    </motion.div>
  );
}

export function SortableCardInHand({ card, onClick, index = 0 }: {
  card: AnyCard; onClick: () => void; index?: number;
}) {
  const {
    attributes, listeners, setNodeRef,
    transform, transition, isDragging,
  } = useSortable({ id: card.id });

  const style: React.CSSProperties = {
    transform: CSS.Transform.toString(transform),
    transition,
    opacity: isDragging ? 0.35 : 1,
    cursor: isDragging ? 'grabbing' : 'grab',
  };

  return (
    <motion.div
      ref={setNodeRef}
      style={style}
      className="hand-slot"
      layoutId={card.id}
      initial={{ y: 60, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      exit={{ scale: 0.7, opacity: 0, transition: { duration: 0.25 } }}
      transition={{ type: 'spring', stiffness: 400, damping: 30, delay: index * 0.04 }}
      {...attributes}
      {...listeners}
    >
      <HandCard card={card} selected={false} onClick={onClick} isDragging={isDragging} />
    </motion.div>
  );
}

export function CardGhost({ card }: { card: AnyCard }) {
  return (
    <div className="card-ghost">
      <Card card={card} size="md" />
    </div>
  );
}

function HandCard({ card, selected, onClick, isDragging, discardMode }: {
  card: AnyCard; selected: boolean; onClick: () => void; isDragging?: boolean; discardMode?: boolean;
}) {
  const classes = [
    'hand-card',
    selected ? 'selected' : '',
    isDragging ? 'dragging' : '',
    discardMode ? 'hand-card-discard' : '',
  ].filter(Boolean).join(' ');

  return (
    <div className={classes} onClick={onClick}>
      <Card card={card} size="md" />
    </div>
  );
}
