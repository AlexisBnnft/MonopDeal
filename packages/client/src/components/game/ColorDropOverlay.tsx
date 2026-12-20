import { useDroppable } from '@dnd-kit/core';
import { motion } from 'framer-motion';
import { COLOR_HEX } from '@monopoly-deal/shared';
import { inkOn } from '../cards/Card.tsx';
import type { ColorOption } from './playOptions.ts';

/** Drop targets shown over my properties while dragging a card that needs a color. */
export function ColorDropOverlay({ title, options, empty }: { title: string; options: ColorOption[]; empty?: string }) {
  return (
    <motion.div
      className="color-drop-overlay"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.15 }}
    >
      <div className="color-drop-title">{title}</div>
      {options.length === 0 ? (
        <div className="color-drop-empty">{empty ?? 'Aucune couleur possible'}</div>
      ) : (
        <div className={`color-drop-panels ${options.length <= 2 ? 'color-drop-panels-duo' : ''}`}>
          {options.map(o => <ColorDropPanel key={o.color} option={o} />)}
        </div>
      )}
    </motion.div>
  );
}

function ColorDropPanel({ option }: { option: ColorOption }) {
  const { setNodeRef, isOver } = useDroppable({
    id: `color-${option.color}`,
    data: { color: option.color },
    disabled: option.disabled,
  });

  return (
    <div
      ref={setNodeRef}
      className={`color-drop-panel ${option.disabled ? 'disabled' : ''} ${isOver ? 'over' : ''}`}
      style={{ '--c': COLOR_HEX[option.color], '--ink': inkOn(option.color) } as React.CSSProperties}
    >
      <span className="color-drop-label">{option.label}</span>
      <span className="color-drop-detail">{option.detail}</span>
    </div>
  );
}
