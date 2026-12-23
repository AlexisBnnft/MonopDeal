import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { EMOTES, type Emote } from '@monopoly-deal/shared';
import { socket } from '../../socket/index.ts';
import { useStore } from '../../store/useStore.ts';

const FACES = EMOTES.filter(e => !e.text);
const PHRASES = EMOTES.filter(e => e.text);

/** Emote menu, opened from the toolbar. Sending an emote closes it. */
export function EmotePicker({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const send = (emote: Emote) => {
    socket.emit('chat:emote', { emoteId: emote.id });
    onClose();
  };

  return (
    <div className="emote-picker" role="group" aria-label="Emotes">
      <div className="emote-faces">
        {FACES.map(e => <button key={e.id} onClick={() => send(e)}>{e.emoji}</button>)}
      </div>
      <div className="emote-phrases">
        {PHRASES.map(e => (
          <button key={e.id} onClick={() => send(e)}><span>{e.emoji}</span>{e.text}</button>
        ))}
      </div>
    </div>
  );
}

/** Speech bubbles coming out of each player's seat. Drawn in a fixed layer so
 *  the scrolling, clipped board never cuts them off. */
export function EmoteLayer({ myId }: { myId: string | undefined }) {
  const emotes = useStore(s => s.emotes);
  return (
    <div className="emote-layer" aria-live="polite">
      <AnimatePresence>
        {emotes.map((e) => {
          const emote = EMOTES.find(x => x.id === e.emoteId);
          if (!emote) return null;
          const mine = e.playerId === myId;
          return <EmoteBubble key={e.key} emote={emote} name={mine ? 'Toi' : e.playerName} seatId={mine ? null : e.playerId} />;
        })}
      </AnimatePresence>
    </div>
  );
}

const MARGIN = 8;

function EmoteBubble({ emote, name, seatId }: { emote: Emote; name: string; seatId: string | null }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: 0, top: 0 });

  // Opponents: over the seat. Me: just above my hand. Always kept on screen,
  // e.g. when the seat is scrolled out of view on mobile.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const seat = seatId ? document.querySelector(`[data-seat="${CSS.escape(seatId)}"]`) : null;
    const anchor = (seat ?? document.querySelector('.player-hand-area'))?.getBoundingClientRect();
    if (!anchor) return;
    const { offsetWidth: w, offsetHeight: h } = el;
    const left = anchor.left + anchor.width / 2 - w / 2;
    const top = seat ? anchor.top + 44 : anchor.top - h - 12;
    setPos({
      left: Math.max(MARGIN, Math.min(window.innerWidth - w - MARGIN, left)),
      top: Math.max(MARGIN, Math.min(window.innerHeight - h - MARGIN, top)),
    });
  }, [seatId]);

  return (
    <motion.div
      ref={ref}
      className={`emote-bubble ${seatId ? '' : 'emote-bubble-mine'}`}
      style={pos}
      initial={{ opacity: 0, scale: 0.3, y: 20 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.8, y: -16, transition: { duration: 0.2 } }}
      transition={{ type: 'spring', stiffness: 420, damping: 18 }}
    >
      <span className="emote-bubble-emoji">{emote.emoji}</span>
      <span className="emote-bubble-body">
        <span className="emote-bubble-name">{name}</span>
        {emote.text && <strong>{emote.text}</strong>}
      </span>
    </motion.div>
  );
}
