import { useMemo } from 'react';
import { motion } from 'framer-motion';
import { socket } from '../../socket/index.ts';
import { Logo } from '../Logo.tsx';

const CONFETTI_COLORS = ['#e0242b', '#fde23b', '#1e9b52', '#1f4fa3', '#d6398f', '#f58a1f', '#ffffff'];

export function EndgameOverlay({ iWon, winnerName }: { iWon: boolean; winnerName?: string }) {
  const confetti = useMemo(() => Array.from({ length: 50 }, (_, i) => ({
    '--x': `${Math.random() * 100}vw`,
    '--delay': `${Math.random() * 2}s`,
    '--drift': `${(Math.random() - 0.5) * 200}px`,
    '--size': `${6 + Math.random() * 8}px`,
    '--color': CONFETTI_COLORS[i % CONFETTI_COLORS.length],
  }) as React.CSSProperties), []);

  return (
    <motion.div
      className="overlay endgame-overlay"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.5 }}
    >
      <div className="confetti-container" aria-hidden>
        {confetti.map((style, i) => <div key={i} className="confetti-piece" style={style} />)}
      </div>
      <motion.div
        className="winner-box"
        initial={{ scale: 0.3, opacity: 0, y: 40, rotate: -6 }}
        animate={{ scale: 1, opacity: 1, y: 0, rotate: 0 }}
        transition={{ type: 'spring', stiffness: 200, damping: 18, delay: 0.2 }}
      >
        <Logo size="sm" />
        <motion.div
          className="winner-trophy"
          initial={{ scale: 0, rotate: -30 }}
          animate={{ scale: 1, rotate: 0 }}
          transition={{ type: 'spring', stiffness: 300, damping: 15, delay: 0.5 }}
        >
          {iWon ? '🏆' : '🎩'}
        </motion.div>
        <motion.h1
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 0.7, duration: 0.4 }}
        >
          {iWon ? 'VICTOIRE !' : `${winnerName ?? '?'} a gagné !`}
        </motion.h1>
        <motion.p
          className="winner-sub"
          initial={{ y: 15, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 0.9, duration: 0.4 }}
        >
          {iWon ? 'Tu as complété 3 sets de propriétés !' : 'Partie terminée — bien joué !'}
        </motion.p>
        <motion.button
          className="btn btn-primary"
          initial={{ y: 15, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 1.1, duration: 0.4 }}
          onClick={() => socket.emit('room:leave')}
        >
          Retour au lobby
        </motion.button>
      </motion.div>
    </motion.div>
  );
}
