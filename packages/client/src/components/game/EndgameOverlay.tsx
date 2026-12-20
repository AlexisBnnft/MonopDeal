import { useMemo } from 'react';
import { motion } from 'framer-motion';
import { socket } from '../../socket/index.ts';
import { useStore } from '../../store/useStore.ts';
import { Logo } from '../Logo.tsx';

const CONFETTI_COLORS = ['#e0242b', '#fde23b', '#1e9b52', '#1f4fa3', '#d6398f', '#f58a1f', '#ffffff'];

interface Props {
  iWon: boolean;
  winnerName?: string;
}

export function EndgameOverlay({ iWon, winnerName }: Props) {
  const gameState = useStore(s => s.gameState);
  const myId = socket.id;
  const me = gameState?.players.find(p => p.id === myId);

  const confetti = useMemo(() => Array.from({ length: 60 }, (_, i) => ({
    '--x': `${Math.random() * 100}vw`,
    '--delay': `${Math.random() * 2.5}s`,
    '--drift': `${(Math.random() - 0.5) * 240}px`,
    '--size': `${6 + Math.random() * 10}px`,
    '--color': CONFETTI_COLORS[i % CONFETTI_COLORS.length],
  }) as React.CSSProperties), []);

  // Game stats for the summary.
  const stats = useMemo(() => {
    if (!gameState || !me) return null;
    const completeSets = me.propertySets.filter(s => s.isComplete).length;
    const totalSets = me.propertySets.length;
    const bankTotal = me.bankTotal ?? me.bank.reduce((s, c) => s + c.value, 0);
    const totalCards = me.bankCount ?? me.bank.length;
    return { completeSets, totalSets, bankTotal, totalCards, turns: gameState.turnNumber };
  }, [gameState, me]);

  return (
    <motion.div
      className={`overlay endgame-overlay ${iWon ? 'endgame-win' : 'endgame-lose'}`}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.5 }}
    >
      {/* Confetti only on victory. */}
      {iWon && (
        <div className="confetti-container" aria-hidden>
          {confetti.map((style, i) => <div key={i} className="confetti-piece" style={style} />)}
        </div>
      )}

      <motion.div
        className="winner-box"
        initial={{ scale: 0.3, opacity: 0, y: 40, rotate: -6 }}
        animate={{ scale: 1, opacity: 1, y: 0, rotate: 0 }}
        transition={{ type: 'spring', stiffness: 200, damping: 18, delay: 0.2 }}
      >
        {/* Monopoly-style banner */}
        <div className="winner-banner">
          <Logo size="sm" />
        </div>

        <motion.div
          className="winner-trophy"
          initial={{ scale: 0, rotate: -30 }}
          animate={{ scale: 1, rotate: 0 }}
          transition={{ type: 'spring', stiffness: 300, damping: 15, delay: 0.5 }}
        >
          {iWon ? '🏆' : '💸'}
        </motion.div>

        <motion.h1
          className={iWon ? 'winner-title-win' : 'winner-title-lose'}
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 0.7, duration: 0.4 }}
        >
          {iWon ? 'VICTOIRE !' : 'DÉFAITE'}
        </motion.h1>

        <motion.p
          className="winner-sub"
          initial={{ y: 15, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 0.9, duration: 0.4 }}
        >
          {iWon
            ? 'Tu as complété 3 sets de propriétés !'
            : `${winnerName ?? 'Un adversaire'} a complété ses 3 sets avant toi.`}
        </motion.p>

        {/* Game stats */}
        {stats && (
          <motion.div
            className="winner-stats"
            initial={{ y: 15, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ delay: 1.0, duration: 0.4 }}
          >
            <div className="winner-stat">
              <span className="winner-stat-value">{stats.turns}</span>
              <span className="winner-stat-label">tours</span>
            </div>
            <div className="winner-stat-divider" />
            <div className="winner-stat">
              <span className="winner-stat-value">{stats.completeSets}/3</span>
              <span className="winner-stat-label">sets complets</span>
            </div>
            <div className="winner-stat-divider" />
            <div className="winner-stat">
              <span className="winner-stat-value">{stats.bankTotal}M</span>
              <span className="winner-stat-label">en banque</span>
            </div>
          </motion.div>
        )}

        <motion.div
          className="winner-actions"
          initial={{ y: 15, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 1.2, duration: 0.4 }}
        >
          <button
            className="btn btn-primary"
            onClick={() => socket.emit('room:leave')}
          >
            Retour au lobby
          </button>
        </motion.div>
      </motion.div>
    </motion.div>
  );
}
