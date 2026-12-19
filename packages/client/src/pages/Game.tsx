import { useState, useEffect, useRef, useCallback } from 'react';
import {
  DndContext, DragOverlay,
  type DragStartEvent, type DragEndEvent,
  PointerSensor, TouchSensor, useSensor, useSensors,
} from '@dnd-kit/core';
import {
  SortableContext, horizontalListSortingStrategy,
} from '@dnd-kit/sortable';
import { motion, AnimatePresence, LayoutGroup } from 'framer-motion';
import { socket } from '../socket/index.ts';
import { useStore } from '../store/useStore.ts';
import {
  displayName, REACTION_EMOJIS,
  type AnyCard, type PropertyColor, type PendingAction,
} from '@monopoly-deal/shared';
import { CardInHand, SortableCardInHand, CardGhost } from '../components/CardInHand.tsx';
import { PlayerArea, SetPips } from '../components/PlayerArea.tsx';
import { DropZone } from '../components/DropZone.tsx';
import { TargetingOverlay, ColorPicker } from '../components/TargetingOverlay.tsx';
import { Card, CardBack } from '../components/cards/Card.tsx';
import { BankPile } from '../components/BankPile.tsx';
import { Logo } from '../components/Logo.tsx';
import { MyPropertySet } from '../components/game/MyPropertySet.tsx';
import { QuickActions, wildcardColors } from '../components/game/QuickActions.tsx';
import { PendingActionBar, JsnChainBar } from '../components/game/ResponseBars.tsx';
import { ChatPanel } from '../components/game/ChatPanel.tsx';
import { EndgameOverlay } from '../components/game/EndgameOverlay.tsx';
import type { TargetingState, TargetingStep } from '../components/types.ts';

const FLASH_LABELS: Record<PendingAction['type'], string> = {
  rent: 'Loyer !',
  its_my_birthday: 'Anniversaire !',
  debt_collector: 'Dette !',
  deal_breaker: 'Rupture de transaction !',
  sly_deal: 'Vol de propriété !',
  forced_deal: 'Marché forcé !',
};

export function Game() {
  const {
    gameState, hand, handOrder, notifications, currentRoom,
    floatingReactions, removeFloatingReaction, reorderHand, sortHand,
  } = useStore();
  const [selectedCardId, setSelectedCardId] = useState<string | null>(null);
  const [targeting, setTargeting] = useState<TargetingState | null>(null);
  const [draggedCard, setDraggedCard] = useState<AnyCard | null>(null);
  const [colorPicker, setColorPicker] = useState<{
    colors: PropertyColor[];
    label: string;
    resolve: (color: PropertyColor) => void;
  } | null>(null);
  const [showDiscardConfirm, setShowDiscardConfirm] = useState(false);
  const [discardSelection, setDiscardSelection] = useState<string[]>([]);
  const [confirmDebtCollector, setConfirmDebtCollector] = useState<{
    card: AnyCard;
    targetPlayerId: string;
    targetName: string;
  } | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [handVisible, setHandVisible] = useState(true);
  const [chatOpen, setChatOpen] = useState(false);
  const [reactionBarOpen, setReactionBarOpen] = useState(false);
  const [swapMode, setSwapMode] = useState<number | null>(null);
  const [reorderMode, setReorderMode] = useState(false);
  const [actionFlash, setActionFlash] = useState<string | null>(null);
  const prevPendingRef = useRef<PendingAction | null>(null);

  // Auto-remove floating reactions after 3s
  useEffect(() => {
    if (floatingReactions.length === 0) return;
    const latest = floatingReactions[floatingReactions.length - 1];
    const timer = setTimeout(() => removeFloatingReaction(latest.id), 3000);
    return () => clearTimeout(timer);
  }, [floatingReactions]);

  // Auto-disable reorder mode when entering discard phase
  useEffect(() => {
    if (gameState?.turnPhase === 'discard') setReorderMode(false);
  }, [gameState?.turnPhase]);

  // Clear the discard multi-selection when leaving the discard phase
  useEffect(() => {
    if (gameState?.turnPhase !== 'discard') setDiscardSelection([]);
  }, [gameState?.turnPhase]);

  // Prune the discard selection when cards leave the hand
  useEffect(() => {
    setDiscardSelection(prev => prev.filter(id => hand.some(c => c.id === id)));
  }, [hand]);

  // Turn timer countdown, refreshed every second while a deadline exists
  const turnEndsAt = gameState?.turnEndsAt ?? null;
  useEffect(() => {
    if (turnEndsAt == null) return;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [turnEndsAt]);

  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 8 } }),
    useSensor(TouchSensor, { activationConstraint: { delay: 200, tolerance: 5 } }),
  );

  const pendingAction = gameState?.pendingAction ?? null;
  useEffect(() => {
    if (pendingAction && pendingAction !== prevPendingRef.current) {
      setActionFlash(FLASH_LABELS[pendingAction.type] ?? 'Action !');
      const t = setTimeout(() => setActionFlash(null), 1800);
      prevPendingRef.current = pendingAction;
      return () => clearTimeout(t);
    }
    if (!pendingAction && prevPendingRef.current) {
      setActionFlash(null);
    }
    prevPendingRef.current = pendingAction;
  }, [pendingAction]);

  const toggleReorderMode = useCallback(() => {
    setReorderMode(prev => {
      if (!prev) {
        // Turning ON: force hand visible, cancel targeting, clear selection
        setHandVisible(true);
        setTargeting(null);
        setSelectedCardId(null);
      }
      return !prev;
    });
  }, []);

  if (!gameState) return null;

  const myId = socket.id;
  const currentPlayer = gameState.players[gameState.currentPlayerIndex];
  const isMyTurn = currentPlayer?.id === myId;
  const me = gameState.players.find(p => p.id === myId);
  const opponents = gameState.players.filter(p => p.id !== myId);
  const selectedCard = hand.find(c => c.id === selectedCardId);
  const turnPhase = gameState.turnPhase;
  const isDiscardPhase = isMyTurn && turnPhase === 'discard';

  const pendingForMe = gameState.pendingAction &&
    gameState.pendingAction.targetPlayerIds.includes(myId!) &&
    !gameState.pendingAction.respondedPlayerIds.includes(myId!);

  const jsnChainForMe = gameState.pendingAction?.jsnChain?.awaitingCounterFrom === myId;

  const handMap = new Map(hand.map(c => [c.id, c]));
  const sortedHand = handOrder.map(id => handMap.get(id)).filter(Boolean) as AnyCard[];
  const topDiscard = gameState.discardPile[gameState.discardPile.length - 1];
  const remainingMs = turnEndsAt != null ? Math.max(0, turnEndsAt - now) : null;

  // ─── Targeting logic ───────────────────────────────────────────────

  function startTargeting(card: AnyCard, dtrCardIds?: string[]) {
    if (card.type !== 'action' && card.type !== 'rent') return null;

    let steps: TargetingStep[] = [];

    if (card.type === 'action') {
      switch (card.actionType) {
        case 'debt_collector':
          steps = [{ type: 'select_player', label: 'Choisis un joueur à qui réclamer 5M' }];
          break;
        case 'deal_breaker':
          steps = [
            { type: 'select_player', label: 'Choisis un joueur à qui voler un set' },
            { type: 'select_complete_set', label: 'Choisis le set à voler' },
          ];
          break;
        case 'sly_deal':
          steps = [
            { type: 'select_player', label: 'Choisis un joueur à qui voler une propriété' },
            { type: 'select_incomplete_card', label: 'Choisis la propriété à voler' },
          ];
          break;
        case 'forced_deal':
          steps = [
            { type: 'select_player', label: 'Choisis un joueur pour l\'échange' },
            { type: 'select_incomplete_card', label: 'Choisis sa propriété' },
            { type: 'select_my_card', label: 'Choisis ta propriété à échanger' },
          ];
          break;
        case 'house':
          steps = [{ type: 'select_rent_color', label: 'Choisis le set pour la maison' }];
          break;
        case 'hotel':
          steps = [{ type: 'select_rent_color', label: 'Choisis le set pour l\'hôtel' }];
          break;
        default:
          return null;
      }
    } else if (card.type === 'rent') {
      if (card.colors === 'all') {
        steps = [
          { type: 'select_rent_color', label: 'Choisis la couleur du loyer' },
          { type: 'select_player', label: 'Choisis le joueur (loyer universel = 1 joueur)' },
        ];
      } else {
        steps = [{ type: 'select_rent_color', label: 'Choisis la couleur du loyer' }];
      }
    }

    if (steps.length === 0) return null;

    const state: TargetingState = {
      cardId: card.id,
      actionType: card.type === 'action' ? card.actionType : 'rent',
      steps,
      currentStep: 0,
      dtrCardIds,
    };
    setTargeting(state);
    return state;
  }

  function advanceTargeting(update: Partial<TargetingState>) {
    setTargeting(prev => {
      if (!prev) return null;
      return { ...prev, ...update, currentStep: prev.currentStep + 1 };
    });
  }

  function handleTargetPlayer(playerId: string) {
    if (!targeting) return;
    const step = targeting.steps[targeting.currentStep];
    if (step?.type !== 'select_player') return;
    advanceTargeting({ selectedPlayerId: playerId });
  }

  function handleTargetSet(color: PropertyColor) {
    if (!targeting) return;
    const step = targeting.steps[targeting.currentStep];
    if (step?.type === 'select_complete_set' || step?.type === 'select_rent_color') {
      advanceTargeting({ selectedColor: color });
    }
  }

  function handleTargetCard(cardId: string) {
    if (!targeting) return;
    const step = targeting.steps[targeting.currentStep];
    if (step?.type === 'select_incomplete_card') {
      advanceTargeting({ selectedCardId: cardId });
    } else if (step?.type === 'select_my_card') {
      advanceTargeting({ selectedMyCardId: cardId });
    }
  }

  function confirmTargeting() {
    if (!targeting) return;
    const opts: Record<string, any> = {};

    switch (targeting.actionType) {
      case 'debt_collector':
        opts.targetPlayerId = targeting.selectedPlayerId;
        break;
      case 'deal_breaker':
        opts.targetPlayerId = targeting.selectedPlayerId;
        opts.targetSetColor = targeting.selectedColor;
        break;
      case 'sly_deal':
        opts.targetPlayerId = targeting.selectedPlayerId;
        opts.targetCardId = targeting.selectedCardId;
        break;
      case 'forced_deal':
        opts.targetPlayerId = targeting.selectedPlayerId;
        opts.targetCardId = targeting.selectedCardId;
        opts.offeredCardId = targeting.selectedMyCardId;
        break;
      case 'house':
      case 'hotel':
        opts.color = targeting.selectedColor;
        break;
      case 'rent':
        opts.color = targeting.selectedColor;
        if (targeting.selectedPlayerId) opts.targetPlayerId = targeting.selectedPlayerId;
        if (targeting.dtrCardIds && targeting.dtrCardIds.length > 0) opts.doubleTheRentCardIds = targeting.dtrCardIds;
        break;
    }

    socket.emit('game:play-card', { cardId: targeting.cardId, ...opts });
    setTargeting(null);
    setSelectedCardId(null);
  }

  function cancelTargeting() {
    setTargeting(null);
  }

  function sendReaction(emoji: string) {
    socket.emit('chat:reaction', { emoji });
    setReactionBarOpen(false);
  }

  // ─── Card click ────────────────────────────────────────────────────

  function handleCardClick(card: AnyCard) {
    if (reorderMode) return;
    if (targeting) { cancelTargeting(); return; }
    if (isDiscardPhase) {
      // Multi-select: a click toggles the selection, the banner button discards the batch.
      // (Drag onto the discard pile still discards a single card.)
      setDiscardSelection(prev =>
        prev.includes(card.id) ? prev.filter(id => id !== card.id) : [...prev, card.id]);
      return;
    }
    setSelectedCardId(card.id === selectedCardId ? null : card.id);
  }

  function handleHandCardClick(card: AnyCard, index: number) {
    if (swapMode !== null) {
      if (swapMode === -1) {
        setSwapMode(index);
      } else {
        if (swapMode !== index) reorderHand(swapMode, index);
        setSwapMode(null);
      }
      return;
    }
    handleCardClick(card);
  }

  function playCardSimple(card: AnyCard, opts: Record<string, any> = {}) {
    socket.emit('game:play-card', { cardId: card.id, ...opts });
    setSelectedCardId(null);
    setTargeting(null);
  }

  // ─── My-area targeting handlers ────────────────────────────────────

  function handleMySetClick(color: PropertyColor) {
    if (!targeting) return;
    const step = targeting.steps[targeting.currentStep];
    if (step?.type === 'select_rent_color') advanceTargeting({ selectedColor: color });
  }

  function handleMyCardClick(cardId: string) {
    if (!targeting) return;
    const step = targeting.steps[targeting.currentStep];
    if (step?.type === 'select_my_card') advanceTargeting({ selectedMyCardId: cardId });
  }

  // ─── Drag and Drop ─────────────────────────────────────────────────

  function handleDragStart(event: DragStartEvent) {
    if (reorderMode) return;
    const card = event.active.data.current?.card as AnyCard | undefined;
    if (card) setDraggedCard(card);
  }

  function handleDragEnd(event: DragEndEvent) {
    if (reorderMode) {
      const { active, over } = event;
      if (!over || active.id === over.id) return;
      const oldIdx = handOrder.indexOf(active.id as string);
      const newIdx = handOrder.indexOf(over.id as string);
      if (oldIdx !== -1 && newIdx !== -1) reorderHand(oldIdx, newIdx);
      return;
    }

    setDraggedCard(null);
    const { active, over } = event;
    if (!over || !isMyTurn || !gameState) return;
    if (turnPhase !== 'action' && turnPhase !== 'discard') return;

    const card = active.data.current?.card as AnyCard | undefined;
    if (!card) return;
    const dropId = over.id as string;

    // Discard phase: only discard pile accepts
    if (turnPhase === 'discard') {
      if (dropId === 'drop-discard') {
        socket.emit('game:discard', { cardIds: [card.id] });
        setSelectedCardId(null);
      }
      return;
    }

    // Action phase
    if (dropId === 'drop-bank') {
      playCardSimple(card, { asMoney: true });
      return;
    }

    if (dropId === 'drop-property' || dropId === 'my-area') {
      if (card.type === 'money') {
        playCardSimple(card, { asMoney: true });
        return;
      }
      if (card.type === 'property') {
        playCardSimple(card);
        return;
      }
      if (card.type === 'property_wildcard') {
        setSelectedCardId(card.id);
        setColorPicker({
          colors: wildcardColors(card),
          label: 'Choisis la couleur pour ce joker',
          resolve: (color) => {
            playCardSimple(card, { color });
            setColorPicker(null);
          },
        });
        return;
      }
      if (card.type === 'action' && (card.actionType === 'pass_go' || card.actionType === 'its_my_birthday')) {
        playCardSimple(card);
        return;
      }
      if (card.type === 'action' || card.type === 'rent') {
        setSelectedCardId(card.id);
        startTargeting(card);
        return;
      }
      playCardSimple(card, { asMoney: true });
      return;
    }

    if (dropId.startsWith('opponent-')) {
      const opponentId = over.data.current?.playerId as string;
      if (!opponentId) return;

      if (card.type === 'action' && card.actionType === 'debt_collector') {
        // Destructive instant play: ask for confirmation before emitting.
        const target = gameState.players.find(p => p.id === opponentId);
        setConfirmDebtCollector({
          card,
          targetPlayerId: opponentId,
          targetName: target?.name ?? 'ce joueur',
        });
        return;
      }
      if (card.type === 'action' && ['sly_deal', 'deal_breaker', 'forced_deal'].includes(card.actionType)) {
        setSelectedCardId(card.id);
        const ts = startTargeting(card);
        if (ts) setTargeting({ ...ts, selectedPlayerId: opponentId, currentStep: 1 });
        return;
      }
      if (card.type === 'rent' && card.colors === 'all') {
        setSelectedCardId(card.id);
        const ts = startTargeting(card);
        // The target player was already chosen by the drop: remove the
        // select_player step so picking the color goes straight to confirmation.
        if (ts) setTargeting({
          ...ts,
          steps: ts.steps.filter(s => s.type !== 'select_player'),
          selectedPlayerId: opponentId,
          currentStep: 0,
        });
        return;
      }
      playCardSimple(card, { asMoney: true });
      return;
    }

    if (dropId === 'drop-discard') {
      // In action phase, can't discard - just bank it
      playCardSimple(card, { asMoney: true });
    }
  }

  // ─── Render ────────────────────────────────────────────────────────

  const turnHint =
    !isMyTurn ? null
    : turnPhase === 'draw' ? 'Pioche tes cartes'
    : turnPhase === 'discard' ? 'Défausse jusqu\'à 7 cartes'
    : turnPhase === 'action' ? 'Joue jusqu\'à 3 cartes'
    : null;

  const targetingCard = targeting ? hand.find(c => c.id === targeting.cardId) : undefined;
  const sourceName = gameState.players.find(p => p.id === gameState.pendingAction?.sourcePlayerId)?.name;

  return (
    <DndContext sensors={sensors} onDragStart={handleDragStart} onDragEnd={handleDragEnd}>
      <div className={`game-screen ${draggedCard ? 'is-dragging' : ''} ${isDiscardPhase ? 'is-discarding' : ''}`}>

        <AnimatePresence>
          {gameState.phase === 'finished' && (
            <EndgameOverlay
              iWon={gameState.winnerId === myId}
              winnerName={gameState.players.find(p => p.id === gameState.winnerId)?.name}
            />
          )}
        </AnimatePresence>

        <header className="game-topbar">
          <Logo size="sm" />
          <div className="topbar-room">
            <span className="topbar-room-name">{currentRoom?.name}</span>
            {currentRoom && <span className="code">{currentRoom.id}</span>}
          </div>
          <div className={`turn-banner ${isMyTurn ? 'turn-banner-mine' : ''}`}>
            <span className="turn-banner-who">{isMyTurn ? 'TON TOUR' : `Tour de ${currentPlayer?.name}`}</span>
            {turnHint && <span className="turn-banner-hint">{turnHint}</span>}
            {turnPhase === 'action' && (
              <span className="action-pips" title={`${gameState.actionsRemaining} action(s) restante(s)`}>
                {[0, 1, 2].map(i => (
                  <span key={i} className={`action-pip ${i < gameState.actionsRemaining ? 'on' : ''}`} />
                ))}
              </span>
            )}
          </div>
          <div className="topbar-turn">
            Tour {gameState.turnNumber}
            {remainingMs != null && (
              <span
                className={`turn-timer ${remainingMs <= 10000 ? 'turn-timer-low' : ''}`}
                title="Temps restant"
              >
                {Math.floor(remainingMs / 60000)}:{String(Math.floor((remainingMs % 60000) / 1000)).padStart(2, '0')}
              </span>
            )}
          </div>
        </header>

        <LayoutGroup>
        <div className="board">
          <div className="board-opponents">
            {opponents.map(p => (
              <PlayerArea
                key={p.id}
                player={p}
                isMe={false}
                isActive={p.id === currentPlayer?.id}
                targeting={targeting}
                pendingAction={pendingAction}
                onClickPlayer={() => handleTargetPlayer(p.id)}
                onClickCard={handleTargetCard}
                onClickSet={handleTargetSet}
              />
            ))}
          </div>

          <div className="board-center">
            <div className="piles">
              <div className="pile draw-pile" title={`${gameState.drawPileCount} cartes dans la pioche`}>
                <div className="pile-stack">
                  {gameState.drawPileCount > 0
                    ? [0, 1, 2].map(i => <CardBack key={i} size="sm" className="pile-stack-card" style={{ '--i': i } as React.CSSProperties} />)
                    : <div className="card-slot card-slot-sm">Vide</div>}
                </div>
                <div className="pile-label">Pioche <span className="pile-count">{gameState.drawPileCount}</span></div>
              </div>
              <DropZone id="drop-discard" className={`pile discard-pile ${isDiscardPhase ? 'discard-pile-active' : ''}`}>
                <div className="pile-stack">
                  <AnimatePresence mode="popLayout">
                    {topDiscard ? (
                      <motion.div
                        key={topDiscard.id}
                        initial={{ y: -30, rotate: -8, opacity: 0 }}
                        animate={{ y: 0, rotate: 3, opacity: 1 }}
                        exit={{ opacity: 0 }}
                        transition={{ type: 'spring', stiffness: 300, damping: 22 }}
                      >
                        <Card card={topDiscard} size="sm" />
                      </motion.div>
                    ) : (
                      <div className="card-slot card-slot-sm">Défausse</div>
                    )}
                  </AnimatePresence>
                </div>
                <div className="pile-label">Défausse <span className="pile-count">{gameState.discardPileCount ?? gameState.discardPile.length}</span></div>
              </DropZone>
            </div>
            <div className="notif-log">
              <AnimatePresence initial={false}>
                {notifications.slice(-4).map((msg, i) => (
                  <motion.div
                    key={`${notifications.length - 4 + i}-${msg.slice(0, 20)}`}
                    className="notif"
                    initial={{ y: 20, opacity: 0 }}
                    animate={{ y: 0, opacity: 1 }}
                    exit={{ opacity: 0, height: 0, marginBottom: 0 }}
                    transition={{ duration: 0.3 }}
                  >
                    {msg}
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          </div>

          {me && (
            <div className={`board-me ${isMyTurn ? 'board-me-active' : ''}`}>
              <DropZone id="drop-property" className="my-zone my-properties-zone">
                <div className="zone-head">
                  <h3>Mes propriétés</h3>
                  <SetPips complete={me.propertySets.filter(s => s.isComplete).length} />
                </div>
                <div className="my-psets">
                  {me.propertySets.map((set, i) => (
                    <MyPropertySet
                      key={`${set.color}-${i}`}
                      set={set}
                      targeting={targeting}
                      isMyTurn={isMyTurn}
                      onClickSet={handleMySetClick}
                      onClickCard={handleMyCardClick}
                      mySets={me.propertySets}
                    />
                  ))}
                  {me.propertySets.length === 0 && <div className="zone-empty">Dépose tes propriétés ici</div>}
                </div>
                {(me.orphans ?? []).length > 0 && (
                  <div className="my-orphans">
                    <span className="my-orphans-label">Orphelins</span>
                    <div className="my-orphans-cards">
                      {(me.orphans ?? []).map(c => <Card key={c.id} card={c} size="xs" />)}
                    </div>
                  </div>
                )}
              </DropZone>

              <DropZone id="drop-bank" className="my-zone my-bank-zone">
                <BankPile cards={me.bank} size="sm" emptyLabel="Dépose ton argent ici" />
              </DropZone>
            </div>
          )}
        </div>
        </LayoutGroup>

        <div className="dock">
          {targeting && (
            <TargetingOverlay
              targeting={targeting}
              card={targetingCard}
              opponents={opponents}
              onConfirm={confirmTargeting}
              onCancel={cancelTargeting}
            />
          )}

          {jsnChainForMe && gameState.pendingAction && (
            <JsnChainBar action={gameState.pendingAction} />
          )}

          {!jsnChainForMe && pendingForMe && gameState.pendingAction && me && (
            <PendingActionBar action={gameState.pendingAction} me={me} sourceName={sourceName} />
          )}

          <AnimatePresence>
            {selectedCard && !targeting && (
              <motion.div
                key="card-info"
                className="selected-card-info"
                initial={{ y: 30, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                exit={{ y: 30, opacity: 0 }}
                transition={{ duration: 0.25 }}
              >
                <strong>{displayName(selectedCard)}</strong>
                <span className="card-desc">{selectedCard.description}</span>
                <span className="card-val">Valeur : {selectedCard.value}M</span>
              </motion.div>
            )}
            {isDiscardPhase && (
              <motion.div
                key="discard"
                className="discard-banner"
                initial={{ y: 30, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                exit={{ y: 30, opacity: 0 }}
                transition={{ duration: 0.25 }}
              >
                <span>Défausse {hand.length - 7} carte{hand.length - 7 > 1 ? 's' : ''} : clique sur les cartes pour les sélectionner, ou glisse-en une sur la défausse</span>
                {discardSelection.length > 0 && (
                  <button
                    className="discard-banner-btn"
                    onClick={() => {
                      socket.emit('game:discard', { cardIds: discardSelection });
                      setDiscardSelection([]);
                    }}
                  >
                    Défausser la sélection ({discardSelection.length})
                  </button>
                )}
                <span className="discard-banner-count">{hand.length}/7</span>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <AnimatePresence>
          {actionFlash && (
            <motion.div
              key="action-flash"
              className="action-flash-overlay"
              initial={{ scale: 0.5, opacity: 0, rotate: -4 }}
              animate={{ scale: 1, opacity: 1, rotate: -2 }}
              exit={{ scale: 1.4, opacity: 0 }}
              transition={{ duration: 0.4, ease: 'easeOut' }}
            >
              {actionFlash}
            </motion.div>
          )}
        </AnimatePresence>

        <div className="floating-reactions">
          {floatingReactions.map(r => (
            <div key={r.id} className="floating-reaction" style={{ left: `${r.x}%` }}>
              <span className="floating-emoji">{r.emoji}</span>
              <span className="floating-name">{r.playerName}</span>
            </div>
          ))}
        </div>

        {chatOpen && <ChatPanel myId={myId} onClose={() => setChatOpen(false)} />}

        <div className={`player-hand-area ${isDiscardPhase ? 'discard-mode' : ''}`}>
          {handVisible && (
            <>
              {hand.length > 1 && (
                <div className="hand-sort-bar">
                  <button className={`btn-sort ${swapMode !== null ? 'btn-sort-active' : ''}`} onClick={() => setSwapMode(swapMode !== null ? null : -1)} title="Cliquer deux cartes pour les échanger">
                    &#8644; Déplacer
                  </button>
                  <button className="btn-sort" onClick={() => sortHand('type')}>Par type</button>
                  <button className="btn-sort" onClick={() => sortHand('color')}>Par couleur</button>
                  <button className="btn-sort" onClick={() => sortHand('value')}>Par valeur</button>
                  {swapMode !== null && (
                    <span className="swap-hint">
                      {swapMode === -1 ? 'Clique sur la carte à déplacer' : 'Clique sur la destination'}
                    </span>
                  )}
                </div>
              )}
              <div className={`hand ${reorderMode ? 'reorder-active' : ''}`}>
                {reorderMode ? (
                  <SortableContext items={handOrder} strategy={horizontalListSortingStrategy}>
                    {sortedHand.map((card, i) => (
                      <SortableCardInHand
                        key={card.id}
                        card={card}
                        index={i}
                        onClick={() => handleCardClick(card)}
                      />
                    ))}
                  </SortableContext>
                ) : (
                  <AnimatePresence mode="popLayout">
                    {sortedHand.map((card, i) => (
                      <CardInHand
                        key={card.id}
                        card={card}
                        index={i}
                        selected={swapMode === i || (swapMode === null && (card.id === selectedCardId || (isDiscardPhase && discardSelection.includes(card.id))))}
                        onClick={() => handleHandCardClick(card, i)}
                        isDragDisabled={!isMyTurn || (turnPhase !== 'action' && turnPhase !== 'discard')}
                        discardMode={isDiscardPhase}
                      />
                    ))}
                  </AnimatePresence>
                )}
                {hand.length === 0 && <div className="empty-text">Pas de cartes en main</div>}
              </div>
            </>
          )}

          <div className="action-bar">
            <div className="action-bar-left">
              <button className="btn-icon" onClick={() => setHandVisible(v => !v)} title={handVisible ? 'Cacher la main' : 'Voir la main'}>
                {handVisible
                  ? <><span className="hide-mobile">Cacher la main</span><span className="show-mobile">Cacher</span></>
                  : <><span className="hide-mobile">Voir la main ({hand.length})</span><span className="show-mobile">Voir ({hand.length})</span></>}
              </button>
              {hand.length > 0 && (
                <button className={`btn-icon ${reorderMode ? 'active' : ''}`} onClick={toggleReorderMode}>
                  {reorderMode ? 'Terminer' : 'Réorganiser'}
                </button>
              )}
              <button className={`btn-icon ${chatOpen ? 'active' : ''}`} onClick={() => setChatOpen(v => !v)} title="Chat">
                &#128172;
              </button>
              <button className={`btn-icon ${reactionBarOpen ? 'active' : ''}`} onClick={() => setReactionBarOpen(v => !v)} title="Réactions">
                &#128293;
              </button>
            </div>

            <div className="action-bar-main">
              {!reorderMode && isMyTurn && turnPhase === 'draw' && (
                <button className="btn btn-primary btn-big" onClick={() => socket.emit('game:draw')}>
                  Piocher {hand.length === 0 ? '5' : '2'} cartes
                </button>
              )}

              {!reorderMode && isMyTurn && turnPhase === 'action' && selectedCard && !targeting && (
                <QuickActions
                  card={selectedCard}
                  hand={hand}
                  actionsRemaining={gameState.actionsRemaining}
                  onPlay={(opts) => playCardSimple(selectedCard, opts)}
                  onStartTargeting={(dtrCardIds) => startTargeting(selectedCard, dtrCardIds)}
                />
              )}

              {!reorderMode && isMyTurn && turnPhase === 'action' && (
                <button className="btn btn-secondary btn-end-turn" onClick={() => {
                  if (hand.length > 7 && gameState.actionsRemaining > 0) {
                    setShowDiscardConfirm(true);
                  } else {
                    socket.emit('game:end-turn');
                  }
                }}>
                  Fin du tour
                </button>
              )}

              {!isMyTurn && !pendingForMe && (
                <span className="waiting-hint">En attente de {currentPlayer?.name}…</span>
              )}
            </div>
          </div>

          {reactionBarOpen && (
            <div className="reaction-bar">
              {REACTION_EMOJIS.map(emoji => (
                <button key={emoji} className="reaction-btn" onClick={() => sendReaction(emoji)}>
                  {emoji}
                </button>
              ))}
            </div>
          )}
        </div>

        {showDiscardConfirm && (
          <div className="modal-overlay" onClick={() => setShowDiscardConfirm(false)}>
            <div className="modal discard-confirm" onClick={e => e.stopPropagation()}>
              <div className="modal-title">Tu as {hand.length} cartes en main !</div>
              <p className="modal-sub">
                Il te reste {gameState.actionsRemaining} action{gameState.actionsRemaining > 1 ? 's' : ''}.
                Tu peux jouer des cartes pour descendre à 7 sans défausser.
              </p>
              <p className="modal-detail">
                {hand.length - 7} carte{hand.length - 7 > 1 ? 's' : ''} à défausser si tu termines maintenant.
              </p>
              <div className="modal-actions">
                <button className="btn btn-primary" onClick={() => setShowDiscardConfirm(false)}>
                  Jouer des cartes
                </button>
                <button className="btn btn-danger" onClick={() => {
                  setShowDiscardConfirm(false);
                  socket.emit('game:end-turn');
                }}>
                  Défausser quand même
                </button>
              </div>
            </div>
          </div>
        )}

        {confirmDebtCollector && (
          <div className="modal-overlay" onClick={() => setConfirmDebtCollector(null)}>
            <div className="modal" onClick={e => e.stopPropagation()}>
              <div className="modal-title">Jouer Collecteur de dette sur {confirmDebtCollector.targetName} ?</div>
              <p className="modal-sub">
                {confirmDebtCollector.targetName} devra te payer 5M immédiatement. La carte sera consommée.
              </p>
              <div className="modal-actions">
                <button className="btn btn-secondary" onClick={() => setConfirmDebtCollector(null)}>
                  Annuler
                </button>
                <button
                  className="btn btn-danger"
                  onClick={() => {
                    playCardSimple(confirmDebtCollector.card, { targetPlayerId: confirmDebtCollector.targetPlayerId });
                    setConfirmDebtCollector(null);
                  }}
                >
                  Jouer la carte
                </button>
              </div>
            </div>
          </div>
        )}

        {colorPicker && (
          <ColorPicker
            colors={colorPicker.colors}
            label={colorPicker.label}
            onPick={colorPicker.resolve}
            onCancel={() => setColorPicker(null)}
          />
        )}

        <DragOverlay>
          {!reorderMode && draggedCard ? <CardGhost card={draggedCard} /> : null}
        </DragOverlay>
      </div>
    </DndContext>
  );
}
