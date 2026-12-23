import { useState, useEffect, useRef } from 'react';
import {
  DndContext, DragOverlay, pointerWithin, closestCenter,
  type CollisionDetection, type DragStartEvent, type DragEndEvent, type DragOverEvent,
  PointerSensor, TouchSensor, useSensor, useSensors,
} from '@dnd-kit/core';
import { motion, AnimatePresence } from 'framer-motion';
import { socket } from '../socket/index.ts';
import { useStore } from '../store/useStore.ts';
import {
  displayName, REACTION_EMOJIS,
  type AnyCard, type PropertyColor, type PendingAction, type PropertySet,
} from '@monopoly-deal/shared';
import { PlayerArea, SetPips } from '../components/PlayerArea.tsx';
import { DropZone } from '../components/DropZone.tsx';
import { TargetingOverlay, ColorPicker } from '../components/TargetingOverlay.tsx';
import { Card, CardBack } from '../components/cards/Card.tsx';
import { BankPile } from '../components/BankPile.tsx';
import { Logo } from '../components/Logo.tsx';
import { Hand, HandSortControl, CardGhost } from '../components/game/Hand.tsx';
import { MyPropertySet } from '../components/game/MyPropertySet.tsx';
import { QuickActions } from '../components/game/QuickActions.tsx';
import { ColorDropOverlay } from '../components/game/ColorDropOverlay.tsx';
import { buildingOptions, rentOptions, wildcardOptions, type ColorOption } from '../components/game/playOptions.ts';
import { PendingActionBar, JsnChainBar } from '../components/game/ResponseBars.tsx';
import { ChatPanel } from '../components/game/ChatPanel.tsx';
import { EndgameOverlay } from '../components/game/EndgameOverlay.tsx';
import type { TargetingState, TargetingStep } from '../components/types.ts';
import { audioManager } from '../audio/AudioManager.ts';
import { SOUND_NAMES } from '../audio/soundMap.ts';
import { AudioControls } from '../components/AudioControls.tsx';

/** Haptic feedback — no-op on unsupported devices. */
function haptic(pattern: number | number[] = 10) {
  if (typeof navigator !== 'undefined' && 'vibrate' in navigator) {
    navigator.vibrate(pattern);
  }
}

const FLASH_LABELS: Record<PendingAction['type'], string> = {
  rent: 'Loyer !',
  its_my_birthday: 'Anniversaire !',
  debt_collector: 'Dette !',
  deal_breaker: 'Rupture de transaction !',
  sly_deal: 'Vol de propriété !',
  forced_deal: 'Marché forcé !',
};

interface DragInfo {
  card: AnyCard;
  source: 'hand' | 'table';
  fromColor?: PropertyColor;
}

/** Color panels first, then opponents, then zones, then hand slots (reordering). */
const collisionDetection: CollisionDetection = (args) => {
  // Dragging a wildcard already on the table: only my other sets are valid
  // targets (same color excluded, duo wildcards limited to their two colors),
  // and only while the pointer is actually over a set — no drop-anywhere.
  const dragData = args.active.data.current as DragInfo | undefined;
  if (String(args.active.id).startsWith('table-') && dragData?.source === 'table') {
    const wildColors = dragData.card.type === 'property_wildcard' && dragData.card.colors !== 'all'
      ? dragData.card.colors
      : null;
    const setContainers = args.droppableContainers.filter((c) => {
      if (!String(c.id).startsWith('pset-')) return false;
      const color = (c.data.current as { color?: PropertyColor } | undefined)?.color;
      if (!color || color === dragData.fromColor) return false;
      return !wildColors || wildColors.includes(color);
    });
    return pointerWithin({ ...args, droppableContainers: setContainers });
  }
  const hits = pointerWithin(args);
  const source = (args.active.data.current as DragInfo | undefined)?.source;
  const handIds = new Set(
    args.droppableContainers
      .filter((c) => (c.data.current as DragInfo | undefined)?.source === 'hand')
      .map((c) => String(c.id)),
  );
  const nonHandHits = hits.filter((h) => !handIds.has(String(h.id)));
  if (source === 'hand' && nonHandHits.length === 0 && hits.length > 0) {
    // Reordering inside the hand: nearest slot center wins. pointerWithin would
    // return the leftmost overlapped slot, which makes drop targets feel wrong
    // in a tightly fanned hand.
    const handContainers = args.droppableContainers.filter((c) => handIds.has(String(c.id)));
    return closestCenter({ ...args, droppableContainers: handContainers });
  }
  if (hits.length <= 1) return hits;
  const rank = (id: string) =>
    id.startsWith('color-') ? 0 : id.startsWith('opponent-') ? 1 : id.startsWith('drop-') ? 2 : 3;
  return [...hits].sort((a, b) => rank(String(a.id)) - rank(String(b.id)));
};

export function Game() {
  const {
    gameState, hand, handOrder, handSort, setHandSort, freshIds, clearFresh,
    notifications, currentRoom, floatingReactions, removeFloatingReaction, reorderHand,
    setsOrder,
  } = useStore();
  const [selectedCardId, setSelectedCardId] = useState<string | null>(null);
  const [targeting, setTargeting] = useState<TargetingState | null>(null);
  const [dragged, setDragged] = useState<DragInfo | null>(null);
  /** True while a hand card is still hovering the hand (reordering, not playing). */
  const [dragInHand, setDragInHand] = useState(false);
  const [colorPicker, setColorPicker] = useState<{
    options: ColorOption[];
    label: string;
    resolve: (color: PropertyColor) => void;
  } | null>(null);
  const [showDiscardConfirm, setShowDiscardConfirm] = useState(false);
  const [confirmDiscardDrag, setConfirmDiscardDrag] = useState<AnyCard | null>(null);
  /** Small-screen detection, used to shrink the drag ghost on mobile. */
  const [isMobile] = useState(() => typeof window !== 'undefined' && window.matchMedia('(max-width: 760px)').matches);
  const [showLeaveConfirm, setShowLeaveConfirm] = useState(false);
  const [discardSelection, setDiscardSelection] = useState<string[]>([]);
  const [now, setNow] = useState(() => Date.now());
  const [handVisible, setHandVisible] = useState(true);
  const [chatOpen, setChatOpen] = useState(false);
  const [reactionBarOpen, setReactionBarOpen] = useState(false);
  const [actionFlash, setActionFlash] = useState<string | null>(null);
  /** Toast for automatic actions (auto-draw, auto-end-turn, auto-payment…). */
  const [autoToast, setAutoToast] = useState<string | null>(null);
  const prevPendingRef = useRef<PendingAction | null>(null);

  /** Show a brief toast for an automatic action so the player understands what happened. */
  function showAutoToast(message: string, duration = 2000) {
    setAutoToast(message);
    setTimeout(() => setAutoToast(null), duration);
  }

  // Auto-remove floating reactions after 3s
  useEffect(() => {
    if (floatingReactions.length === 0) return;
    const latest = floatingReactions[floatingReactions.length - 1];
    const timer = setTimeout(() => removeFloatingReaction(latest.id), 3000);
    return () => clearTimeout(timer);
  }, [floatingReactions]);

  // Newly drawn cards glow for a moment
  useEffect(() => {
    if (freshIds.length === 0) return;
    const t = setTimeout(clearFresh, 2500);
    return () => clearTimeout(t);
  }, [freshIds]);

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
    useSensor(TouchSensor, { activationConstraint: { delay: 50, tolerance: 8 } }),
  );

  const pendingAction = gameState?.pendingAction ?? null;
  useEffect(() => {
    if (pendingAction && pendingAction !== prevPendingRef.current) {
      setActionFlash(FLASH_LABELS[pendingAction.type] ?? 'Action !');
      haptic([30, 50, 30]);
      const t = setTimeout(() => setActionFlash(null), 1800);
      prevPendingRef.current = pendingAction;
      return () => clearTimeout(t);
    }
    if (!pendingAction && prevPendingRef.current) {
      setActionFlash(null);
    }
    prevPendingRef.current = pendingAction;
  }, [pendingAction]);

  // ─── Automation: auto-draw at the start of my turn ──────────────────
  // When it's my turn and I'm in the draw phase with no pending action,
  // automatically draw after a short delay so the player sees whose turn it is.
  const mySocketId = socket.id;
  const isMyTurnAuto = gameState?.players[gameState.currentPlayerIndex]?.id === mySocketId;
  useEffect(() => {
    if (!gameState || !isMyTurnAuto) return;
    if (gameState.turnPhase !== 'draw') return;
    if (gameState.pendingAction) return;
    if (gameState.phase !== 'playing') return;
    const t = setTimeout(() => {
      showAutoToast('Pioche automatique…', 1500);
      audioManager.play(SOUND_NAMES.CARD_DRAW);
      haptic(15);
      socket.emit('game:draw');
    }, 900);
    return () => clearTimeout(t);
  }, [gameState?.turnPhase, gameState?.currentPlayerIndex, isMyTurnAuto, gameState?.pendingAction, gameState?.phase]);

  // ─── Automation: auto-end-turn when no actions remain ───────────────
  // When I've used all my actions and there's nothing pending, automatically
  // end the turn after a short delay. The player sees a toast explaining why.
  // NOT triggered when the player has wildcards in play — rearranging them is
  // a free action during your turn, and auto-ending would rob the player of it.
  const hasWildcardsInPlay = gameState?.players
    .find(p => p.id === mySocketId)
    ?.propertySets.some(s => s.cards.some(c => c.type === 'property_wildcard')) ?? false;

  useEffect(() => {
    if (!gameState || !isMyTurnAuto) return;
    if (gameState.turnPhase !== 'action') return;
    if (gameState.pendingAction) return;
    if (gameState.phase !== 'playing') return;
    if (gameState.actionsRemaining > 0) return;
    // Don't auto-end while the player is mid-targeting or dragging.
    if (targeting) return;
    if (dragged) return;
    // Don't auto-end when wildcards are in play: the player may want to
    // rearrange them for free before ending the turn manually.
    if (hasWildcardsInPlay) return;
    const t = setTimeout(() => {
      showAutoToast('Plus d\'actions — fin de ton tour', 2000);
      haptic(10);
      audioManager.play(SOUND_NAMES.TURN_END);
      socket.emit('game:end-turn');
    }, 1400);
    return () => clearTimeout(t);
  }, [gameState?.actionsRemaining, gameState?.turnPhase, isMyTurnAuto, gameState?.pendingAction, gameState?.phase, targeting, dragged, hasWildcardsInPlay]);

  if (!gameState) return null;

  const myId = socket.id;
  const currentPlayer = gameState.players[gameState.currentPlayerIndex];
  const isMyTurn = currentPlayer?.id === myId;
  const me = gameState.players.find(p => p.id === myId);
  const mySets = me?.propertySets ?? [];
  // Display order of my sets: the player's manual order first, then any new
  // sets the server introduced (appended in server order).
  const orderedSets: PropertySet[] = (() => {
    const byId = new Map(mySets.map(s => [s.id, s]));
    const seen = new Set<string>();
    const ordered: PropertySet[] = [];
    for (const id of setsOrder) {
      const s = byId.get(id);
      if (s && !seen.has(s.id)) { ordered.push(s); seen.add(s.id); }
    }
    for (const s of mySets) if (!seen.has(s.id)) ordered.push(s);
    return ordered;
  })();
  const opponents = gameState.players.filter(p => p.id !== myId);
  const selectedCard = hand.find(c => c.id === selectedCardId);
  const turnPhase = gameState.turnPhase;
  const isDiscardPhase = isMyTurn && turnPhase === 'discard';
  const isActionPhase = isMyTurn && turnPhase === 'action';
  const canRearrange = isMyTurn && (turnPhase === 'action' || turnPhase === 'draw');

  const pendingForMe = gameState.pendingAction &&
    gameState.pendingAction.targetPlayerIds.includes(myId!) &&
    !gameState.pendingAction.respondedPlayerIds.includes(myId!);

  const jsnChainForMe = gameState.pendingAction?.jsnChain?.awaitingCounterFrom === myId;

  const handMap = new Map(hand.map(c => [c.id, c]));
  const sortedHand = handOrder.map(id => handMap.get(id)).filter(Boolean) as AnyCard[];
  const topDiscard = gameState.discardPile[gameState.discardPile.length - 1];
  const remainingMs = turnEndsAt != null ? Math.max(0, turnEndsAt - now) : null;

  const dtrCards = (excludeId?: string) => hand
    .filter(c => c.id !== excludeId && c.type === 'action' && c.actionType === 'double_the_rent')
    .slice(0, Math.max(0, gameState.actionsRemaining - 1));

  // ─── Targeting logic ───────────────────────────────────────────────

  function startTargeting(card: AnyCard) {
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
        default:
          return null;
      }
    } else if (card.type === 'rent' && card.colors === 'all') {
      steps = [
        { type: 'select_rent_color', label: 'Choisis la couleur du loyer' },
        { type: 'select_player', label: 'Choisis le joueur qui paye' },
      ];
    }

    if (steps.length === 0) return null;

    const state: TargetingState = {
      cardId: card.id,
      actionType: card.type === 'action' ? card.actionType : 'rent',
      steps,
      currentStep: 0,
    };
    setTargeting(state);
    return state;
  }

  /** Rent with its color already known; asks for a player (wild) and/or Double the Rent. */
  function startRent(card: AnyCard, color: PropertyColor, opts: { targetPlayerId?: string; dtrCardIds?: string[] } = {}) {
    if (card.type !== 'rent') return;
    const needsPlayer = card.colors === 'all' && !opts.targetPlayerId;
    const canDouble = dtrCards(card.id).length > 0 && !opts.dtrCardIds;
    if (!needsPlayer && !canDouble) {
      playCardSimple(card, {
        color,
        ...(opts.targetPlayerId ? { targetPlayerId: opts.targetPlayerId } : {}),
        ...(opts.dtrCardIds?.length ? { doubleTheRentCardIds: opts.dtrCardIds } : {}),
      });
      return;
    }
    setSelectedCardId(card.id);
    setTargeting({
      cardId: card.id,
      actionType: 'rent',
      steps: needsPlayer ? [{ type: 'select_player', label: 'Choisis le joueur qui paye' }] : [],
      currentStep: 0,
      selectedColor: color,
      selectedPlayerId: opts.targetPlayerId,
      dtrCardIds: opts.dtrCardIds ?? [],
    });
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

  function toggleTargetingDtr(cardId: string) {
    setTargeting(prev => {
      if (!prev) return prev;
      const ids = prev.dtrCardIds ?? [];
      return { ...prev, dtrCardIds: ids.includes(cardId) ? ids.filter(id => id !== cardId) : [...ids, cardId] };
    });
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
      case 'rent':
        opts.color = targeting.selectedColor;
        if (targeting.selectedPlayerId) opts.targetPlayerId = targeting.selectedPlayerId;
        if (targeting.dtrCardIds && targeting.dtrCardIds.length > 0) opts.doubleTheRentCardIds = targeting.dtrCardIds;
        break;
    }

    audioManager.play(SOUND_NAMES.CARD_PLAY_ACTION);
    haptic(20);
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

  // ─── Card play ─────────────────────────────────────────────────────

  function handleCardClick(card: AnyCard) {
    if (targeting) { cancelTargeting(); return; }
    if (isDiscardPhase) {
      // Multi-select: a click toggles the selection, the banner button discards the batch.
      // (Drag onto the discard pile asks for confirmation, then discards a single card.)
      haptic(5);
      setDiscardSelection(prev =>
        prev.includes(card.id) ? prev.filter(id => id !== card.id) : [...prev, card.id]);
      return;
    }
    setSelectedCardId(card.id === selectedCardId ? null : card.id);
  }

  function playCardSimple(card: AnyCard, opts: Record<string, any> = {}) {
    // Play appropriate sound based on card type
    if (opts.asMoney) {
      audioManager.play(SOUND_NAMES.CARD_PLAY_MONEY);
    } else if (card.type === 'property' || card.type === 'property_wildcard') {
      audioManager.play(SOUND_NAMES.CARD_PLAY_PROPERTY);
    } else if (card.type === 'action' || card.type === 'rent') {
      audioManager.play(SOUND_NAMES.CARD_PLAY_ACTION);
    }
    haptic(15);
    socket.emit('game:play-card', { cardId: card.id, ...opts });
    setSelectedCardId(null);
    setTargeting(null);
  }

  function pickColor(options: ColorOption[], label: string, then: (color: PropertyColor) => void) {
    const usable = options.filter(o => !o.disabled);
    if (usable.length === 1) { then(usable[0].color); return; }
    if (usable.length === 0) return;
    setColorPicker({ options, label, resolve: (c) => { setColorPicker(null); then(c); } });
  }

  // ─── Wildcards already on the table ────────────────────────────────

  function rearrange(card: AnyCard, toColor: PropertyColor) {
    socket.emit('game:rearrange', { cardId: card.id, toColor });
  }

  function handleWildcardClick(card: AnyCard, fromColor: PropertyColor) {
    if (card.type !== 'property_wildcard') return;
    if (card.colors !== 'all') {
      rearrange(card, card.colors[0] === fromColor ? card.colors[1] : card.colors[0]);
      return;
    }
    setColorPicker({
      options: wildcardOptions(card, mySets, fromColor),
      label: 'Déplacer le joker vers…',
      resolve: (c) => { setColorPicker(null); rearrange(card, c); },
    });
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

  /** Color drop panels shown over my properties for the card being dragged. */
  function dropOverlayFor(info: DragInfo | null): { title: string; options: ColorOption[]; empty?: string } | null {
    if (!info) return null;
    const { card, source } = info;
    if (source === 'table') {
      // No color overlay: the target sets themselves are the drop zones.
      return null;
    }
    if (!isActionPhase) return null;
    if (card.type === 'rent') {
      const options = rentOptions(card, mySets);
      const none = options.every(o => o.disabled);
      return {
        title: none ? 'Aucune propriété pour ce loyer' : 'Dépose sur la couleur à réclamer',
        options,
        empty: 'Dépose-le dans ta banque pour le garder en argent',
      };
    }
    if (card.type === 'property_wildcard') {
      return { title: 'Poser le joker en…', options: wildcardOptions(card, mySets) };
    }
    if (card.type === 'action' && (card.actionType === 'house' || card.actionType === 'hotel')) {
      return {
        title: card.actionType === 'house' ? 'Poser la maison sur…' : 'Poser l\'hôtel sur…',
        options: buildingOptions(card, mySets),
        empty: card.actionType === 'house' ? 'Il faut un set complet sans maison' : 'Il faut un set complet avec maison',
      };
    }
    return null;
  }

  function handleDragStart(event: DragStartEvent) {
    const data = event.active.data.current as DragInfo | undefined;
    if (data?.card) {
      setDragged({ card: data.card, source: data.source, fromColor: data.fromColor });
      audioManager.play(SOUND_NAMES.CARD_PICKUP);
    }
    setDragInHand(data?.source === 'hand');
    setSelectedCardId(null);
  }

  function handleDragOver(event: DragOverEvent) {
    if (dragged?.source !== 'hand' || !event.over) return;
    setDragInHand(handOrder.includes(String(event.over.id)));
  }

  function handleDragEnd(event: DragEndEvent) {
    setDragged(null);
    const { active, over } = event;

    const data = active.data.current as DragInfo | undefined;
    if (!over || !data?.card) return;
    const card = data.card;
    const dropId = String(over.id);

    // Reorder inside the hand: allowed at any time
    if (data.source === 'hand' && handOrder.includes(dropId)) {
      if (dropId !== active.id) reorderHand(handOrder.indexOf(String(active.id)), handOrder.indexOf(dropId));
      return;
    }

    if (!isMyTurn) return;

    audioManager.play(SOUND_NAMES.CARD_DROP);

    // Wildcard already on the table: drop directly on a target set.
    if (data.source === 'table') {
      if (dropId.startsWith('pset-')) {
        const targetColor = over.data.current?.color as PropertyColor | undefined;
        if (targetColor && targetColor !== data.fromColor) { haptic(10); rearrange(card, targetColor); }
        return;
      }
      // Fallback: color panel (kept for safety, no longer shown for table drags).
      const toColor = over.data.current?.color as PropertyColor | undefined;
      if (dropId.startsWith('color-') && toColor && toColor !== data.fromColor) { haptic(10); rearrange(card, toColor); }
      return;
    }

    // Discard phase: only discard pile accepts
    if (turnPhase === 'discard') {
      if (dropId === 'drop-discard') {
        // Confirm first: a stray drag must not irreversibly discard a card.
        setConfirmDiscardDrag(card);
      }
      return;
    }
    if (turnPhase !== 'action') return;

    if (dropId.startsWith('color-')) {
      const color = over.data.current?.color as PropertyColor;
      haptic(10);
      if (card.type === 'rent') startRent(card, color);
      else playCardSimple(card, { color });
      return;
    }

    if (dropId === 'drop-bank' || dropId === 'drop-discard') {
      if (card.type === 'property' || card.type === 'property_wildcard') return;
      haptic(10);
      playCardSimple(card, { asMoney: true });
      return;
    }

    if (dropId === 'drop-property') {
      // Dropped on the zone but not on a color panel: resolve the color like a click would.
      const needsColor = dropOverlayFor({ card, source: 'hand' });
      if (needsColor) {
        pickColor(needsColor.options, needsColor.title, (color) => {
          if (card.type === 'rent') startRent(card, color);
          else playCardSimple(card, { color });
        });
        return;
      }
      if (card.type === 'money') { haptic(10); playCardSimple(card, { asMoney: true }); return; }
      if (card.type === 'property') { haptic(10); playCardSimple(card); return; }
      if (card.type === 'action' && (card.actionType === 'pass_go' || card.actionType === 'its_my_birthday')) {
        haptic(10);
        playCardSimple(card);
        return;
      }
      if (card.type === 'action') {
        setSelectedCardId(card.id);
        startTargeting(card);
      }
      return;
    }

    if (dropId.startsWith('opponent-')) {
      const opponentId = over.data.current?.playerId as string;
      if (!opponentId) return;

      // Money dropped on an opponent: auto-bank (no reason to target them with cash).
      if (card.type === 'money') {
        showAutoToast('Argent banqué automatiquement', 1500);
        playCardSimple(card, { asMoney: true });
        return;
      }

      // Debt collector dropped on a specific opponent: target is unambiguous,
      // play immediately. Players know the rules — no confirmation friction.
      if (card.type === 'action' && card.actionType === 'debt_collector') {
        playCardSimple(card, { targetPlayerId: opponentId });
        return;
      }
      if (card.type === 'action' && ['sly_deal', 'deal_breaker', 'forced_deal'].includes(card.actionType)) {
        setSelectedCardId(card.id);
        const ts = startTargeting(card);
        if (ts) setTargeting({ ...ts, selectedPlayerId: opponentId, currentStep: 1 });
        return;
      }
      if (card.type === 'rent') {
        const target = card.colors === 'all' ? opponentId : undefined;
        pickColor(rentOptions(card, mySets), 'Quelle couleur réclamer ?', (color) => startRent(card, color, { targetPlayerId: target }));
        return;
      }
      if (card.type === 'action' && card.actionType === 'its_my_birthday') {
        playCardSimple(card);
        return;
      }
      // Any other card dropped on an opponent: bank it as money.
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
  const overlay = dragInHand ? null : dropOverlayFor(dragged);

  return (
    <DndContext
      sensors={sensors}
      collisionDetection={collisionDetection}
      onDragStart={handleDragStart}
      onDragOver={handleDragOver}
      onDragEnd={handleDragEnd}
      onDragCancel={() => setDragged(null)}
    >
      <div className={`game-screen ${dragged && isMyTurn && !dragInHand ? 'is-dragging' : ''} ${dragInHand ? 'is-reordering' : ''} ${isDiscardPhase ? 'is-discarding' : ''}`}>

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
          <AudioControls />
        </header>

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
                  <AnimatePresence mode="wait">
                    {topDiscard ? (
                      <motion.div
                        key={topDiscard.id}
                        initial={{ y: -12, opacity: 0 }}
                        animate={{ y: 0, rotate: 3, opacity: 1 }}
                        exit={{ opacity: 0, transition: { duration: 0.12 } }}
                        transition={{ duration: 0.15, ease: 'easeOut' }}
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
                {notifications.slice(-4).map((n) => (
                  <motion.div
                    key={n.id}
                    className="notif"
                    title={n.text}
                    initial={{ y: 8, opacity: 0 }}
                    animate={{ y: 0, opacity: 1 }}
                    exit={{ opacity: 0, transition: { duration: 0.15 } }}
                    transition={{ duration: 0.2, ease: 'easeOut' }}
                  >
                    {n.text}
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          </div>

          {me && (
            <div className={`board-me ${isMyTurn ? 'board-me-active' : ''} ${mySets.length === 0 && me.bank.length === 0 ? 'board-me-empty' : ''}`}>
              <DropZone id="drop-property" className={`my-zone my-properties-zone ${mySets.length === 0 ? 'zone-compact' : ''}`}>
                <div className="zone-head">
                  <h3>Mes propriétés</h3>
                  <SetPips complete={mySets.filter(s => s.isComplete).length} />
                  {canRearrange && mySets.some(s => s.cards.some(c => c.type === 'property_wildcard')) && (
                    <span className="zone-hint hide-mobile">Clique un joker pour le retourner</span>
                  )}
                </div>
                <div className="my-psets">
                  {orderedSets.map((set) => (
                    <MyPropertySet
                      key={set.id}
                      set={set}
                      targeting={targeting}
                      canRearrange={canRearrange}
                      wildcardDrag={dragged && dragged.source === 'table' ? dragged : null}
                      onClickSet={handleMySetClick}
                      onClickCard={handleMyCardClick}
                      onWildcardClick={handleWildcardClick}
                      mySets={mySets}
                    />
                  ))}
                  {mySets.length === 0 && <div className="zone-empty">Dépose tes propriétés ici</div>}
                </div>
                {(me.orphans ?? []).length > 0 && (
                  <div className="my-orphans">
                    <span className="my-orphans-label">Orphelins</span>
                    <div className="my-orphans-cards">
                      {(me.orphans ?? []).map(c => <Card key={c.id} card={c} size="xs" />)}
                    </div>
                  </div>
                )}
                <AnimatePresence>
                  {overlay && <ColorDropOverlay key="color-drop" title={overlay.title} options={overlay.options} empty={overlay.empty} />}
                </AnimatePresence>
              </DropZone>

              <DropZone id="drop-bank" className={`my-zone my-bank-zone ${me.bank.length === 0 ? 'zone-compact' : ''}`}>
                <BankPile cards={me.bank} size="sm" emptyLabel="Dépose ton argent ici" />
              </DropZone>
            </div>
          )}
        </div>

        <div className="dock">
          {targeting && (
            <TargetingOverlay
              targeting={targeting}
              card={targetingCard}
              opponents={opponents}
              onConfirm={confirmTargeting}
              onCancel={cancelTargeting}
              dtrCards={targeting.actionType === 'rent' ? dtrCards(targeting.cardId) : []}
              onToggleDtr={toggleTargetingDtr}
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
                      audioManager.play(SOUND_NAMES.CARD_DISCARD);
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

        {/* Auto-action toast: informs the player when the game automates something. */}
        <AnimatePresence>
          {autoToast && (
            <motion.div
              key="auto-toast"
              className="auto-toast"
              initial={{ y: 20, opacity: 0, scale: 0.9 }}
              animate={{ y: 0, opacity: 1, scale: 1 }}
              exit={{ y: -10, opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.25, ease: 'easeOut' }}
            >
              {autoToast}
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
          {reactionBarOpen && (
            <div className="reaction-bar">
              {REACTION_EMOJIS.map(emoji => (
                <button key={emoji} className="reaction-btn" onClick={() => sendReaction(emoji)}>
                  {emoji}
                </button>
              ))}
            </div>
          )}

          {handVisible && (
            <Hand
              cards={sortedHand}
              selectedId={selectedCardId}
              extraSelectedIds={isDiscardPhase ? discardSelection : []}
              freshIds={freshIds}
              discardMode={isDiscardPhase}
              onCardClick={handleCardClick}
            />
          )}

          <div className="hand-bar">
            <div className="hand-bar-sort">
              {hand.length > 1 && handVisible && <HandSortControl value={handSort} onChange={setHandSort} />}
            </div>

            <div className="hand-bar-actions">
              {isMyTurn && turnPhase === 'draw' && (
                <button className="btn btn-primary btn-big" onClick={() => { audioManager.play(SOUND_NAMES.CARD_DRAW); haptic(15); socket.emit('game:draw'); }}>
                  Piocher {hand.length === 0 ? '5' : '2'} cartes
                </button>
              )}

              {isActionPhase && selectedCard && !targeting && (
                <QuickActions
                  card={selectedCard}
                  hand={hand.filter(c => c.id !== selectedCard.id)}
                  mySets={mySets}
                  actionsRemaining={gameState.actionsRemaining}
                  onPlay={(opts) => playCardSimple(selectedCard, opts)}
                  onStartTargeting={() => startTargeting(selectedCard)}
                  onWildRent={(color, dtrCardIds) => startRent(selectedCard, color, { dtrCardIds })}
                />
              )}

              {isActionPhase && !selectedCard && !targeting && (
                <span className="waiting-hint hide-mobile">Glisse une carte sur la table pour la jouer, ou dans ta main pour la ranger</span>
              )}

              {!isMyTurn && !pendingForMe && (
                <span className="waiting-hint">En attente de {currentPlayer?.name}…</span>
              )}
            </div>

            <div className="hand-bar-tools">
              <button className="btn-icon btn-icon-only" onClick={() => setShowLeaveConfirm(true)} title="Retour au menu" aria-label="Retour au menu">
                <span className="hide-mobile">Menu</span>
                <span className="show-mobile">&#9776;</span>
              </button>
              {isActionPhase && (
                <button className="btn btn-secondary btn-end-turn" onClick={() => {
                  if (hand.length > 7 && gameState.actionsRemaining > 0) {
                    setShowDiscardConfirm(true);
                  } else {
                    haptic(10);
                    audioManager.play(SOUND_NAMES.TURN_END);
                    socket.emit('game:end-turn');
                  }
                }}>
                  Fin du tour
                </button>
              )}
              <button className="btn-icon btn-icon-only" onClick={() => setHandVisible(v => !v)} title={handVisible ? 'Cacher la main' : 'Voir la main'} aria-label={handVisible ? 'Cacher la main' : `Afficher la main (${hand.length} cartes)`}>
                <span className="hide-mobile">{handVisible ? 'Cacher' : `Main (${hand.length})`}</span>
                <span className="show-mobile">{handVisible ? '&#8211;' : `+${hand.length}`}</span>
              </button>
              <button className={`btn-icon ${chatOpen ? 'active' : ''}`} onClick={() => setChatOpen(v => !v)} title="Chat" aria-label="Ouvrir le chat">
                &#128172;
              </button>
              <button className={`btn-icon ${reactionBarOpen ? 'active' : ''}`} onClick={() => setReactionBarOpen(v => !v)} title="Réactions" aria-label="Ouvrir les réactions">
                &#128293;
              </button>
            </div>
          </div>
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
                  haptic(10);
                  audioManager.play(SOUND_NAMES.TURN_END);
                  socket.emit('game:end-turn');
                }}>
                  Défausser quand même
                </button>
              </div>
            </div>
          </div>
        )}

        {confirmDiscardDrag && (
          <div className="modal-overlay" onClick={() => setConfirmDiscardDrag(null)}>
            <div className="modal" onClick={e => e.stopPropagation()}>
              <div className="modal-title">Défausser {displayName(confirmDiscardDrag)} ?</div>
              <p className="modal-sub">Cette action est irréversible.</p>
              <div className="modal-actions">
                <button className="btn btn-secondary" onClick={() => setConfirmDiscardDrag(null)}>Annuler</button>
                <button className="btn btn-danger" onClick={() => {
                  audioManager.play(SOUND_NAMES.CARD_DISCARD);
                  haptic(15);
                  socket.emit('game:discard', { cardIds: [confirmDiscardDrag.id] });
                  setConfirmDiscardDrag(null);
                  setSelectedCardId(null);
                }}>Défausser</button>
              </div>
            </div>
          </div>
        )}

        {showLeaveConfirm && (
          <div className="modal-overlay" onClick={() => setShowLeaveConfirm(false)}>
            <div className="modal" onClick={e => e.stopPropagation()}>
              <div className="modal-title">Quitter la partie ?</div>
              <p className="modal-sub">
                {currentRoom?.players.some(p => p.isBot)
                  ? 'La partie contre l\'IA sera terminée et tu reviendras au menu.'
                  : 'Tu seras marqué déconnecté et tu reviendras au menu.'}
              </p>
              <div className="modal-actions">
                <button className="btn btn-secondary" onClick={() => setShowLeaveConfirm(false)}>
                  Rester
                </button>
                <button
                  className="btn btn-danger"
                  onClick={() => {
                    setShowLeaveConfirm(false);
                    socket.emit('room:leave');
                  }}
                >
                  Quitter
                </button>
              </div>
            </div>
          </div>
        )}

        {colorPicker && (
          <ColorPicker
            options={colorPicker.options}
            label={colorPicker.label}
            onPick={colorPicker.resolve}
            onCancel={() => setColorPicker(null)}
          />
        )}

        <DragOverlay dropAnimation={null}>
          {dragged && !dragInHand ? (
            <div className={isMobile ? 'drag-ghost-mobile' : ''}>
              <CardGhost card={dragged.card} activeColor={dragged.fromColor} />
            </div>
          ) : null}
        </DragOverlay>
      </div>
    </DndContext>
  );
}
