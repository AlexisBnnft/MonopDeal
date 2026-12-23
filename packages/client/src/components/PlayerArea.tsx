import { useState } from 'react';
import { useDroppable } from '@dnd-kit/core';
import { AnimatePresence } from 'framer-motion';
import { COLOR_HEX, SET_SIZE, type Player, type PropertyColor, type PendingAction } from '@monopoly-deal/shared';
import { PropertySetCard } from './PropertySetCard.tsx';
import { BankPile } from './BankPile.tsx';
import { BankChips } from './BankChips.tsx';
import { CardBack } from './cards/Card.tsx';
import type { TargetingState } from './types.ts';

interface Props {
  player: Player;
  isMe: boolean;
  isActive: boolean;
  targeting: TargetingState | null;
  pendingAction: PendingAction | null;
  onClickPlayer?: () => void;
  onClickCard?: (cardId: string) => void;
  onClickSet?: (color: PropertyColor) => void;
}

export function PlayerArea({
  player, isMe, isActive, targeting, pendingAction,
  onClickPlayer, onClickCard, onClickSet,
}: Props) {
  const [collapsed, setCollapsed] = useState(false);

  const { setNodeRef, isOver } = useDroppable({
    id: isMe ? 'my-area' : `opponent-${player.id}`,
    data: { playerId: player.id, isMe },
  });

  const step = targeting?.steps[targeting.currentStep];
  const isPlayerTargetable = targeting && !isMe && step?.type === 'select_player';
  const isPlayerHighlighted = targeting?.selectedPlayerId === player.id;

  const isSetTargetable = targeting && !isMe &&
    targeting.selectedPlayerId === player.id && step?.type === 'select_complete_set';

  const isCardTargetable = targeting && !isMe &&
    targeting.selectedPlayerId === player.id && step?.type === 'select_incomplete_card';

  const isMyCardTargetable = targeting && isMe && step?.type === 'select_my_card';

  const selectableCardIds = new Set<string>();
  if (isCardTargetable || isMyCardTargetable) {
    player.propertySets
      .filter(s => !s.isComplete)
      .forEach(s => s.cards
        .filter(c => c.type === 'property' || c.type === 'property_wildcard')
        .forEach(c => selectableCardIds.add(c.id)));
  }

  const completeSets = player.propertySets.filter(s => s.isComplete).length;
  // The server sends bank: [] for opponents (confidentiality) and fills
  // bankTotal/bankCount instead. Fall back to the local cards if not populated yet.
  const bankTotal = player.bankTotal ?? player.bank.reduce((s, c) => s + c.value, 0);
  const bankCount = player.bankCount ?? player.bank.length;
  const isDealBreakerTargeting = targeting?.actionType === 'deal_breaker';

  const isActionSource = pendingAction?.sourcePlayerId === player.id;
  const mustRespond = pendingAction
    && pendingAction.targetPlayerIds.includes(player.id)
    && !pendingAction.respondedPlayerIds.includes(player.id);

  const areaClasses = [
    'seat',
    isMe ? 'seat-me' : 'seat-opponent',
    isActive ? 'seat-active' : '',
    isPlayerTargetable ? 'seat-targetable' : '',
    isPlayerHighlighted ? 'seat-targeted' : '',
    isOver ? 'seat-drop-over' : '',
    !player.connected ? 'seat-disconnected' : '',
    collapsed && !isMe ? 'seat-collapsed' : '',
    isActionSource ? 'seat-action-source' : '',
    mustRespond ? 'seat-must-respond' : '',
  ].filter(Boolean).join(' ');

  return (
    <div
      ref={setNodeRef}
      className={areaClasses}
      data-seat={player.id}
      onClick={() => {
        if (isPlayerTargetable) onClickPlayer?.();
      }}
    >
      <div className="seat-head">
        <div className="seat-avatar">{player.name.slice(0, 1).toUpperCase()}</div>
        <div className="seat-id">
          <strong className="seat-name">{player.name}</strong>
          <div className="seat-badges">
            {isActive && <span className="badge badge-turn">Son tour</span>}
            {!player.connected && <span className="badge badge-dc">Déconnecté</span>}
            {isActionSource && <span className="badge badge-action">Action</span>}
            {mustRespond && <span className="badge badge-respond">Doit répondre</span>}
          </div>
        </div>
        <SetPips complete={completeSets} />
        {!isMe && (
          <button
            className="seat-collapse-btn"
            onClick={(e) => { e.stopPropagation(); setCollapsed(v => !v); }}
            title={collapsed ? 'Développer' : 'Réduire'}
            aria-label={collapsed ? 'Développer les détails du joueur' : 'Réduire les détails du joueur'}
            aria-expanded={!collapsed}
          >
            {collapsed ? '+' : '−'}
          </button>
        )}
      </div>

      {collapsed && !isMe ? (
        <div className="seat-summary">
          <span className="seat-summary-stat">{player.handCount} en main</span>
          <span className="seat-summary-stat">{bankTotal}M ({bankCount} carte{bankCount > 1 ? 's' : ''})</span>
          {player.propertySets.map((s) => {
            const propCount = s.cards.filter(c => c.type === 'property' || c.type === 'property_wildcard').length;
            return (
              <span key={s.id} className="seat-summary-pill" style={{ background: COLOR_HEX[s.color] }}>
                {propCount}/{SET_SIZE[s.color]}
              </span>
            );
          })}
        </div>
      ) : (
        <div className="seat-body">
          <div className="seat-stash">
            <HandBacks count={player.handCount} />
            {isMe ? (
              <BankPile cards={player.bank} size="xs" emptyLabel="Vide" />
            ) : (
              // Opponents: compact value chips instead of full cards.
              <div className="bank-pile bank-pile-xs">
                <div className="bank-pile-head">
                  <span className="bank-pile-label">Banque</span>
                  <span className="bank-pile-total">{bankTotal}M</span>
                </div>
                <BankChips cards={player.bank} />
              </div>
            )}
          </div>
          <div className="seat-props">
            <AnimatePresence>
              {player.propertySets.map((set) => (
                <PropertySetCard
                  key={set.id}
                  set={set}
                  compact
                  targetable={
                    (isSetTargetable && (set.isComplete || isDealBreakerTargeting)) ||
                    (isCardTargetable && !set.isComplete && set.cards.length > 0) ||
                    false
                  }
                  highlighted={targeting?.selectedColor === set.color && (isSetTargetable || false)}
                  dimmed={
                    (isSetTargetable && !set.isComplete && !isDealBreakerTargeting) ||
                    (isCardTargetable && set.isComplete) ||
                    false
                  }
                  onClickSet={onClickSet}
                  onClickCard={onClickCard}
                  selectableCardIds={selectableCardIds}
                />
              ))}
            </AnimatePresence>
            {player.propertySets.length === 0 && (
              <div className="seat-empty">Aucune propriété</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export function SetPips({ complete }: { complete: number }) {
  return (
    <div className="set-pips" title={`${complete}/3 sets complets`}>
      {[0, 1, 2].map(i => (
        <span key={i} className={`set-pip ${i < complete ? 'set-pip-on' : ''}`} />
      ))}
    </div>
  );
}

function HandBacks({ count }: { count: number }) {
  const shown = Math.min(count, 5);
  return (
    <div className="hand-backs" title={`${count} cartes en main`}>
      <div className="hand-backs-fan">
        {Array.from({ length: shown }, (_, i) => (
          <CardBack
            key={i}
            size="xs"
            style={{ transform: `rotate(${(i - (shown - 1) / 2) * 7}deg)` }}
          />
        ))}
        {count === 0 && <div className="card-slot card-slot-xs" />}
      </div>
      <span className="hand-backs-count">{count}</span>
    </div>
  );
}
