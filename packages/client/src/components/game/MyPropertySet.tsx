import { useState } from 'react';
import type { AnyCard, PropertyColor, PropertySet } from '@monopoly-deal/shared';
import { socket } from '../../socket/index.ts';
import { PropertySetCard } from '../PropertySetCard.tsx';
import type { TargetingState } from '../types.ts';
import { ColorButton, wildcardColors } from './QuickActions.tsx';

/** One of my property sets, with targeting and wildcard re-coloring. */
export function MyPropertySet({ set, targeting, isMyTurn, onClickSet, onClickCard, mySets }: {
  set: PropertySet;
  targeting: TargetingState | null;
  isMyTurn: boolean;
  onClickSet: (color: PropertyColor) => void;
  onClickCard: (cardId: string) => void;
  mySets: PropertySet[];
}) {
  const step = targeting?.steps[targeting.currentStep];
  const isRentColorTarget = step?.type === 'select_rent_color';
  const isMyCardTarget = step?.type === 'select_my_card';
  const buildable = set.color !== 'railroad' && set.color !== 'utility';

  const targetable =
    (isRentColorTarget && (
      targeting?.actionType === 'house' ? set.isComplete && !set.hasHouse && buildable :
      targeting?.actionType === 'hotel' ? set.isComplete && set.hasHouse && !set.hasHotel && buildable :
      targeting?.actionType === 'rent'
    )) ||
    (isMyCardTarget && !set.isComplete && set.cards.length > 0) ||
    false;

  const selectableCardIds = isMyCardTarget
    ? new Set(
        mySets.filter(s => !s.isComplete)
          .flatMap(s => s.cards.filter(c => c.type === 'property' || c.type === 'property_wildcard').map(c => c.id))
      )
    : undefined;

  const wildcards = set.cards.filter(c => c.type === 'property_wildcard');

  return (
    <div className="my-pset">
      <PropertySetCard
        set={set}
        targetable={targetable}
        dimmed={!!targeting && !targetable && (isRentColorTarget || isMyCardTarget)}
        onClickSet={onClickSet}
        onClickCard={onClickCard}
        selectableCardIds={selectableCardIds}
      />
      {isMyTurn && wildcards.length > 0 && (
        <div className="my-pset-tools">
          {wildcards.map(wc => <RearrangeButton key={wc.id} card={wc} currentColor={set.color} />)}
        </div>
      )}
    </div>
  );
}

function RearrangeButton({ card, currentColor }: { card: AnyCard; currentColor: PropertyColor }) {
  const [open, setOpen] = useState(false);
  const otherColors = wildcardColors(card).filter(c => c !== currentColor);
  if (otherColors.length === 0) return null;

  return (
    <span className="rearrange-wrap">
      <button
        className="btn-rearrange"
        title="Déplacer ce joker vers une autre couleur"
        onClick={(e) => { e.stopPropagation(); setOpen(!open); }}
      >
        &#8644; Joker
      </button>
      {open && (
        <div className="rearrange-menu" onClick={e => e.stopPropagation()}>
          {otherColors.map(c => (
            <ColorButton
              key={c}
              color={c}
              onClick={() => {
                socket.emit('game:rearrange', { cardId: card.id, toColor: c });
                setOpen(false);
              }}
            />
          ))}
        </div>
      )}
    </span>
  );
}
