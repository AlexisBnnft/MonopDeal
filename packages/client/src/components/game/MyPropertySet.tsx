import type { AnyCard, PropertyColor, PropertySet } from '@monopoly-deal/shared';
import { PropertySetCard } from '../PropertySetCard.tsx';
import type { TargetingState } from '../types.ts';

/** One of my property sets, with targeting and wildcard interactions. */
export function MyPropertySet({ set, targeting, canRearrange, onClickSet, onClickCard, onWildcardClick, mySets }: {
  set: PropertySet;
  targeting: TargetingState | null;
  canRearrange: boolean;
  onClickSet: (color: PropertyColor) => void;
  onClickCard: (cardId: string) => void;
  onWildcardClick: (card: AnyCard, setColor: PropertyColor) => void;
  mySets: PropertySet[];
}) {
  const step = targeting?.steps[targeting.currentStep];
  const isRentColorTarget = step?.type === 'select_rent_color';
  const isMyCardTarget = step?.type === 'select_my_card';
  const buildable = set.color !== 'railroad' && set.color !== 'utility';
  const hasProperties = set.cards.some(c => c.type === 'property' || c.type === 'property_wildcard');

  const targetable =
    (isRentColorTarget && (
      targeting?.actionType === 'house' ? set.isComplete && !set.hasHouse && buildable :
      targeting?.actionType === 'hotel' ? set.isComplete && set.hasHouse && !set.hasHotel && buildable :
      targeting?.actionType === 'rent' && hasProperties
    )) ||
    (isMyCardTarget && !set.isComplete && set.cards.length > 0) ||
    false;

  const selectableCardIds = isMyCardTarget
    ? new Set(
        mySets.filter(s => !s.isComplete)
          .flatMap(s => s.cards.filter(c => c.type === 'property' || c.type === 'property_wildcard').map(c => c.id))
      )
    : undefined;

  return (
    <div className="my-pset">
      <PropertySetCard
        set={set}
        targetable={targetable}
        dimmed={!!targeting && !targetable && (isRentColorTarget || isMyCardTarget)}
        onClickSet={onClickSet}
        onClickCard={onClickCard}
        selectableCardIds={selectableCardIds}
        wildcardsInteractive={canRearrange && !targeting}
        onWildcardClick={onWildcardClick}
      />
    </div>
  );
}
