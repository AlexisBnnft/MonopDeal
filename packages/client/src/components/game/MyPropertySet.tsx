import { useDroppable } from '@dnd-kit/core';
import type { AnyCard, PropertyColor, PropertySet } from '@monopoly-deal/shared';
import { PropertySetCard } from '../PropertySetCard.tsx';
import type { TargetingState } from '../types.ts';

/** One of my property sets, with targeting and wildcard interactions.
 *  While a wildcard is dragged from the table, valid target sets highlight
 *  and accept the drop directly (no color overlay). */
export function MyPropertySet({ set, targeting, canRearrange, wildcardDrag, onClickSet, onClickCard, onWildcardClick, mySets }: {
  set: PropertySet;
  targeting: TargetingState | null;
  canRearrange: boolean;
  /** The wildcard currently dragged from the table, if any. */
  wildcardDrag?: { card: AnyCard; fromColor?: PropertyColor } | null;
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

  const dndId = `pset-${set.id}`;
  const { setNodeRef: setDropRef, isOver } = useDroppable({
    id: dndId,
    data: { source: 'set', color: set.color, setId: set.id },
  });

  /** True while a table wildcard drag can drop on this set (pulsing highlight). */
  const isWildcardTarget = (() => {
    if (!wildcardDrag || !canRearrange) return false;
    if (set.color === wildcardDrag.fromColor) return false;
    const card = wildcardDrag.card;
    if (card.type !== 'property_wildcard') return false;
    return card.colors === 'all' || card.colors.includes(set.color);
  })();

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
      <div
        ref={setDropRef}
        className={`my-pset-body ${isOver ? (isWildcardTarget ? 'my-pset-wild-over' : 'my-pset-over') : ''} ${isWildcardTarget && !isOver ? 'my-pset-wild-target' : ''}`}
      >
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
    </div>
  );
}
