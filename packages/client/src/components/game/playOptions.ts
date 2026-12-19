import {
  COLOR_NAMES, PROPERTY_COLORS, RENT_VALUES, SET_SIZE,
  type AnyCard, type PropertyColor, type PropertySet,
} from '@monopoly-deal/shared';

/** One color a card can be played on, as shown on buttons and drop panels. */
export interface ColorOption {
  color: PropertyColor;
  label: string;
  detail: string;
  disabled: boolean;
}

function propCount(set: PropertySet): number {
  return set.cards.filter(c => c.type === 'property' || c.type === 'property_wildcard').length;
}

/** Same set the server uses for rent: the first set of that color. */
function rentSet(color: PropertyColor, sets: PropertySet[]): PropertySet | undefined {
  return sets.find(s => s.color === color);
}

export function rentAmount(color: PropertyColor, sets: PropertySet[]): number {
  const set = rentSet(color, sets);
  if (!set) return 0;
  const n = propCount(set);
  if (n === 0) return 0;
  let rent = RENT_VALUES[color][Math.min(n, RENT_VALUES[color].length) - 1];
  if (set.hasHouse) rent += 3;
  if (set.hasHotel) rent += 4;
  return rent;
}

function cardColors(card: AnyCard): PropertyColor[] {
  if (card.type !== 'rent' && card.type !== 'property_wildcard') return [];
  return card.colors === 'all' ? [...PROPERTY_COLORS] : [...card.colors];
}

/** Colors a rent card can charge. Two-color rents always list both sides. */
export function rentOptions(card: AnyCard, sets: PropertySet[], multiplier = 1): ColorOption[] {
  const isWild = card.type === 'rent' && card.colors === 'all';
  return cardColors(card)
    .map(color => {
      const amount = rentAmount(color, sets);
      return {
        color,
        label: `Loyer ${COLOR_NAMES[color]}`,
        detail: amount > 0 ? `${amount * multiplier}M` : 'Aucune propriété',
        disabled: amount === 0,
      };
    })
    .filter(o => !isWild || !o.disabled)
    .sort((a, b) => Number(a.disabled) - Number(b.disabled));
}

/** Colors a property wildcard can go to; colors already owned come first. */
export function wildcardOptions(card: AnyCard, sets: PropertySet[], excludeColor?: PropertyColor): ColorOption[] {
  return cardColors(card)
    .filter(c => c !== excludeColor)
    .map(color => {
      const set = sets.find(s => s.color === color && !s.isComplete);
      const n = set ? propCount(set) : 0;
      const completes = n + 1 >= SET_SIZE[color];
      return {
        color,
        label: COLOR_NAMES[color],
        detail: completes ? 'Complète le set !' : `${n + 1}/${SET_SIZE[color]}`,
        disabled: false,
        owned: n > 0,
      };
    })
    .sort((a, b) => Number(b.owned) - Number(a.owned))
    .map(({ owned: _owned, ...o }) => o);
}

/** Complete sets that can receive a house or a hotel. */
export function buildingOptions(card: AnyCard, sets: PropertySet[]): ColorOption[] {
  if (card.type !== 'action' || (card.actionType !== 'house' && card.actionType !== 'hotel')) return [];
  const isHotel = card.actionType === 'hotel';
  return sets
    .filter(s => s.isComplete && s.color !== 'railroad' && s.color !== 'utility'
      && (isHotel ? s.hasHouse && !s.hasHotel : !s.hasHouse))
    .map(s => ({
      color: s.color,
      label: `${isHotel ? 'Hôtel' : 'Maison'} sur ${COLOR_NAMES[s.color]}`,
      detail: `+${isHotel ? 4 : 3}M de loyer`,
      disabled: false,
    }));
}
