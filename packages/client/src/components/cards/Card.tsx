import type { CSSProperties } from 'react';
import { FrenchCardFace } from './FrenchCardFace';
import {
  displayName,
  type AnyCard, type PropertyColor,
} from '@monopoly-deal/shared';

export type CardSize = 'xs' | 'sm' | 'md' | 'lg';

/** Property colors that need dark text on top of them. */
const LIGHT_COLORS = new Set<PropertyColor>(['light_blue', 'yellow', 'utility']);

export function inkOn(color: PropertyColor): string {
  return LIGHT_COLORS.has(color) ? '#1d1d1b' : '#ffffff';
}

/** Banknote tint per denomination, as on the printed money cards. */
export const MONEY_TINT: Record<number, string> = {
  1: '#f3e3a1',
  2: '#f4b9a6',
  3: '#c3e2a9',
  4: '#b1d9f1',
  5: '#cfb2e3',
  10: '#f7c264',
};

const CARD_BASE = `${import.meta.env.BASE_URL}cards/`;

/**
 * French property names (deck.ts) -> official English card scan file.
 * The Monopoly Deal deck uses the US board's cards; the French names are the
 * same properties at the same board positions. The action/rent/wildcard/money
 * files are named directly from the card's canonical type.
 */
const PROPERTY_IMAGES: Record<string, string> = {
  'Boulevard de Belleville': 'prop-mediterraneanavenue',
  'Rue Lecourbe': 'prop-balticavenue',
  'Rue de la Paix': 'prop-boardwalk',
  'Avenue des Champs-Elysees': 'prop-parkplace',
  'Avenue de Breteuil': 'prop-pacificavenue',
  'Avenue Foch': 'prop-northcarolinaavenue',
  'Boulevard des Capucines': 'prop-pennsylvaniaavenue',
  'Rue de Vaugirard': 'prop-orientalavenue',
  'Rue de Courcelles': 'prop-vermontavenue',
  'Avenue de la Republique': 'prop-connecticutavenue',
  'Boulevard Saint-Michel': 'prop-stjamesplace',
  'Place Pigalle': 'prop-tennesseeavenue',
  'Boulevard de la Madeleine': 'prop-newyorkavenue',
  'Boulevard de la Villette': 'prop-stcharlesplace',
  'Avenue de Neuilly': 'prop-statesavenue',
  'Rue de Paradis': 'prop-virginiaavenue',
  'Gare Montparnasse': 'prop-readingrailroad',
  'Gare de Lyon': 'prop-pennsylvaniarailroad',
  'Gare du Nord': 'prop-bandorailroad',
  'Gare Saint-Lazare': 'prop-shortline',
  'Avenue Henri-Martin': 'prop-kentuckyavenue',
  'Boulevard Malesherbes': 'prop-indianaavenue',
  'Avenue Mozart': 'prop-illinoisavenue',
  'Rue La Fayette': 'prop-atlanticavenue',
  'Avenue Matignon': 'prop-ventnoravenue',
  'Place de la Bourse': 'prop-marvingardens',
  "Compagnie d'Electricite": 'prop-electriccompany',
  'Compagnie des Eaux': 'prop-waterworks',
};

function colorsKey(colors: [PropertyColor, PropertyColor] | 'all'): string {
  return colors === 'all' ? 'all' : colors.join('-');
}

function cardImage(card: AnyCard): string {
  let key: string;
  switch (card.type) {
    case 'money':
      key = `money-${card.value}`;
      break;
    case 'property':
      key = PROPERTY_IMAGES[card.name] ?? 'back';
      break;
    case 'action':
      key = `action-${card.actionType}`;
      break;
    case 'rent':
      key = `rent-${colorsKey(card.colors)}`;
      break;
    case 'property_wildcard':
      key = `wild-${colorsKey(card.colors)}`;
      break;
  }
  return `${CARD_BASE}${key}.webp`;
}

interface CardProps {
  card: AnyCard;
  size?: CardSize;
  className?: string;
  /** For two-color wildcards placed on the table: color that should read upright. */
  activeColor?: PropertyColor;
  title?: string;
}

export function Card({ card, size = 'md', className = '', activeColor, title }: CardProps) {
  const rotated = card.type === 'property_wildcard' && card.colors !== 'all'
    && activeColor !== undefined && activeColor === card.colors[1];

  return (
    <div
      className={`mcard mcard-${size} mcard-${card.type.replace('_', '-')} ${rotated ? 'mcard-rotated' : ''} ${className}`}
      title={title ?? `${displayName(card)} — ${card.description}`}
      data-card-id={card.id}
    >
      <div className="mcard-face">
        <FrenchCardFace card={card} src={cardImage(card)} />
      </div>
    </div>
  );
}

export function CardBack({ size = 'md', className = '', style }: { size?: CardSize; className?: string; style?: CSSProperties }) {
  return (
    <div className={`mcard mcard-${size} mcard-back ${className}`} style={style} aria-hidden>
      <div className="mcard-face">
        <img className="mcard-img" src={`${CARD_BASE}back.webp`} alt="" draggable={false} />
      </div>
    </div>
  );
}
