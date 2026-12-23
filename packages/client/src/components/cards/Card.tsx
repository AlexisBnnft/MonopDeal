import type { CSSProperties } from 'react';
import {
  COLOR_HEX, COLOR_NAMES, RENT_VALUES, SET_SIZE, PROPERTY_COLORS, displayName,
  type AnyCard, type ActionCard, type ActionType, type MoneyCard, type PropertyCard,
  type PropertyColor, type RentCard, type WildcardCard,
} from '@monopoly-deal/shared';

export type CardSize = 'xs' | 'sm' | 'md' | 'lg';

/** Property colors that need dark text on top of them. */
const LIGHT_COLORS = new Set<PropertyColor>(['light_blue', 'yellow', 'utility']);

export function inkOn(color: PropertyColor): string {
  return LIGHT_COLORS.has(color) ? '#1d1d1b' : '#ffffff';
}

/** Tint per denomination. */
export const MONEY_TINT: Record<number, string> = {
  1: '#f3e3a1',
  2: '#f4b9a6',
  3: '#c3e2a9',
  4: '#b1d9f1',
  5: '#cfb2e3',
  10: '#f7c264',
};

/** Background color of each action card. */
export const ACTION_TINT: Record<string, string> = {
  pass_go: '#2f9e5b',
  deal_breaker: '#5b3a8e',
  just_say_no: '#1f6fb5',
  sly_deal: '#c8102e',
  forced_deal: '#e07a12',
  debt_collector: '#0e8a8a',
  its_my_birthday: '#d6398f',
  house: '#1e9b52',
  hotel: '#c8102e',
  double_the_rent: '#e8a317',
};

const RAINBOW_STRIPES = `linear-gradient(90deg, ${PROPERTY_COLORS.map((c, i) => {
  const a = (100 / PROPERTY_COLORS.length) * i;
  const b = (100 / PROPERTY_COLORS.length) * (i + 1);
  return `${COLOR_HEX[c]} ${a}% ${b}%`;
}).join(', ')})`;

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
        {card.type === 'money' && <MoneyFace card={card} />}
        {card.type === 'property' && <PropertyFace card={card} />}
        {card.type === 'property_wildcard' && <WildFace card={card} />}
        {card.type === 'action' && <ActionFace card={card} />}
        {card.type === 'rent' && <RentFace card={card} />}
      </div>
    </div>
  );
}

export function CardBack({ size = 'md', className = '', style }: { size?: CardSize; className?: string; style?: CSSProperties }) {
  return (
    <div className={`mcard mcard-${size} mcard-back ${className}`} style={style} aria-hidden>
      <div className="mcard-face"><span className="back-gem" /></div>
    </div>
  );
}

// ─── Shared pieces ───────────────────────────────────────────────────────────
// Reading rule: in the hand only the left edge of a card shows, and in a set only
// its top ~3em. So value + color always sit in the top-left corner, and the one
// thing you need to know is the biggest element on the card.

const vars = (v: Record<string, string>) => v as CSSProperties;

/** Bank value, always in the same corner on every card. */
function ValueTag({ value }: { value: number }) {
  return <span className="mcard-value">{value}M</span>;
}

const COLOR_LABELS: Record<PropertyColor, string> = { ...COLOR_NAMES, blue: 'Bleu foncé', utility: 'Services' };

const ACCENTS: [string, string][] = [
  ['Elysees', 'Élysées'], ['Electricite', 'Électricité'], ['Republique', 'République'],
];

/** "Boulevard de la Madeleine" → small "Boulevard de la", big "Madeleine". */
function splitStreet(raw: string): [string, string] {
  const name = ACCENTS.reduce((n, [from, to]) => n.replace(from, to), raw);
  const m = name.match(/^((?:Boulevard|Rue|Avenue|Place|Gare|Compagnie)(?: de la| des| de| du)?(?: d')?) ?(.+)$/);
  return m ? [m[1], m[2]] : ['', name];
}

// ─── Money ───────────────────────────────────────────────────────────────────

function MoneyFace({ card }: { card: MoneyCard }) {
  return (
    <div className="face money-face" style={vars({ '--c': MONEY_TINT[card.value] ?? MONEY_TINT[1] })}>
      <ValueTag value={card.value} />
      <span className="money-amount">{card.value}<small>M</small></span>
    </div>
  );
}

// ─── Property ────────────────────────────────────────────────────────────────

function PropertyFace({ card }: { card: PropertyCard }) {
  const rents = RENT_VALUES[card.color];
  const [kind, name] = splitStreet(displayName(card));
  return (
    <div className="face prop-face" style={vars({ '--c': COLOR_HEX[card.color], '--on-c': inkOn(card.color) })}>
      <div className="face-head">
        <ValueTag value={card.value} />
        <span className={`prop-name ${name.length > 10 ? 'prop-name-long' : ''}`}>
          {kind && <small>{kind}</small>}{name}
        </span>
      </div>
      <div className="face-panel rent-steps">
        {rents.map((rent, i) => {
          const full = i + 1 === SET_SIZE[card.color];
          return (
            <div key={i} className={`rent-step ${full ? 'rent-step-full' : ''}`}>
              <span className="rent-step-count">{i + 1}</span>
              <span className="rent-step-bar" style={{ width: `${48 + (52 * (i + 1)) / rents.length}%` }}>
                {full && <em>SET</em>}{rent}M
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ─── Property wildcard ───────────────────────────────────────────────────────

function WildFace({ card }: { card: WildcardCard }) {
  if (card.colors === 'all') {
    return (
      <div className="face wild-all" style={vars({ '--rainbow': RAINBOW_STRIPES })}>
        <ValueTag value={card.value} />
        <div className="face-panel wild-all-panel">
          <strong>Joker</strong>
          <span>Toutes les couleurs</span>
        </div>
      </div>
    );
  }
  return (
    <div className="face wild-duo">
      <WildHalf color={card.colors[0]} value={card.value} />
      <WildHalf color={card.colors[1]} value={card.value} flipped />
    </div>
  );
}

function WildHalf({ color, value, flipped }: { color: PropertyColor; value: number; flipped?: boolean }) {
  return (
    <div
      className={`wild-half ${flipped ? 'wild-half-flipped' : ''}`}
      style={vars({ '--c': COLOR_HEX[color], '--on-c': inkOn(color) })}
    >
      <div className="face-head">
        <ValueTag value={value} />
        <span className="prop-name prop-name-long"><small>Joker</small>{COLOR_LABELS[color]}</span>
      </div>
      <div className="wild-rents">
        {RENT_VALUES[color].map((rent, i) => <span key={i}>{rent}</span>)}
      </div>
    </div>
  );
}

// ─── Action ──────────────────────────────────────────────────────────────────

const stroke = { fill: 'none', stroke: 'currentColor', strokeWidth: 2.4, strokeLinecap: 'round', strokeLinejoin: 'round' } as const;

const ICONS = {
  stealSet: <><rect x="2" y="9" width="7" height="11" rx="1.4" /><rect x="6" y="6.5" width="7" height="11" rx="1.4" /><path {...stroke} d="M15.5 12h6m-2.6-3 3 3-3 3" /></>,
  stealOne: <><rect x="3" y="6" width="8" height="12" rx="1.5" /><path {...stroke} d="M14 12h7m-3-3.4 3.4 3.4-3.4 3.4" /></>,
  swap: <path {...stroke} strokeWidth={2.8} d="M3 8.5h16m-4-4 4 4-4 4M21 16H5m4-4-4 4 4 4" />,
  stop: <><circle {...stroke} strokeWidth={3} cx="12" cy="12" r="8.6" /><path {...stroke} strokeWidth={3} d="m6 6 12 12" /></>,
  house: <path d="M12 3 2.5 11.5H5V21h5v-6h4v6h5v-9.5h2.5z" />,
  hotel: <path fillRule="evenodd" d="M4 3h16v18h-6v-4h-4v4H4zm3 3v2.4h2.6V6zm3.7 0v2.4h2.6V6zm3.7 0v2.4H17V6zM7 11v2.4h2.6V11zm3.7 0v2.4h2.6V11zm3.7 0v2.4H17V11z" />,
};

/** What each action card shows: a hero (number or icon) and its effect in a few words. */
const ACTION_UI: Record<ActionType, { title: string; hero?: string; icon?: keyof typeof ICONS; effect: string }> = {
  pass_go:         { title: 'Case Départ', hero: '+2', effect: 'Pioche 2 cartes' },
  deal_breaker:    { title: 'Rupture de transaction', icon: 'stealSet', effect: 'Vole 1 set complet' },
  just_say_no:     { title: 'Non !', icon: 'stop', effect: 'Annule une action contre toi' },
  sly_deal:        { title: 'Vol de propriété', icon: 'stealOne', effect: 'Vole 1 propriété hors set complet' },
  forced_deal:     { title: 'Marché forcé', icon: 'swap', effect: 'Échange 1 propriété hors set complet' },
  debt_collector:  { title: 'Collecteur de dette', hero: '5M', effect: '1 joueur te paie 5M' },
  its_my_birthday: { title: 'Anniversaire', hero: '2M', effect: 'Chaque joueur te donne 2M' },
  house:           { title: 'Maison', icon: 'house', effect: '+3M de loyer sur un set complet' },
  hotel:           { title: 'Hôtel', icon: 'hotel', effect: '+4M de loyer, après une maison' },
  double_the_rent: { title: 'Loyer double', hero: '×2', effect: 'À jouer avec une carte Loyer' },
};

function ActionFace({ card }: { card: ActionCard }) {
  const ui = ACTION_UI[card.actionType];
  return (
    <div className="face action-face" style={vars({ '--c': ACTION_TINT[card.actionType] ?? '#444' })}>
      <div className="face-head">
        <ValueTag value={card.value} />
        <span className="action-title">{ui.title}</span>
      </div>
      <div className="action-hero">
        {ui.icon ? <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden>{ICONS[ui.icon]}</svg> : ui.hero}
      </div>
      <p className="face-panel action-effect">{ui.effect}</p>
    </div>
  );
}

// ─── Rent ────────────────────────────────────────────────────────────────────

function RentFace({ card }: { card: RentCard }) {
  const all = card.colors === 'all';
  return (
    <div className="face rent-face">
      <div className="face-head">
        <ValueTag value={card.value} />
        <span className="rent-title">Loyer</span>
      </div>
      {card.colors === 'all'
        ? <div className="rent-block rent-block-all" style={{ background: RAINBOW_STRIPES }}><span>Une couleur au choix</span></div>
        : card.colors.map((c) => (
          <div key={c} className="rent-block" style={{ background: COLOR_HEX[c], color: inkOn(c) }}>{COLOR_LABELS[c]}</div>
        ))}
      <p className="face-panel action-effect">{all ? '1 joueur paie' : 'Tout le monde paie'}</p>
    </div>
  );
}
