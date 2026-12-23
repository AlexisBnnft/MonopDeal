import type { CSSProperties, ReactNode } from 'react';
import {
  COLOR_HEX, COLOR_NAMES, RENT_VALUES, SET_SIZE, PROPERTY_COLORS, displayName,
  type AnyCard, type ActionCard, type MoneyCard, type PropertyCard,
  type PropertyColor, type RentCard, type WildcardCard,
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

/** Disc color of each action card. */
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

export const RAINBOW = `conic-gradient(${PROPERTY_COLORS.map((c, i) => {
  const a = (360 / PROPERTY_COLORS.length) * i;
  const b = (360 / PROPERTY_COLORS.length) * (i + 1);
  return `${COLOR_HEX[c]} ${a}deg ${b}deg`;
}).join(', ')})`;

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

  // Accent color for the left spine — always visible even when cards overlap.
  const accent = card.type === 'property' ? COLOR_HEX[card.color]
    : card.type === 'money' ? (MONEY_TINT[card.value] ?? MONEY_TINT[1])
    : card.type === 'action' ? (ACTION_TINT[card.actionType] ?? '#c8102e')
    : card.type === 'rent' ? (card.colors === 'all' ? '#e0242b' : COLOR_HEX[card.colors[0]])
    : card.type === 'property_wildcard' ? (card.colors === 'all' ? '#e0242b' : COLOR_HEX[activeColor ?? card.colors[0]])
    : 'transparent';

  return (
    <div
      className={`mcard mcard-${size} mcard-${card.type.replace('_', '-')} ${rotated ? 'mcard-rotated' : ''} ${className}`}
      style={{ '--card-accent': accent } as CSSProperties}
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
      <div className="mcard-face">
        <div className="back-logo">
          <span className="back-logo-top">MONOPOLY</span>
          <span className="back-logo-deal">DEAL</span>
        </div>
      </div>
    </div>
  );
}

function ValueBadge({ value, corner = 'tl' }: { value: number; corner?: 'tl' | 'br' }) {
  return <span className={`mcard-value mcard-value-${corner}`}>{value}M</span>;
}

// ─── Money ───────────────────────────────────────────────────────────────────

function MoneyFace({ card }: { card: MoneyCard }) {
  const tint = MONEY_TINT[card.value] ?? MONEY_TINT[1];
  return (
    <div className="money-face" style={{ '--tint': tint } as CSSProperties}>
      <ValueBadge value={card.value} />
      <div className="money-oval">
        <span className="money-amount">{card.value}M</span>
      </div>
      <ValueBadge value={card.value} corner="br" />
    </div>
  );
}

// ─── Property ────────────────────────────────────────────────────────────────

function RentTable({ color, compact }: { color: PropertyColor; compact?: boolean }) {
  const rents = RENT_VALUES[color];
  const full = SET_SIZE[color];
  return (
    <div className={`rent-table ${compact ? 'rent-table-compact' : ''}`}>
      {!compact && <div className="rent-head">LOYER</div>}
      {rents.map((r, i) => (
        <div key={i} className={`rent-row ${i + 1 === full ? 'rent-row-full' : ''}`}>
          <span className="rent-count" style={{ '--c': COLOR_HEX[color] } as CSSProperties}>{i + 1}</span>
          {!compact && <span className="rent-dots" />}
          <span className="rent-amount">{r}M</span>
        </div>
      ))}
      {!compact && <div className="rent-foot">Set complet : {full} cartes</div>}
    </div>
  );
}

function ColorGlyph({ color }: { color: PropertyColor }) {
  if (color === 'railroad') {
    return (
      <svg className="prop-glyph" viewBox="0 0 24 24" aria-hidden>
        <path fill="currentColor" d="M12 2c-4 0-8 .5-8 4v9.5A3.5 3.5 0 0 0 7.5 19L6 20.5v.5h2l2-2h4l2 2h2v-.5L16.5 19a3.5 3.5 0 0 0 3.5-3.5V6c0-3.5-4-4-8-4zM7.5 17a1.5 1.5 0 1 1 0-3 1.5 1.5 0 0 1 0 3zm3.5-7H6V6h5v4zm2 0V6h5v4h-5zm3.5 7a1.5 1.5 0 1 1 0-3 1.5 1.5 0 0 1 0 3z" />
      </svg>
    );
  }
  if (color === 'utility') {
    return (
      <svg className="prop-glyph" viewBox="0 0 24 24" aria-hidden>
        <path fill="currentColor" d="M9 21h6v-1H9v1zm3-19a7 7 0 0 0-4 12.74V17a1 1 0 0 0 1 1h6a1 1 0 0 0 1-1v-2.26A7 7 0 0 0 12 2z" />
      </svg>
    );
  }
  return null;
}

function PropertyFace({ card }: { card: PropertyCard }) {
  return (
    <div className="prop-face">
      <div className="prop-band" style={{ background: COLOR_HEX[card.color], color: inkOn(card.color) }}>
        <ColorGlyph color={card.color} />
        <span className="prop-name">{displayName(card)}</span>
      </div>
      <ValueBadge value={card.value} />
      <RentTable color={card.color} />
    </div>
  );
}

// ─── Property wildcard ───────────────────────────────────────────────────────

function WildFace({ card }: { card: WildcardCard }) {
  if (card.colors === 'all') {
    return (
      <div className="wild-face wild-all" style={{ '--rainbow': RAINBOW_STRIPES } as CSSProperties}>
        <div className="wild-all-plate">
          <span className="wild-kicker">JOKER</span>
          <span className="wild-all-title">PROPRIÉTÉ</span>
          <span className="wild-all-sub">Toutes couleurs</span>
        </div>
        <p className="wild-all-desc">Sans valeur monétaire. Se déplace librement pendant ton tour.</p>
      </div>
    );
  }
  const [a, b] = card.colors;
  return (
    <div className="wild-face wild-duo">
      <WildHalf color={a} />
      <div className="wild-mid">JOKER PROPRIÉTÉ</div>
      <WildHalf color={b} flipped />
      <ValueBadge value={card.value} />
      <ValueBadge value={card.value} corner="br" />
    </div>
  );
}

function WildHalf({ color, flipped }: { color: PropertyColor; flipped?: boolean }) {
  return (
    <div className={`wild-half ${flipped ? 'wild-half-flipped' : ''}`}>
      <div className="wild-band" style={{ background: COLOR_HEX[color], color: inkOn(color) }}>
        {COLOR_NAMES[color]}
      </div>
      <RentTable color={color} compact />
    </div>
  );
}

// ─── Action ──────────────────────────────────────────────────────────────────

function HouseIcon({ hotel }: { hotel?: boolean }) {
  return hotel ? (
    <svg className="action-icon" viewBox="0 0 32 24" aria-hidden>
      <path fill="currentColor" d="M2 10 16 2l14 8v12H2z" />
      <path fill="#fff" d="M6 13h4v4H6zm8 0h4v4h-4zm8 0h4v4h-4z" />
    </svg>
  ) : (
    <svg className="action-icon" viewBox="0 0 24 24" aria-hidden>
      <path fill="currentColor" d="M12 2 2 11h3v10h14V11h3z" />
      <path fill="#fff" d="M10 14h4v7h-4z" />
    </svg>
  );
}

function ActionDisc({ background, title, kicker, children }: {
  background: string; title: string; kicker: string; children?: ReactNode;
}) {
  return (
    <div className="action-disc" style={{ background }}>
      <div className="action-disc-inner">
        <span className="action-kicker">{kicker}</span>
        {children}
        <span className="action-title">{title}</span>
      </div>
    </div>
  );
}

function ActionFace({ card }: { card: ActionCard }) {
  const tint = ACTION_TINT[card.actionType] ?? '#c8102e';
  const icon = card.actionType === 'house' ? <HouseIcon />
    : card.actionType === 'hotel' ? <HouseIcon hotel />
    : null;
  return (
    <div className="action-face" style={{ '--tint': tint } as CSSProperties}>
      <ValueBadge value={card.value} />
      <ActionDisc background={tint} title={displayName(card)} kicker="CARTE ACTION">
        {icon}
      </ActionDisc>
      <p className="action-desc">{card.description}</p>
    </div>
  );
}

// ─── Rent ────────────────────────────────────────────────────────────────────

function RentFace({ card }: { card: RentCard }) {
  const background = card.colors === 'all'
    ? RAINBOW
    : `linear-gradient(180deg, ${COLOR_HEX[card.colors[0]]} 0 50%, ${COLOR_HEX[card.colors[1]]} 50% 100%)`;
  const label = card.colors === 'all'
    ? 'Toutes couleurs'
    : `${COLOR_NAMES[card.colors[0]]} / ${COLOR_NAMES[card.colors[1]]}`;
  return (
    <div className="action-face rent-face">
      <ValueBadge value={card.value} />
      <div className="action-disc rent-disc" style={{ background }}>
        <div className="rent-core">LOYER</div>
      </div>
      <p className="action-desc"><strong>{label}</strong><br />{card.description}</p>
    </div>
  );
}
