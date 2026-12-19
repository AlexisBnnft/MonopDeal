import { useState } from 'react';
import {
  COLOR_HEX, COLOR_NAMES, PROPERTY_COLORS, displayName,
  type AnyCard, type PropertyColor, type RentCard,
} from '@monopoly-deal/shared';
import { inkOn } from '../cards/Card.tsx';

type PlayOpts = Record<string, unknown>;

export function wildcardColors(card: AnyCard): PropertyColor[] {
  if (card.type !== 'property_wildcard') return [];
  return card.colors === 'all' ? [...PROPERTY_COLORS] : [...card.colors];
}

export function ColorButton({ color, onClick }: { color: PropertyColor; onClick: () => void }) {
  return (
    <button
      className="btn btn-color"
      style={{ background: COLOR_HEX[color], color: inkOn(color) }}
      onClick={onClick}
    >
      {COLOR_NAMES[color]}
    </button>
  );
}

/** Context actions for the selected card in hand (click-based play). */
export function QuickActions({ card, hand, actionsRemaining, onPlay, onStartTargeting }: {
  card: AnyCard;
  hand: AnyCard[];
  actionsRemaining: number;
  onPlay: (opts: PlayOpts) => void;
  onStartTargeting: (dtrCardIds?: string[]) => void;
}) {
  const canBank = card.type !== 'property' && card.type !== 'property_wildcard';

  return (
    <div className="card-actions">
      {canBank && (
        <button className="btn btn-bank" onClick={() => onPlay({ asMoney: true })}>
          Banquer ({card.value}M)
        </button>
      )}

      {card.type === 'property' && (
        <button className="btn btn-primary" onClick={() => onPlay({})}>
          Poser {displayName(card)}
        </button>
      )}

      {card.type === 'property_wildcard' && (
        <div className="action-group">
          <span className="action-group-label">Poser en</span>
          {wildcardColors(card).map(c => (
            <ColorButton key={c} color={c} onClick={() => onPlay({ color: c })} />
          ))}
        </div>
      )}

      {card.type === 'action' && card.actionType === 'pass_go' && (
        <button className="btn btn-primary" onClick={() => onPlay({})}>Jouer (piocher 2)</button>
      )}

      {card.type === 'action' && card.actionType === 'its_my_birthday' && (
        <button className="btn btn-primary" onClick={() => onPlay({})}>C'est mon anniversaire !</button>
      )}

      {card.type === 'action' && card.actionType === 'just_say_no' && (
        <span className="hint">Se joue uniquement en réaction</span>
      )}

      {card.type === 'action' && card.actionType === 'double_the_rent' && (
        <span className="hint">Se joue avec une carte Loyer</span>
      )}

      {card.type === 'action' && ['debt_collector', 'deal_breaker', 'sly_deal', 'forced_deal', 'house', 'hotel'].includes(card.actionType) && (
        <button className="btn btn-primary" onClick={() => onStartTargeting()}>
          {card.actionType === 'debt_collector' ? 'Choisir la cible' :
           card.actionType === 'deal_breaker' ? 'Choisir le set à voler' :
           card.actionType === 'sly_deal' ? 'Choisir la propriété' :
           card.actionType === 'forced_deal' ? 'Échanger' :
           card.actionType === 'house' ? 'Placer la maison' : 'Placer l\'hôtel'}
        </button>
      )}

      {card.type === 'rent' && (
        <RentQuickAction card={card} hand={hand} actionsRemaining={actionsRemaining} onStartTargeting={onStartTargeting} />
      )}
    </div>
  );
}

function RentQuickAction({ card, hand, actionsRemaining, onStartTargeting }: {
  card: RentCard;
  hand: AnyCard[];
  actionsRemaining: number;
  onStartTargeting: (dtrCardIds?: string[]) => void;
}) {
  const [selectedDtr, setSelectedDtr] = useState<string[]>([]);

  const dtrCards = hand.filter(c =>
    c.id !== card.id && c.type === 'action' && c.actionType === 'double_the_rent'
  );
  const maxDtr = Math.min(dtrCards.length, actionsRemaining - 1);

  return (
    <>
      <button className="btn btn-primary" onClick={() => onStartTargeting(selectedDtr)}>
        Réclamer le loyer{selectedDtr.length > 0 ? ` (x${2 ** selectedDtr.length})` : ''}
      </button>
      {maxDtr > 0 && (
        <div className="dtr-options">
          {dtrCards.slice(0, maxDtr).map(c => (
            <label key={c.id} className={`dtr-option ${selectedDtr.includes(c.id) ? 'selected' : ''}`}>
              <input
                type="checkbox"
                checked={selectedDtr.includes(c.id)}
                onChange={(e) => {
                  if (e.target.checked) setSelectedDtr([...selectedDtr, c.id]);
                  else setSelectedDtr(selectedDtr.filter(id => id !== c.id));
                }}
              />
              Loyer Double (x2)
            </label>
          ))}
        </div>
      )}
    </>
  );
}
