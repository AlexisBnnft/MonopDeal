import { useState } from 'react';
import {
  COLOR_HEX, displayName,
  type AnyCard, type PropertyColor, type PropertySet, type RentCard,
} from '@monopoly-deal/shared';
import { inkOn } from '../cards/Card.tsx';
import { buildingOptions, rentOptions, wildcardOptions, type ColorOption } from './playOptions.ts';

type PlayOpts = Record<string, unknown>;

export function OptionButton({ option, onClick }: { option: ColorOption; onClick: () => void }) {
  return (
    <button
      className="btn btn-color"
      style={{ background: COLOR_HEX[option.color], color: inkOn(option.color) }}
      disabled={option.disabled}
      onClick={onClick}
      title={option.disabled ? option.detail : undefined}
    >
      {option.label}
      <span className="btn-color-detail">{option.detail}</span>
    </button>
  );
}

/** Context actions for the selected card in hand (click-based play). */
export function QuickActions({ card, hand, mySets, actionsRemaining, onPlay, onStartTargeting, onWildRent }: {
  card: AnyCard;
  hand: AnyCard[];
  mySets: PropertySet[];
  actionsRemaining: number;
  onPlay: (opts: PlayOpts) => void;
  onStartTargeting: () => void;
  /** Wild rent: color chosen, a player still has to be picked. */
  onWildRent: (color: PropertyColor, dtrCardIds: string[]) => void;
}) {
  const canBank = card.type !== 'property' && card.type !== 'property_wildcard';

  return (
    <div className="card-actions">
      {card.type === 'property' && (
        <button className="btn btn-primary" onClick={() => onPlay({})}>
          Poser {displayName(card)}
        </button>
      )}

      {card.type === 'property_wildcard' && (
        <div className="action-group">
          <span className="action-group-label">Poser en</span>
          {wildcardOptions(card, mySets).map(o => (
            <OptionButton key={o.color} option={o} onClick={() => onPlay({ color: o.color })} />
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

      {card.type === 'action' && ['debt_collector', 'deal_breaker', 'sly_deal', 'forced_deal'].includes(card.actionType) && (
        <button className="btn btn-primary" onClick={onStartTargeting}>
          {card.actionType === 'debt_collector' ? 'Choisir la cible' :
           card.actionType === 'deal_breaker' ? 'Choisir le set à voler' :
           card.actionType === 'sly_deal' ? 'Choisir la propriété' : 'Échanger'}
        </button>
      )}

      {card.type === 'action' && (card.actionType === 'house' || card.actionType === 'hotel') && (() => {
        const options = buildingOptions(card, mySets);
        if (options.length === 0) {
          return <span className="hint">{card.actionType === 'house' ? 'Il faut un set complet sans maison' : 'Il faut un set complet avec maison'}</span>;
        }
        return options.map(o => (
          <OptionButton key={o.color} option={o} onClick={() => onPlay({ color: o.color })} />
        ));
      })()}

      {card.type === 'rent' && (
        <RentQuickAction card={card} hand={hand} mySets={mySets} actionsRemaining={actionsRemaining} onPlay={onPlay} onWildRent={onWildRent} />
      )}

      {canBank && (
        <button className="btn btn-bank" onClick={() => onPlay({ asMoney: true })}>
          Banquer ({card.value}M)
        </button>
      )}
    </div>
  );
}

function RentQuickAction({ card, hand, mySets, actionsRemaining, onPlay, onWildRent }: {
  card: RentCard;
  hand: AnyCard[];
  mySets: PropertySet[];
  actionsRemaining: number;
  onPlay: (opts: PlayOpts) => void;
  onWildRent: (color: PropertyColor, dtrCardIds: string[]) => void;
}) {
  const [selectedDtr, setSelectedDtr] = useState<string[]>([]);

  const dtrCards = hand.filter(c => c.type === 'action' && c.actionType === 'double_the_rent');
  const maxDtr = Math.min(dtrCards.length, actionsRemaining - 1);
  const options = rentOptions(card, mySets, 2 ** selectedDtr.length);
  const isWild = card.colors === 'all';

  if (options.every(o => o.disabled)) {
    return <span className="hint">Aucune propriété pour ce loyer</span>;
  }

  return (
    <>
      {options.map(o => (
        <OptionButton
          key={o.color}
          option={o}
          onClick={() => {
            if (isWild) onWildRent(o.color, selectedDtr);
            else onPlay({ color: o.color, ...(selectedDtr.length ? { doubleTheRentCardIds: selectedDtr } : {}) });
          }}
        />
      ))}
      {maxDtr > 0 && dtrCards.slice(0, maxDtr).map(c => {
        const on = selectedDtr.includes(c.id);
        return (
          <button
            key={c.id}
            className={`dtr-toggle ${on ? 'on' : ''}`}
            onClick={() => setSelectedDtr(on ? selectedDtr.filter(id => id !== c.id) : [...selectedDtr, c.id])}
          >
            {on ? 'Loyer Double activé' : '+ Loyer Double'}
          </button>
        );
      })}
    </>
  );
}
