import { COLOR_HEX, COLOR_NAMES, type AnyCard, type Player, type PropertyColor } from '@monopoly-deal/shared';
import { Card, inkOn } from './cards/Card.tsx';
import type { TargetingState } from './types.ts';
import type { ColorOption } from './game/playOptions.ts';

interface TargetingProps {
  targeting: TargetingState;
  card?: AnyCard;
  opponents: Player[];
  onConfirm: () => void;
  onCancel: () => void;
  /** Double the Rent cards that can be added to this rent. */
  dtrCards?: AnyCard[];
  onToggleDtr?: (cardId: string) => void;
}

export function TargetingOverlay({ targeting, card, opponents, onConfirm, onCancel, dtrCards = [], onToggleDtr }: TargetingProps) {
  const step = targeting.steps[targeting.currentStep];
  const done = targeting.currentStep >= targeting.steps.length;

  // Deal Breaker on a target without a complete set of the chosen color:
  // the server consumes the card and it is wasted (règle 7.10) — warn the player.
  const dealBreakerWasted = done
    && targeting.actionType === 'deal_breaker'
    && !!targeting.selectedColor
    && !opponents
      .find(p => p.id === targeting.selectedPlayerId)
      ?.propertySets.some(s => s.color === targeting.selectedColor && s.isComplete);

  return (
    <div className="dock-panel targeting-bar">
      {card && <Card card={card} size="xs" className="targeting-card" />}
      <div className="targeting-info">
        <div className="targeting-progress">
          {targeting.steps.map((s, i) => (
            <span key={s.type + i} className={`targeting-dot ${i < targeting.currentStep ? 'done' : i === targeting.currentStep ? 'current' : ''}`} />
          ))}
        </div>
        <span className="targeting-step-label">{done ? 'Prêt à jouer !' : step?.label}</span>
        <div className="targeting-chips">
          {targeting.selectedPlayerId && (
            <span className="targeting-chip">
              Joueur : {opponents.find(p => p.id === targeting.selectedPlayerId)?.name ?? '?'}
            </span>
          )}
          {targeting.selectedColor && (
            <span
              className="targeting-chip"
              style={{ background: COLOR_HEX[targeting.selectedColor], color: inkOn(targeting.selectedColor) }}
            >
              {COLOR_NAMES[targeting.selectedColor]}
            </span>
          )}
        </div>
        {targeting.actionType === 'rent' && dtrCards.length > 0 && (
          <div className="targeting-dtr">
            {dtrCards.map(c => {
              const on = targeting.dtrCardIds?.includes(c.id) ?? false;
              return (
                <button key={c.id} className={`dtr-toggle ${on ? 'on' : ''}`} onClick={() => onToggleDtr?.(c.id)}>
                  {on ? 'Loyer Double activé' : '+ Loyer Double'}
                </button>
              );
            })}
            {(targeting.dtrCardIds?.length ?? 0) > 0 && <span className="targeting-chip">Loyer x{2 ** (targeting.dtrCardIds?.length ?? 0)}</span>}
          </div>
        )}
      </div>
      {dealBreakerWasted && (
        <div className="targeting-warning">
          Attention : pas de set complet — la carte sera gâchée
        </div>
      )}
      <div className="dock-actions">
        {done && (
          <button className="btn btn-primary" onClick={onConfirm}>Confirmer</button>
        )}
        <button className="btn btn-secondary" onClick={onCancel}>Annuler</button>
      </div>
    </div>
  );
}

interface ColorPickerProps {
  options: ColorOption[];
  label: string;
  onPick: (color: PropertyColor) => void;
  onCancel: () => void;
}

export function ColorPicker({ options, label, onPick, onCancel }: ColorPickerProps) {
  return (
    <div className="modal-overlay color-picker-overlay" onClick={onCancel}>
      <div className="modal color-picker" onClick={e => e.stopPropagation()}>
        <div className="modal-title">{label}</div>
        <div className="color-picker-grid">
          {options.map(o => (
            <button
              key={o.color}
              className="color-picker-btn"
              style={{ background: COLOR_HEX[o.color], color: inkOn(o.color) }}
              disabled={o.disabled}
              onClick={() => onPick(o.color)}
            >
              <span>{o.label}</span>
              <small>{o.detail}</small>
            </button>
          ))}
        </div>
        <button className="btn btn-secondary" onClick={onCancel}>Annuler</button>
      </div>
    </div>
  );
}
