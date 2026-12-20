import { useState, useEffect } from 'react';
import { COLOR_NAMES, type AnyCard, type PendingAction, type Player } from '@monopoly-deal/shared';
import { socket } from '../../socket/index.ts';
import { useStore } from '../../store/useStore.ts';
import { Card } from '../cards/Card.tsx';

function hasJustSayNo(hand: AnyCard[]) {
  return hand.some(c => c.type === 'action' && c.actionType === 'just_say_no');
}

// ─── Just Say No chain ───────────────────────────────────────────────────────

export function JsnChainBar({ action }: { action: PendingAction }) {
  const hand = useStore(s => s.hand);
  const gameState = useStore(s => s.gameState);
  const hasJSN = hasJustSayNo(hand);
  const myId = socket.id ?? '';
  const chain = action.jsnChain;

  const nameOf = (id?: string) =>
    gameState?.players.find(p => p.id === id)?.name ?? 'Un adversaire';
  const lastName = nameOf(chain?.lastPlayedBy);
  const iAmSource = action.sourcePlayerId === myId;
  const alreadyResponded = action.respondedPlayerIds.includes(myId);

  // Clarify who is waiting for what in the Just Say No chain.
  let title: string;
  if (iAmSource) {
    title = `${lastName} a dit « Non ! » à ton action — contre-attaquer avec un « Non ! » ?`;
  } else if (alreadyResponded) {
    title = `Ton « Non ! » a été contré par ${lastName} — relancer avec un « Non ! » ou laisser faire ?`;
  } else {
    title = `${lastName} a dit « Non ! » — contre-attaquer avec un « Non ! » ?`;
  }

  return (
    <div className="dock-panel pending-bar">
      <div className="dock-title">{title}</div>
      <div className="dock-actions">
        {hasJSN && (
          <button className="btn btn-danger" onClick={() => socket.emit('game:respond', { accept: true })}>
            Contre avec un « Non ! »
          </button>
        )}
        <button className="btn btn-secondary" onClick={() => socket.emit('game:respond', { accept: false })}>
          Laisser faire
        </button>
      </div>
    </div>
  );
}

// ─── Pending action (pay / accept / Just Say No) ─────────────────────────────

interface Payable { card: AnyCard; source: string }

export function PendingActionBar({ action, me, sourceName }: { action: PendingAction; me: Player; sourceName?: string }) {
  const [selectedPayment, setSelectedPayment] = useState<string[]>([]);
  const hand = useStore(s => s.hand);

  const needsPayment = action.type === 'rent' || action.type === 'debt_collector' || action.type === 'its_my_birthday';

  const payable: Payable[] = [];
  for (const card of me.bank) payable.push({ card, source: 'Banque' });
  for (const set of me.propertySets) {
    for (const card of set.cards) {
      if (card.type === 'property_wildcard' && card.colors === 'all') continue;
      payable.push({ card, source: COLOR_NAMES[set.color] });
    }
  }

  const amount = action.amount || 0;
  const selectedTotal = payable
    .filter(p => selectedPayment.includes(p.card.id))
    .reduce((s, p) => s + p.card.value, 0);
  const totalPayable = payable.reduce((s, p) => s + p.card.value, 0);
  const allSelected = payable.length > 0 && selectedPayment.length === payable.length;
  const cannotAfford = totalPayable < amount;
  const hasJSN = hasJustSayNo(hand);
  const who = sourceName ?? 'Il';

  const actionLabels: Record<string, string> = {
    rent: `${who} te réclame ${amount}M de loyer !`,
    debt_collector: `${who} te réclame ${amount}M de dette !`,
    its_my_birthday: `C'est l'anniversaire de ${who} : paye ${amount}M !`,
    deal_breaker: `${who} veut te voler ton set ${action.targetSetColor ? COLOR_NAMES[action.targetSetColor] : ''} complet !`,
    sly_deal: `${who} veut te voler une propriété !`,
    forced_deal: `${who} veut échanger une propriété avec toi !`,
  };

  const payDisabled = needsPayment && selectedTotal < amount && !allSelected && payable.length > 0;

  // ─── Automation: auto-select all when the player can't afford ───────
  // When total payable < amount owed, there's no choice — select everything
  // so the player just confirms. Reduces friction on an already bad situation.
  useEffect(() => {
    if (!needsPayment) return;
    if (!cannotAfford) return;
    if (payable.length === 0) return;
    if (allSelected) return;
    setSelectedPayment(payable.map(p => p.card.id));
  }, [cannotAfford, needsPayment, payable.length, allSelected]);

  const toggle = (id: string) => setSelectedPayment(prev =>
    prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);

  // Greedy "pay exact": cheapest payable cards first until the amount is covered.
  const payExact = () => {
    const sorted = [...payable].sort((a, b) => a.card.value - b.card.value);
    const ids: string[] = [];
    let sum = 0;
    for (const p of sorted) {
      if (sum >= amount) break;
      ids.push(p.card.id);
      sum += p.card.value;
    }
    setSelectedPayment(ids);
  };

  return (
    <div className="dock-panel pending-bar">
      <div className="pending-header">
        <div className="dock-title">{actionLabels[action.type]}</div>
        {needsPayment && (
          <div className="payment-total">
            <span className={selectedTotal >= amount ? 'payment-ok' : ''}>{selectedTotal}M</span>
            <span className="payment-total-sep"> / </span>
            <span>{amount}M</span>
            {selectedTotal > amount && <span className="overpay"> (pas de monnaie !)</span>}
            {cannotAfford && allSelected && <span className="underpay"> (tu donnes tout)</span>}
          </div>
        )}
      </div>

      {needsPayment && (
        <>
          {cannotAfford && (
            <div className="payment-hint">
              Pas assez ({totalPayable}M sur {amount}M) — tout est sélectionné.
            </div>
          )}
          <div className="payment-cards">
            {payable.map(({ card, source }) => (
              <label key={card.id} className={`payment-card ${selectedPayment.includes(card.id) ? 'selected' : ''}`}>
                <input
                  type="checkbox"
                  checked={selectedPayment.includes(card.id)}
                  onChange={() => toggle(card.id)}
                />
                <Card card={card} size="xs" />
                <span className="payment-card-source">{source}</span>
              </label>
            ))}
            {payable.length === 0 && <span className="empty-text">Tu n'as rien pour payer</span>}
          </div>
        </>
      )}

      <div className="dock-actions">
        {needsPayment && payable.length > 0 && !allSelected && !cannotAfford && (
          <button className="btn btn-secondary btn-small" onClick={payExact}>
            Payer exact
          </button>
        )}
        <button
          className="btn btn-primary"
          disabled={payDisabled}
          onClick={() => socket.emit('game:respond', { accept: true, paymentCardIds: selectedPayment })}
        >
          {needsPayment
            ? (payable.length === 0
              ? 'Je n\'ai rien'
              : allSelected && cannotAfford
                ? `Tout donner (${selectedTotal}M)`
                : `Payer ${selectedTotal}M`)
            : 'Accepter'}
        </button>
        {hasJSN && (
          <button className="btn btn-danger" onClick={() => socket.emit('game:respond', { accept: false })}>
            Non merci !
          </button>
        )}
      </div>
    </div>
  );
}
