import { describe, it, expect } from 'vitest';
import type { AnyCard } from '@monopoly-deal/shared';
import {
  makeEngine, startTurnA, giveHand, giveBank, giveSet, giveOrphans,
  money, prop, wildcard, action,
} from './helpers.js';

const NO_TIMERS = { turnTimeoutMs: 0, respondTimeoutMs: 0 };

describe('handlePlayerDisconnect — paiement automatique (cible d\'un pendingAction)', () => {
  it('paie par valeurs croissantes jusqu\'à couvrir le montant', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const m1 = money(1);
    const m4 = money(4);
    giveBank(raw, 'B', [m1, m4]);
    const redProp = prop('red', 2);
    giveSet(raw, 'B', 'red', [redProp]);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const changed = engine.handlePlayerDisconnect('B');

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    // 1 + 2 + 4 = 7 >= 5 : tout est pris dans l'ordre croissant
    expect(raw.banks.get('B').length).toBe(0);
    expect(raw.properties.get('B').length).toBe(0);
    expect(raw.banks.get('A').map((c: AnyCard) => c.id).sort()).toEqual([m1.id, m4.id].sort());
    const aRed = raw.properties.get('A').find((s: any) => s.color === 'red');
    expect(aRed.cards.some((c: AnyCard) => c.id === redProp.id)).toBe(true);
    expect(raw.lastAction).toContain('forfait automatique');
    expect(raw.playerConnected.get('B')).toBe(false);
  });

  it('donne tout si insuffisant (dette effacée, pas de rendu de monnaie)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const m1 = money(1);
    giveBank(raw, 'B', [m1]);
    const dc = action('debt_collector', 3); // dette de 5
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const changed = engine.handlePlayerDisconnect('B');

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toContain(m1.id);
    expect(raw.lastAction).toContain('forfait automatique');
  });

  it('ne paie pas avec un joker multicolore (règle 7.4) même à la déconnexion', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const wc = wildcard('all', 0, 'green');
    giveSet(raw, 'B', 'green', [wc]); // seul le joker multicolore en propriétés
    const m3 = money(3);
    giveBank(raw, 'B', [m3]); // insuffisant pour couvrir la dette de 5
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    engine.handlePlayerDisconnect('B');

    // le joker multicolore est exclu du paiement automatique : seul le billet de 3 paie
    expect(raw.pendingAction).toBeNull();
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toEqual([m3.id]);
    const bGreen = raw.properties.get('B').find((s: any) => s.color === 'green');
    expect(bGreen.cards.some((c: AnyCard) => c.id === wc.id)).toBe(true);
    expect(raw.lastAction).toContain('paie $3M');
  });

  it('avec rien sur la table, la dette est effacée', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const changed = engine.handlePlayerDisconnect('B');

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    expect(raw.lastAction).toContain('aucune carte payable');
  });

  it('applique un vol (Sly Deal) quand la cible ne répond pas', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const bProp = prop('red', 3);
    giveSet(raw, 'B', 'red', [bProp]);
    const sly = action('sly_deal', 3);
    giveHand(raw, 'A', [sly]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', sly.id, { targetPlayerId: 'B', targetCardId: bProp.id }).error).toBeUndefined();

    const changed = engine.handlePlayerDisconnect('B');

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    const aRed = raw.properties.get('A').find((s: any) => s.color === 'red');
    expect(aRed.cards.some((c: AnyCard) => c.id === bProp.id)).toBe(true);
    expect(raw.lastAction).toContain('forfait automatique');
  });

  it('applique un Deal Breaker quand la cible ne répond pas', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'B', 'brown', [prop('brown'), prop('brown')]);
    const db = action('deal_breaker', 5);
    giveHand(raw, 'A', [db]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', db.id, { targetPlayerId: 'B', targetSetColor: 'brown' }).error).toBeUndefined();

    const changed = engine.handlePlayerDisconnect('B');

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    expect(raw.properties.get('B').length).toBe(0);
    expect(raw.properties.get('A').some((s: any) => s.color === 'brown' && s.isComplete)).toBe(true);
  });

  it('résout tous les cibles d\'un Its My Birthday à la déconnexion de l\'une d\'elles', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const b2 = money(2);
    const c2 = money(2);
    giveBank(raw, 'B', [b2]);
    giveBank(raw, 'C', [c2]);
    const bday = action('its_my_birthday', 2);
    giveHand(raw, 'A', [bday]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', bday.id).error).toBeUndefined();

    // B se déconnecte : paie automatiquement ; C répond normalement ensuite
    engine.handlePlayerDisconnect('B');
    expect(raw.pendingAction).not.toBeNull(); // C n'a pas encore répondu
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toContain(b2.id);

    const res = engine.respond('C', true, [c2.id]);
    expect(res.error).toBeUndefined();
    expect(raw.pendingAction).toBeNull();
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toContain(c2.id);
  });
});

describe('handlePlayerDisconnect — forfait du joueur courant', () => {
  it('pioche pour lui en phase draw puis passe au joueur suivant connecté (auto-draw)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    // main vide -> pioche 5
    raw.drawPile = [money(1), money(2), money(3), money(4), money(5), money(1)];

    const changed = engine.handlePlayerDisconnect('A');

    expect(changed).toBe(true);
    expect(raw.hands.get('A').length).toBe(5);
    expect(raw.currentPlayerIndex).toBe(1); // tour de B
    // Auto-draw (rl_baby) : le tour de B commence directement en phase 'action'
    expect(raw.turnPhase).toBe('action');
    expect(raw.hands.get('B').length).toBe(1); // B pioche auto la carte restante
    expect(raw.playerConnected.get('A')).toBe(false);
    expect(raw.lastAction).toContain('forfait');
  });

  it('saute les joueurs déconnectés en avançant', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    engine.setDisconnected('B');
    raw.drawPile = [money(1), money(2), money(3), money(4), money(5), money(1)];

    engine.handlePlayerDisconnect('A');

    expect(raw.currentPlayerIndex).toBe(2); // C, B étant déconnecté
  });

  it('défausse automatiquement des cartes aléatoires si main > 7', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    raw.turnPhase = 'action';
    giveHand(raw, 'A', [money(1), money(2), money(3), money(4), money(5), money(1), money(2), money(3), money(4)]); // 9 cartes

    const changed = engine.handlePlayerDisconnect('A');

    expect(changed).toBe(true);
    expect(raw.hands.get('A').length).toBe(7);
    // Les 2 cartes défaussées atterrissent dans la discardPile, mais l'auto-draw
    // de B (pioche vide) les remélange dans la pioche et les tire : discardPile
    // retombe à 0 et B les a en main.
    expect(raw.discardPile.length).toBe(0);
    expect(raw.hands.get('B').length).toBe(2);
    expect(raw.currentPlayerIndex).toBe(1);
  });

  it('annule le pendingAction dont il est la source puis forfait son tour', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveBank(raw, 'B', [money(5)]);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();
    expect(raw.pendingAction).not.toBeNull();

    const changed = engine.handlePlayerDisconnect('A');

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    expect(raw.currentPlayerIndex).toBe(1);
    expect(raw.lastAction).toContain('annulée');
  });

  it('retourne false pour un joueur ni courant ni cible (flow infra : setDisconnected d\'abord)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    raw.turnPhase = 'action';
    engine.setDisconnected('C'); // leaveRoom appelle setDisconnected avant handlePlayerDisconnect

    const changed = engine.handlePlayerDisconnect('C');

    expect(changed).toBe(false);
    expect(raw.currentPlayerIndex).toBe(0);
    expect(raw.pendingAction).toBeNull();
  });
});

describe('tick — timers de tour et de réponse', () => {
  it('fait forfait le joueur courant à expiration du timer de tour', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 60000 });
    raw.drawPile = [money(1), money(2)];
    const st = engine.getState('A');
    expect(st.turnEndsAt).not.toBeNull();

    const changed = engine.tick(st.turnEndsAt! + 1);

    expect(changed).toBe(true);
    expect(raw.currentPlayerIndex).toBe(1);
    expect(raw.lastAction).toContain('forfait');
    expect(raw.lastAction).toContain('timeout');
  });

  it('ne fait rien avant la deadline de tour', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 60000 });
    const st = engine.getState('A');

    expect(engine.tick(st.turnEndsAt! - 1000)).toBe(false);
    expect(raw.currentPlayerIndex).toBe(0);
  });

  it('résout automatiquement les cibles à expiration du timer de réponse', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 30000 });
    const m5 = money(5);
    giveBank(raw, 'B', [m5]);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const st = engine.getState('A');
    expect(st.pendingAction).not.toBeNull();
    expect(st.turnEndsAt).not.toBeNull(); // deadline de réponse prioritaire

    const changed = engine.tick(st.turnEndsAt! + 1);

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toContain(m5.id);
  });

  it('résout toutes les cibles d\'un loyer multi-cibles au timeout de réponse', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 30000 });
    giveSet(raw, 'A', 'brown', [prop('brown'), prop('brown')]); // loyer 2M
    const b1 = money(2);
    const c1 = money(2);
    giveBank(raw, 'B', [b1]);
    giveBank(raw, 'C', [c1]);
    const rentCard = { id: 'rent_test', type: 'rent', name: 'Rent', colors: ['brown', 'light_blue'], value: 1, description: '' } as AnyCard;
    giveHand(raw, 'A', [rentCard]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', rentCard.id, { color: 'brown' }).error).toBeUndefined();

    const st = engine.getState('A');
    const changed = engine.tick(st.turnEndsAt! + 1);

    expect(changed).toBe(true);
    expect(raw.pendingAction).toBeNull();
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toContain(b1.id);
    expect(raw.banks.get('A').map((c: AnyCard) => c.id)).toContain(c1.id);
  });

  it('timers désactivés (0) : turnEndsAt null et tick sans effet', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const st = engine.getState('A');
    expect(st.turnEndsAt).toBeNull();

    expect(engine.tick(Date.now() + 10_000_000)).toBe(false);
    expect(raw.currentPlayerIndex).toBe(0);
  });

  it('ne fait rien quand la partie est terminée', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 60000 });
    raw.winnerId = 'A';
    const st = engine.getState('A');

    expect(engine.tick(st.turnEndsAt! + 1)).toBe(false);
    expect(raw.currentPlayerIndex).toBe(0);
  });

  it('turnEndsAt suit la deadline de tour hors pendingAction', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 30000 });
    const before = engine.getState('A');
    expect(before.pendingAction).toBeNull();
    expect(before.turnEndsAt).not.toBeNull();

    // après advanceTurn (fin de tour de A), la deadline est réarmée
    raw.turnPhase = 'action';
    engine.endTurn('A');
    const after = engine.getState('B');
    expect(after.turnEndsAt).not.toBeNull();
    expect(after.turnEndsAt).toBeGreaterThanOrEqual(before.turnEndsAt!);
  });
});
