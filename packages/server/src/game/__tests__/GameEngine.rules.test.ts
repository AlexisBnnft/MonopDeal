import { describe, it, expect } from 'vitest';
import type { AnyCard } from '@monopoly-deal/shared';
import {
  makeEngine, startTurnA, giveHand, giveBank, giveSet, giveOrphans,
  money, prop, wildcard, action, rent,
} from './helpers.js';

const NO_TIMERS = { turnTimeoutMs: 0, respondTimeoutMs: 0 };

describe('Règle 7.10 — Deal Breaker gâché', () => {
  it("est joué (main -> défausse, action décrémentée) sans effet si pas de set complet cible", () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'B', 'brown', [prop('brown')]); // set incomplet (1/2)
    const db = action('deal_breaker', 5);
    giveHand(raw, 'A', [db]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', db.id, { targetPlayerId: 'B', targetSetColor: 'brown' });

    expect(res.error).toBeUndefined();
    expect(raw.hands.get('A').some((c: AnyCard) => c.id === db.id)).toBe(false);
    expect(raw.discardPile.some((c: AnyCard) => c.id === db.id)).toBe(true);
    expect(raw.actionsRemaining).toBe(2); // 3 après draw, -1 pour la carte jouée
    expect(raw.pendingAction).toBeNull();
    expect(raw.lastAction).toContain('gâché');
    expect(raw.lastAction).toContain('Deal Breaker');
    // rien n'a été volé
    expect(raw.properties.get('B').length).toBe(1);
    expect(raw.properties.get('A').length).toBe(0);
  });

  it('crée bien un pendingAction quand la cible a un set complet (non-régression)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'B', 'brown', [prop('brown'), prop('brown')]); // complet 2/2
    const db = action('deal_breaker', 5);
    giveHand(raw, 'A', [db]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', db.id, { targetPlayerId: 'B', targetSetColor: 'brown' });

    expect(res.error).toBeUndefined();
    expect(raw.pendingAction?.type).toBe('deal_breaker');
    expect(raw.lastAction).not.toContain('gâché');
  });
});

describe('Règle 8.4 — Maisons/Hôtels payés vont dans les orphelins du receveur', () => {
  it('une maison payée depuis les propriétés atterrit dans orphans du receveur, pas dans sa banque', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    giveSet(raw, 'B', 'brown', [prop('brown'), prop('brown'), house], { hasHouse: true });
    const m5 = money(5);
    giveBank(raw, 'B', [m5]);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const res = engine.respond('B', true, [house.id, m5.id]);

    expect(res.error).toBeUndefined();
    expect(raw.orphans.get('A').some((c: AnyCard) => c.id === house.id)).toBe(true);
    expect(raw.banks.get('A').some((c: AnyCard) => c.id === house.id)).toBe(false);
    expect(raw.banks.get('A').some((c: AnyCard) => c.id === m5.id)).toBe(true);
    // le set de B a perdu la maison et le bonus hasHouse est retombé
    const bSet = raw.properties.get('B')[0];
    expect(bSet.cards.some((c: AnyCard) => c.id === house.id)).toBe(false);
    expect(bSet.hasHouse).toBe(false);
  });

  it('un orphelin peut être utilisé pour payer (règle 8.1) et reste orphelin chez le receveur', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    giveOrphans(raw, 'B', [house]);
    const m2 = money(2);
    giveBank(raw, 'B', [m2]);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const res = engine.respond('B', true, [house.id, m2.id]); // 3 + 2 = 5 >= 5

    expect(res.error).toBeUndefined();
    expect(raw.orphans.get('B').some((c: AnyCard) => c.id === house.id)).toBe(false);
    expect(raw.orphans.get('A').some((c: AnyCard) => c.id === house.id)).toBe(true);
    expect(raw.banks.get('A').some((c: AnyCard) => c.id === m2.id)).toBe(true);
  });

  it('un orphelin est volable individuellement via Sly Deal (règle 7.14)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    giveOrphans(raw, 'B', [house]);
    const sly = action('sly_deal', 3);
    giveHand(raw, 'A', [sly]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', sly.id, { targetPlayerId: 'B', targetCardId: house.id });
    expect(res.error).toBeUndefined();
    expect(raw.pendingAction?.type).toBe('sly_deal');

    const r2 = engine.respond('B', true);
    expect(r2.error).toBeUndefined();
    expect(raw.orphans.get('B').some((c: AnyCard) => c.id === house.id)).toBe(false);
    expect(raw.orphans.get('A').some((c: AnyCard) => c.id === house.id)).toBe(true);
  });

  it('un orphelin est cibable via Forced Deal (requestedCardId)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    giveOrphans(raw, 'B', [house]);
    const offered = prop('yellow', 3);
    giveSet(raw, 'A', 'yellow', [offered]); // set incomplet de A
    const fd = action('forced_deal', 3);
    giveHand(raw, 'A', [fd]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', fd.id, {
      targetPlayerId: 'B', targetCardId: house.id, offeredCardId: offered.id,
    });
    expect(res.error).toBeUndefined();

    const r2 = engine.respond('B', true);
    expect(r2.error).toBeUndefined();
    // A reçoit la maison en orphelin, B reçoit la propriété dans ses sets
    expect(raw.orphans.get('A').some((c: AnyCard) => c.id === house.id)).toBe(true);
    const bYellow = raw.properties.get('B').find((s: any) => s.color === 'yellow');
    expect(bYellow.cards.some((c: AnyCard) => c.id === offered.id)).toBe(true);
  });
});

describe('Règle 7.4 — Loyer sur joker multicolore seul', () => {
  it('refuse le loyer si le set ne contient que des jokers multicolores', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'A', 'green', [wildcard('all', 0, 'green')]);
    const rentCard = rent(['green', 'blue'], 1);
    giveHand(raw, 'A', [rentCard]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', rentCard.id, { color: 'green' });

    expect(res.error).toBeDefined();
    expect(res.error).toMatch(/multicolor/i);
    // validation AVANT retrait : carte toujours en main, actions intactes, pas de pendingAction
    expect(raw.hands.get('A').some((c: AnyCard) => c.id === rentCard.id)).toBe(true);
    expect(raw.actionsRemaining).toBe(3);
    expect(raw.pendingAction).toBeNull();
  });

  it('accepte le loyer si le joker multicolore est accompagné d\'une vraie propriété', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'A', 'green', [wildcard('all', 0, 'green'), prop('green', 4)]);
    const rentCard = rent(['green', 'blue'], 1);
    giveHand(raw, 'A', [rentCard]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', rentCard.id, { color: 'green' });

    expect(res.error).toBeUndefined();
    expect(raw.pendingAction?.type).toBe('rent');
  });

  it('accepte le loyer si le joker multicolore est accompagné d\'un joker 2-couleurs', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'A', 'green', [
      wildcard('all', 0, 'green'),
      wildcard(['green', 'railroad'], 4, 'green'),
    ]);
    const rentCard = rent(['green', 'blue'], 1);
    giveHand(raw, 'A', [rentCard]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', rentCard.id, { color: 'green' });

    expect(res.error).toBeUndefined();
    expect(raw.pendingAction?.type).toBe('rent');
  });
});

describe('Audit #4 — checkWin à la réception', () => {
  it('le receveur d\'un paiement gagne si les propriétés reçues complètent ses 3 sets', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'A', 'brown', [prop('brown'), prop('brown')]);
    giveSet(raw, 'A', 'blue', [prop('blue', 4), prop('blue', 4)]);
    giveSet(raw, 'A', 'green', [prop('green', 4), prop('green', 4)]); // 2/3
    const greenProp = prop('green', 4);
    giveSet(raw, 'B', 'green', [greenProp]); // seule richesse de B (4M < 5M de dette)
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const res = engine.respond('B', true, [greenProp.id]);

    expect(res.error).toBeUndefined();
    expect(raw.winnerId).toBe('A');
    expect(raw.lastAction).toContain('WINS');
  });

  it('la cible d\'un Forced Deal gagne si la carte offerte complète ses 3 sets', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'B', 'brown', [prop('brown'), prop('brown')]);
    giveSet(raw, 'B', 'blue', [prop('blue', 4), prop('blue', 4)]);
    giveSet(raw, 'B', 'green', [prop('green', 4), prop('green', 4)]); // 2/3
    const bRed = prop('red', 3);
    giveSet(raw, 'B', 'red', [bRed]); // set incomplet, carte demandée
    const offered = prop('green', 4);
    giveSet(raw, 'A', 'yellow', [offered]); // set incomplet de A
    const fd = action('forced_deal', 3);
    giveHand(raw, 'A', [fd]);
    startTurnA(engine, raw);

    const res = engine.playCard('A', fd.id, {
      targetPlayerId: 'B', targetCardId: bRed.id, offeredCardId: offered.id,
    });
    expect(res.error).toBeUndefined();

    const r2 = engine.respond('B', true);
    expect(r2.error).toBeUndefined();
    expect(raw.winnerId).toBe('B');
  });

  it('le voleur gagne toujours quand le vol complète ses sets (non-régression)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveSet(raw, 'A', 'brown', [prop('brown'), prop('brown')]);
    giveSet(raw, 'A', 'blue', [prop('blue', 4), prop('blue', 4)]);
    giveSet(raw, 'A', 'green', [prop('green', 4), prop('green', 4)]); // 2/3
    const bGreen = prop('green', 4);
    giveSet(raw, 'B', 'green', [bGreen]); // set incomplet
    const sly = action('sly_deal', 3);
    giveHand(raw, 'A', [sly]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', sly.id, { targetPlayerId: 'B', targetCardId: bGreen.id }).error).toBeUndefined();

    const r2 = engine.respond('B', true);
    expect(r2.error).toBeUndefined();
    expect(raw.winnerId).toBe('A');
  });
});

describe('Audit #5 — compteur de défausse', () => {
  it('getState expose discardPileCount (total) et discardPile (3 dernières)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    raw.discardPile = [money(1), money(2), money(3), money(4), money(5)];

    const st = engine.getState('A');

    expect(st.discardPileCount).toBe(5);
    expect(st.discardPile.length).toBe(3);
    expect(st.discardPile.map(c => c.value)).toEqual([3, 4, 5]);
  });
});

describe('Edge cases jokers — rearrange', () => {
  it('refuse le réarrangement pendant un pendingAction (cohérent avec playCard)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const wc = wildcard(['brown', 'blue'], 4, 'brown');
    giveSet(raw, 'A', 'brown', [prop('brown'), wc]); // set incomplet
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();
    expect(raw.pendingAction).not.toBeNull();

    const res = engine.rearrange('A', wc.id, 'blue');

    expect(res.error).toBeDefined();
    expect(res.error).toMatch(/pending action/i);
    // le joker n'a pas bougé
    expect(raw.properties.get('A')[0].cards.some((c: AnyCard) => c.id === wc.id)).toBe(true);
  });

  it('règle 7.14 : casser un set complet libère la maison en orphelin (réarrangement)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    const wc = wildcard(['green', 'blue'], 4, 'green');
    giveSet(raw, 'A', 'green', [prop('green', 4), prop('green', 4), wc, house], { hasHouse: true }); // complet 3/3
    startTurnA(engine, raw);

    const res = engine.rearrange('A', wc.id, 'blue');

    expect(res.error).toBeUndefined();
    const set = raw.properties.get('A').find((s: any) => s.color === 'green');
    expect(set.isComplete).toBe(false);
    expect(set.hasHouse).toBe(false);
    // la maison a quitté le set et atterrit dans les orphelins
    expect(set.cards.some((c: AnyCard) => c.id === house.id)).toBe(false);
    expect(raw.orphans.get('A').some((c: AnyCard) => c.id === house.id)).toBe(true);
  });

  it('règle 7.14 : payer avec une propriété d\'un set complet libère la maison en orphelin', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    const paid = prop('brown', 2);
    giveSet(raw, 'B', 'brown', [prop('brown'), paid, house], { hasHouse: true }); // complet 2/2 + maison
    const m5 = money(5);
    giveBank(raw, 'B', [m5]);
    const dc = action('debt_collector', 3);
    giveHand(raw, 'A', [dc]);
    startTurnA(engine, raw);
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const res = engine.respond('B', true, [paid.id, m5.id]);

    expect(res.error).toBeUndefined();
    const set = raw.properties.get('B').find((s: any) => s.color === 'brown');
    expect(set.isComplete).toBe(false);
    expect(set.hasHouse).toBe(false);
    expect(set.cards.some((c: AnyCard) => c.id === house.id)).toBe(false);
    expect(raw.orphans.get('B').some((c: AnyCard) => c.id === house.id)).toBe(true);
  });

  it('chaque set a un id stable et unique (ordre d\'affichage client)', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    giveHand(raw, 'A', [prop('brown'), prop('brown'), prop('blue', 4)]);
    startTurnA(engine, raw);
    const hand = raw.hands.get('A');
    expect(engine.playCard('A', hand[0].id).error).toBeUndefined();
    expect(engine.playCard('A', hand[1].id).error).toBeUndefined();
    expect(engine.playCard('A', hand[2].id).error).toBeUndefined();

    const sets = raw.properties.get('A');
    expect(sets.length).toBe(2);
    const ids = sets.map((s: any) => s.id);
    expect(new Set(ids).size).toBe(2);
    ids.forEach((id: any) => expect(typeof id).toBe('string'));
  });
});
