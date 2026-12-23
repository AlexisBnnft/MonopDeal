import { describe, expect, it } from 'vitest';
import {
  act, money, newGame, prop, rentFor, setOf, wild,
} from './helpers.js';

describe('Pass Go (GAME_RULES §7.5)', () => {
  it('draws 2 cards, costs 1 action, and goes to the discard pile', () => {
    const g = newGame(2);
    const passGo = act('pass_go', 1);
    const keep = money(1);
    g.setHand('p1', [passGo, keep]);
    const handBefore = g.hand('p1').length;
    expect(g.engine.playCard('p1', passGo.id)).toEqual({});
    expect(g.hand('p1')).toHaveLength(handBefore - 1 + 2);
    expect(g.state().actionsRemaining).toBe(2);
    expect(g.engine.getFullDiscardPile().map(c => c.id)).toContain(passGo.id);
  });
});

describe('Sly Deal (GAME_RULES §7.6)', () => {
  it('steals a property or wildcard from an incomplete set when the target accepts', () => {
    const g = newGame(2);
    const b1 = prop('brown');
    const wc = wild(['red', 'yellow'], 3);
    g.setProperties('p2', [
      setOf('brown', [b1]),
      setOf('red', [prop('red'), wc]), // 2/3 red -> incomplete
    ]);
    const sly1 = act('sly_deal', 3);
    const sly2 = act('sly_deal', 3);
    g.setHand('p1', [sly1, sly2]);
    // Steal a plain property
    expect(g.engine.playCard('p1', sly1.id, { targetPlayerId: 'p2', targetCardId: b1.id })).toEqual({});
    expect(g.state().pendingAction?.type).toBe('sly_deal');
    expect(g.engine.respond('p2', true)).toEqual({});
    expect(g.sets('p1').find(s => s.color === 'brown')?.cards.map(c => c.id)).toContain(b1.id);
    expect(g.state().pendingAction).toBeNull();
    // Steal a wildcard (keeps its current color)
    g.engine.playCard('p1', sly2.id, { targetPlayerId: 'p2', targetCardId: wc.id });
    g.engine.respond('p2', true);
    expect(g.sets('p1').find(s => s.color === 'red')?.cards.map(c => c.id)).toContain(wc.id);
  });

  it('rejects stealing from complete sets and non-property cards, and validates parameters', () => {
    const g = newGame(2);
    const green = [prop('green'), prop('green'), prop('green')]; // complete
    const strayRent = rentFor('red'); // non-stealable card type inside a set
    g.setProperties('p2', [
      setOf('green', green),
      setOf('red', [prop('red'), strayRent]), // incomplete, but rent is not stealable
    ]);
    const sly = act('sly_deal', 3);
    g.setHand('p1', [sly]);
    expect(g.engine.playCard('p1', sly.id, { targetPlayerId: 'p2', targetCardId: green[0].id })).toEqual({
      error: "Can't steal from a complete set",
    });
    expect(g.engine.playCard('p1', sly.id, { targetPlayerId: 'p2', targetCardId: strayRent.id })).toEqual({
      error: 'Can only steal property cards or orphaned houses/hotels',
    });
    expect(g.engine.playCard('p1', sly.id, {})).toEqual({
      error: 'Must select target player and card',
    });
    expect(g.engine.playCard('p1', sly.id, { targetPlayerId: 'p2', targetCardId: 't_nonexistent' })).toEqual({
      error: 'Card not found in target properties',
    });
    expect(g.state().actionsRemaining).toBe(3); // rejections consume nothing
  });

  it('steals house/hotel cards from incomplete sets and orphan piles (rule 7.14)', () => {
    const g = newGame(2);
    const house = act('house', 3);
    const hotel = act('hotel', 4);
    g.setProperties('p2', [
      // Incomplete blue set (1/2) with a house still on it — stealable (rule 7.14)
      setOf('blue', [prop('blue'), house]),
    ]);
    g.setOrphans('p2', [hotel]); // orphaned hotel on the table — stealable individually
    const sly1 = act('sly_deal', 3);
    const sly2 = act('sly_deal', 3);
    g.setHand('p1', [sly1, sly2]);

    // House inside an incomplete set
    expect(g.engine.playCard('p1', sly1.id, { targetPlayerId: 'p2', targetCardId: house.id })).toEqual({});
    expect(g.state().pendingAction?.type).toBe('sly_deal');
    expect(g.engine.respond('p2', true)).toEqual({});
    // Rule 8.4: a stolen house/hotel lands in the thief's ORPHAN pile, not in a set
    expect(g.orphans('p1').map(c => c.id)).toContain(house.id);
    expect(g.sets('p2').find(s => s.color === 'blue')?.cards.map(c => c.id)).not.toContain(house.id);

    // Orphaned hotel on the table
    expect(g.engine.playCard('p1', sly2.id, { targetPlayerId: 'p2', targetCardId: hotel.id })).toEqual({});
    expect(g.engine.respond('p2', true)).toEqual({});
    expect(g.orphans('p2').map(c => c.id)).not.toContain(hotel.id);
    expect(g.orphans('p1').map(c => c.id)).toContain(hotel.id);
    expect(g.state().actionsRemaining).toBe(1); // 3 - 2 successful steals
  });
});

describe('Forced Deal (GAME_RULES §7.7)', () => {
  it('swaps the offered card for the target card when the target accepts', () => {
    const g = newGame(2);
    const mine = prop('red');
    const theirs = prop('yellow');
    g.setProperties('p1', [setOf('red', [mine])]);
    g.setProperties('p2', [setOf('yellow', [theirs])]);
    const fd = act('forced_deal', 3);
    g.setHand('p1', [fd]);
    expect(g.engine.playCard('p1', fd.id, {
      targetPlayerId: 'p2', targetCardId: theirs.id, offeredCardId: mine.id,
    })).toEqual({});
    expect(g.engine.respond('p2', true)).toEqual({});
    expect(g.sets('p1').find(s => s.color === 'yellow')?.cards.map(c => c.id)).toContain(theirs.id);
    expect(g.sets('p2').find(s => s.color === 'red')?.cards.map(c => c.id)).toContain(mine.id);
  });

  it('rejects swaps involving complete sets (either side) and validates parameters', () => {
    const g = newGame(2);
    const blue = [prop('blue'), prop('blue')]; // my complete set
    const green = [prop('green'), prop('green'), prop('green')]; // their complete set
    const red = prop('red'); // my incomplete set
    const yellow = prop('yellow'); // their incomplete set
    g.setProperties('p1', [setOf('blue', blue), setOf('red', [red])]);
    g.setProperties('p2', [setOf('green', green), setOf('yellow', [yellow])]);
    const fd = act('forced_deal', 3);
    g.setHand('p1', [fd]);
    // Target card in a complete set
    expect(g.engine.playCard('p1', fd.id, {
      targetPlayerId: 'p2', targetCardId: green[0].id, offeredCardId: red.id,
    })).toEqual({ error: "Can't swap from a complete set" });
    // Offered card in my own complete set
    expect(g.engine.playCard('p1', fd.id, {
      targetPlayerId: 'p2', targetCardId: yellow.id, offeredCardId: blue[0].id,
    })).toEqual({ error: "Can't swap from your complete set" });
    // Missing parameters
    expect(g.engine.playCard('p1', fd.id, { targetPlayerId: 'p2' })).toEqual({
      error: 'Must select target player, their card, and your offered card',
    });
    expect(g.state().actionsRemaining).toBe(3);
  });
});

describe('Deal Breaker (GAME_RULES §7.10)', () => {
  it('steals an entire complete set (house included) when the target accepts', () => {
    const g = newGame(2);
    const green = [prop('green'), prop('green'), prop('green')];
    g.setProperties('p2', [setOf('green', green, { hasHouse: true })]);
    const db = act('deal_breaker', 5);
    g.setHand('p1', [db]);
    expect(g.engine.playCard('p1', db.id, { targetPlayerId: 'p2', targetSetColor: 'green' })).toEqual({});
    expect(g.engine.respond('p2', true)).toEqual({});
    expect(g.sets('p2')).toHaveLength(0);
    const stolen = g.sets('p1').find(s => s.color === 'green')!;
    expect(stolen.isComplete).toBe(true);
    expect(stolen.hasHouse).toBe(true);
    expect(stolen.cards.map(c => c.id)).toEqual(green.map(c => c.id));
  });

  it('wastes the card when the target has no complete set of that color (rule 7.10)', () => {
    const g = newGame(2);
    g.setProperties('p2', [setOf('green', [prop('green'), prop('green')])]); // 2/3
    const db = act('deal_breaker', 5);
    const db2 = act('deal_breaker', 5);
    g.setHand('p1', [db, db2]);
    // Rule 7.10: the card is played anyway (hand -> discard, action spent),
    // but with no complete target set it is wasted — no error, no pendingAction.
    expect(g.engine.playCard('p1', db.id, { targetPlayerId: 'p2', targetSetColor: 'green' })).toEqual({});
    expect(g.state().pendingAction).toBeNull();
    expect(g.state().actionsRemaining).toBe(2);
    expect(g.hand('p1').map(c => c.id)).not.toContain(db.id);
    expect(g.engine.getFullDiscardPile().map(c => c.id)).toContain(db.id);
    expect(g.state().lastAction).toContain('gâché');
    // Nothing was stolen
    expect(g.sets('p2')).toHaveLength(1);
    expect(g.sets('p1')).toHaveLength(0);
    // Missing parameters are still rejected (and consume nothing)
    expect(g.engine.playCard('p1', db2.id, { targetPlayerId: 'p2' })).toEqual({
      error: 'Must select target player and set color',
    });
    expect(g.state().actionsRemaining).toBe(2);
  });
});

describe('Debt Collector & It\'s My Birthday (GAME_RULES §7.8-7.9)', () => {
  it('debt collector demands $5M from one chosen opponent; birthday charges $2M to everyone else', () => {
    const g = newGame(3);
    const dc = act('debt_collector', 3);
    const bday = act('its_my_birthday', 2);
    g.setHand('p1', [dc, bday]);
    expect(g.engine.playCard('p1', dc.id, {})).toEqual({ error: 'Must select a target player' });
    expect(g.engine.playCard('p1', dc.id, { targetPlayerId: 'p3' })).toEqual({});
    let pa = g.state().pendingAction!;
    expect(pa.type).toBe('debt_collector');
    expect(pa.amount).toBe(5);
    expect(pa.targetPlayerIds).toEqual(['p3']);
    // Resolve (p3 has nothing on the table) then play the birthday
    g.engine.respond('p3', true);
    expect(g.state().pendingAction).toBeNull();
    g.engine.playCard('p1', bday.id);
    pa = g.state().pendingAction!;
    expect(pa.type).toBe('its_my_birthday');
    expect(pa.amount).toBe(2);
    expect(pa.targetPlayerIds).toEqual(['p2', 'p3']);
  });
});

describe('Double the Rent (GAME_RULES §7.13)', () => {
  it('cannot be played on its own', () => {
    const g = newGame(2);
    const dtr = act('double_the_rent', 1);
    g.setHand('p1', [dtr]);
    expect(g.engine.playCard('p1', dtr.id)).toEqual({
      error: 'Double the Rent must be played alongside a Rent card',
    });
    expect(g.state().actionsRemaining).toBe(3);
  });

  it('doubles rent with one DTR (2 actions) and quadruples with two stacked (3 actions)', () => {
    // One DTR: base 2 -> 4, costs 2 actions
    const g = newGame(2);
    g.setProperties('p1', [setOf('brown', [prop('brown'), prop('brown')])]);
    const rc = rentFor('brown');
    const dtr = act('double_the_rent', 1);
    g.setHand('p1', [rc, dtr]);
    expect(g.engine.playCard('p1', rc.id, { color: 'brown', doubleTheRentCardIds: [dtr.id] })).toEqual({});
    expect(g.state().pendingAction?.amount).toBe(4);
    expect(g.state().pendingAction?.baseAmount).toBe(2);
    expect(g.state().actionsRemaining).toBe(1); // 3 - (1 rent + 1 DTR)
    expect(g.engine.getFullDiscardPile().map(c => c.id)).toContain(dtr.id);

    // Two DTRs: base 2 -> 8, costs all 3 actions
    const g2 = newGame(2);
    g2.setProperties('p1', [setOf('brown', [prop('brown'), prop('brown')])]);
    const rc2 = rentFor('brown');
    const dtr1 = act('double_the_rent', 1);
    const dtr2 = act('double_the_rent', 1);
    g2.setHand('p1', [rc2, dtr1, dtr2]);
    g2.engine.playCard('p1', rc2.id, { color: 'brown', doubleTheRentCardIds: [dtr1.id, dtr2.id] });
    expect(g2.state().pendingAction?.amount).toBe(8);
    expect(g2.state().actionsRemaining).toBe(0);
  });

  it('validates action count and DTR ownership before removing any card', () => {
    const g = newGame(2);
    g.setProperties('p1', [setOf('brown', [prop('brown'), prop('brown')])]);
    const rc = rentFor('brown');
    const dtr1 = act('double_the_rent', 1);
    const dtr2 = act('double_the_rent', 1);
    const banked = money(1);
    g.setHand('p1', [rc, dtr1, dtr2, banked]);
    g.engine.playCard('p1', banked.id, { asMoney: true }); // 2 actions left
    // Rent + 2 DTR needs 3 actions, only 2 remain
    expect(g.engine.playCard('p1', rc.id, {
      color: 'brown', doubleTheRentCardIds: [dtr1.id, dtr2.id],
    })).toEqual({ error: 'Not enough actions: need 3, have 2' });
    // Unknown DTR id
    expect(g.engine.playCard('p1', rc.id, {
      color: 'brown', doubleTheRentCardIds: ['t_nonexistent'],
    })).toEqual({ error: 'Double the Rent card not found in hand' });
    // Nothing was removed from the hand by the rejected plays
    expect(g.hand('p1').map(c => c.id).sort()).toEqual([rc.id, dtr1.id, dtr2.id].sort());
    expect(g.state().actionsRemaining).toBe(2);
  });
});

describe('Just Say No (GAME_RULES §7.16)', () => {
  it('cannot be played as a normal action but can be banked as money', () => {
    const g = newGame(2);
    const jsn = act('just_say_no', 4);
    g.setHand('p1', [jsn]);
    expect(g.engine.playCard('p1', jsn.id)).toEqual({
      error: 'Just Say No can only be used in response to actions against you (or bank it as money)',
    });
    expect(g.engine.playCard('p1', jsn.id, { asMoney: true })).toEqual({});
    expect(g.bank('p1').map(c => c.id)).toContain(jsn.id);
  });
});
