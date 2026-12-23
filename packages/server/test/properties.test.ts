import { describe, expect, it } from 'vitest';
import { RENT_VALUES, SET_SIZE, type PropertyColor } from '@monopoly-deal/shared';
import {
  act, newGame, prop, rentCard, rentFor, setOf, wild,
} from './helpers.js';

describe('property sets & rent values (GAME_RULES §3, §9)', () => {
  it('groups played properties into color sets and completes a set at the spec size', () => {
    const g = newGame(2);
    const b1 = prop('brown'), b2 = prop('brown'), g1 = prop('green');
    g.setHand('p1', [b1, b2, g1]);
    g.engine.playCard('p1', b1.id);
    g.engine.playCard('p1', g1.id);
    let sets = g.sets('p1');
    expect(sets.find(s => s.color === 'brown')?.isComplete).toBe(false);
    expect(sets.find(s => s.color === 'green')?.isComplete).toBe(false);
    g.engine.playCard('p1', b2.id);
    sets = g.sets('p1');
    expect(sets.find(s => s.color === 'brown')?.isComplete).toBe(true);
    expect(SET_SIZE.brown).toBe(2);
  });

  it('charges the spec rent value for every color/count combination', () => {
    const cases: { color: PropertyColor; count: number; expected: number }[] = [
      { color: 'brown', count: 1, expected: 1 },
      { color: 'brown', count: 2, expected: 2 },
      { color: 'blue', count: 2, expected: 8 },
      { color: 'green', count: 3, expected: 7 },
      { color: 'railroad', count: 1, expected: 1 },
      { color: 'railroad', count: 4, expected: 4 },
      { color: 'red', count: 3, expected: 6 },
      { color: 'utility', count: 2, expected: 2 },
    ];
    for (const { color, count, expected } of cases) {
      expect(RENT_VALUES[color][count - 1]).toBe(expected);
      const g = newGame(2);
      const cards = Array.from({ length: count }, () => prop(color));
      g.setProperties('p1', [setOf(color, cards)]);
      const rc = rentFor(color);
      g.setHand('p1', [rc]);
      expect(g.engine.playCard('p1', rc.id, { color })).toEqual({});
      expect(g.state().pendingAction?.type).toBe('rent');
      expect(g.state().pendingAction?.amount).toBe(expected);
    }
  });

  it('validates rent: the card must cover the color and the player must own that color', () => {
    const g = newGame(2);
    g.setProperties('p1', [setOf('brown', [prop('brown')])]);
    const wrongCard = rentCard(['red', 'yellow']);
    const noProperty = rentFor('green');
    g.setHand('p1', [wrongCard, noProperty]);
    expect(g.engine.playCard('p1', wrongCard.id, { color: 'brown' })).toEqual({
      error: "This rent card can't be used for brown",
    });
    expect(g.engine.playCard('p1', noProperty.id, { color: 'green' })).toEqual({
      error: 'You have no green properties',
    });
    expect(g.state().actionsRemaining).toBe(3); // rejections consume nothing
  });

  it('dual-color rent targets all opponents; wild rent targets only the chosen opponent', () => {
    const g = newGame(3);
    g.setProperties('p1', [setOf('brown', [prop('brown'), prop('brown')])]);
    const dual = rentCard(['brown', 'light_blue']);
    const wildRent = rentCard('all', 3);
    g.setHand('p1', [dual, wildRent]);
    g.engine.playCard('p1', dual.id, { color: 'brown' });
    expect(g.state().pendingAction?.targetPlayerIds).toEqual(['p2', 'p3']);
    // Resolve (both targets have nothing on the table) so the next play is allowed
    g.engine.respond('p2', true, []);
    g.engine.respond('p3', true, []);
    expect(g.state().pendingAction).toBeNull();

    // Wild rent without a target is rejected before the card leaves the hand
    expect(g.engine.playCard('p1', wildRent.id, { color: 'brown' })).toEqual({
      error: 'Wild rent requires selecting a target player',
    });
    expect(g.hand('p1').map(c => c.id)).toContain(wildRent.id);
    g.engine.playCard('p1', wildRent.id, { color: 'brown', targetPlayerId: 'p3' });
    expect(g.state().pendingAction?.targetPlayerIds).toEqual(['p3']);
  });
});

describe('house & hotel rules (GAME_RULES §7.14-7.15)', () => {
  it('house: requires a complete non-railroad/utility set without a house, adds +3M rent', () => {
    const g = newGame(2);
    const green = [prop('green'), prop('green'), prop('green')];
    const railroad = Array.from({ length: 4 }, () => prop('railroad'));
    g.setProperties('p1', [
      setOf('green', green),
      setOf('brown', [prop('brown')]), // incomplete
      setOf('railroad', railroad),
    ]);
    const h1 = act('house', 3);
    const h2 = act('house', 3);
    g.setHand('p1', [h1, h2]);
    expect(g.engine.playCard('p1', h1.id, { color: 'brown' })).toEqual({
      error: 'Need a complete set without a house',
    });
    expect(g.engine.playCard('p1', h1.id, { color: 'railroad' })).toEqual({
      error: 'Cannot place House on Railroad or Utility sets',
    });
    expect(g.engine.playCard('p1', h1.id, { color: 'green' })).toEqual({});
    const greenSet = g.sets('p1').find(s => s.color === 'green')!;
    expect(greenSet.hasHouse).toBe(true);
    // The house card lives on the set but does not count toward the property count
    expect(greenSet.cards).toHaveLength(4);
    // A second house on the same set is rejected
    expect(g.engine.playCard('p1', h2.id, { color: 'green' })).toEqual({
      error: 'Need a complete set without a house',
    });
    // Rent with house: base 7 + 3
    const rc = rentFor('green');
    g.setHand('p1', [rc]);
    g.engine.playCard('p1', rc.id, { color: 'green' });
    expect(g.state().pendingAction?.amount).toBe(10);
  });

  it('hotel: requires a complete set that already has a house, stacks +4M on top', () => {
    const g = newGame(2);
    const blue = [prop('blue'), prop('blue')];
    const railroad = Array.from({ length: 4 }, () => prop('railroad'));
    g.setProperties('p1', [
      setOf('blue', blue),
      setOf('railroad', railroad, { hasHouse: true }),
    ]);
    const hotel = act('hotel', 4);
    const house = act('house', 3);
    g.setHand('p1', [hotel, house]);
    // No house yet -> hotel rejected; railroad/utility always rejected
    expect(g.engine.playCard('p1', hotel.id, { color: 'blue' })).toEqual({
      error: 'Need a complete set with a house',
    });
    expect(g.engine.playCard('p1', hotel.id, { color: 'railroad' })).toEqual({
      error: 'Cannot place Hotel on Railroad or Utility sets',
    });
    g.engine.playCard('p1', house.id, { color: 'blue' });
    g.engine.playCard('p1', hotel.id, { color: 'blue' });
    const set = g.sets('p1').find(s => s.color === 'blue')!;
    expect(set.hasHouse).toBe(true);
    expect(set.hasHotel).toBe(true);
    // Second hotel rejected
    const hotel2 = act('hotel', 4);
    g.setHand('p1', [hotel2]);
    expect(g.engine.playCard('p1', hotel2.id, { color: 'blue' })).toEqual({
      error: 'Need a complete set with a house',
    });
    // Rent: base 8 + 3 (house) + 4 (hotel) = 15
    const rc = rentFor('blue');
    g.setHand('p1', [rc]);
    g.engine.playCard('p1', rc.id, { color: 'blue' });
    expect(g.state().pendingAction?.amount).toBe(15);
  });
});

describe('property wildcards (GAME_RULES §7.3-7.4)', () => {
  it('2-color wildcard: places on either printed color, rejects others, counts toward completion', () => {
    const g = newGame(2);
    const wc = wild(['red', 'yellow'], 3);
    const b1 = prop('brown');
    const wcBrown = wild(['light_blue', 'brown'], 1);
    g.setHand('p1', [wc, b1, wcBrown]);
    expect(g.engine.playCard('p1', wc.id, { color: 'blue' })).toEqual({
      error: 'Invalid color for this wildcard',
    });
    expect(g.engine.playCard('p1', wc.id, { color: 'yellow' })).toEqual({});
    expect(g.sets('p1').find(s => s.color === 'yellow')?.cards.map(c => c.id)).toContain(wc.id);
    // A wildcard completes a set together with a plain property
    g.engine.playCard('p1', b1.id);
    g.engine.playCard('p1', wcBrown.id, { color: 'brown' });
    expect(g.sets('p1').find(s => s.color === 'brown')?.isComplete).toBe(true);
  });

  it('multicolor wildcard takes any color but has 0M value', () => {
    const g = newGame(2);
    const wc = wild('all', 0);
    g.setHand('p1', [wc]);
    expect(wc.value).toBe(0);
    expect(g.engine.playCard('p1', wc.id, { color: 'green' })).toEqual({});
    expect(g.sets('p1').find(s => s.color === 'green')?.cards.map(c => c.id)).toContain(wc.id);
  });
});

describe('rearrange rules (GAME_RULES §10)', () => {
  it('moves a wildcard between own sets during your own turn only, free of action cost', () => {
    const g = newGame(2);
    const wc = wild(['red', 'yellow'], 3);
    const red = prop('red');
    const yellow = prop('yellow');
    g.setProperties('p1', [
      setOf('red', [red, wc]),
      setOf('yellow', [yellow]),
    ]);
    const before = g.state().actionsRemaining;
    expect(g.engine.rearrange('p1', wc.id, 'yellow')).toEqual({});
    expect(g.state().actionsRemaining).toBe(before); // free
    expect(g.sets('p1').find(s => s.color === 'red')?.cards.map(c => c.id)).toEqual([red.id]);
    expect(g.sets('p1').find(s => s.color === 'yellow')?.cards.map(c => c.id)).toContain(wc.id);
    // Not allowed during another player's turn
    g.setHand('p1', []);
    g.engine.endTurn('p1');
    expect(g.state().currentPlayerIndex).toBe(1);
    expect(g.engine.rearrange('p1', wc.id, 'red')).toEqual({ error: 'Not your turn' });
  });

  it('rejects rearranging to an invalid color, the same color, a non-wildcard, or a missing card', () => {
    const g = newGame(2);
    const wc = wild(['red', 'yellow'], 3);
    const red = prop('red');
    g.setProperties('p1', [setOf('red', [red, wc])]);
    expect(g.engine.rearrange('p1', wc.id, 'blue')).toEqual({
      error: 'Invalid color for this wildcard',
    });
    expect(g.engine.rearrange('p1', wc.id, 'red')).toEqual({
      error: 'Already in that color set',
    });
    expect(g.engine.rearrange('p1', red.id, 'yellow')).toEqual({
      error: 'Only wildcards can be rearranged',
    });
    expect(g.engine.rearrange('p1', 't_nonexistent', 'yellow')).toEqual({
      error: 'Card not found in your properties',
    });
  });
});

describe('win condition (GAME_RULES §5.4)', () => {
  it('wins immediately at 3 complete sets (duplicate colors count separately); 2 sets is not enough', () => {
    // Two complete brown sets on the table, third completed from hand
    const g = newGame(2);
    g.setProperties('p1', [
      setOf('brown', [prop('brown'), prop('brown')]),
      setOf('brown', [prop('brown'), prop('brown')]),
    ]);
    const b1 = prop('brown');
    const b2 = prop('brown');
    g.setHand('p1', [b1, b2]);
    g.engine.playCard('p1', b1.id);
    expect(g.state().winnerId).toBeUndefined();
    g.engine.playCard('p1', b2.id); // completes a third brown set
    expect(g.state().winnerId).toBe('p1');
    expect(g.state().phase).toBe('finished');
    // Game over blocks further actions
    expect(g.engine.playCard('p1', b1.id)).toEqual({ error: 'Game is over' });
    expect(g.engine.endTurn('p1')).toEqual({ error: 'Game is over' });

    // Only 2 complete sets -> no win
    const g2 = newGame(2);
    g2.setProperties('p1', [
      setOf('brown', [prop('brown'), prop('brown')]),
      setOf('blue', [prop('blue'), prop('blue')]),
      setOf('green', [prop('green')]), // incomplete
    ]);
    const g2card = prop('green');
    g2.setHand('p1', [g2card]);
    g2.engine.playCard('p1', g2card.id);
    expect(g2.state().winnerId).toBeUndefined();
    expect(g2.state().phase).toBe('playing');
  });
});
