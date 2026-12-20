import { describe, expect, it } from 'vitest';
import { buildDeck } from '../src/game/deck.js';
import type { ActionType, PropertyColor } from '@monopoly-deal/shared';

const deck = buildDeck();

const countBy = <T>(arr: T[], fn: (x: T) => string): Record<string, number> => {
  const out: Record<string, number> = {};
  for (const x of arr) {
    const k = fn(x);
    out[k] = (out[k] ?? 0) + 1;
  }
  return out;
};

describe('deck composition (GAME_RULES §2)', () => {
  it('builds 106 playable cards (110-card deck minus the 4 quick-start rule cards removed before play), each with a unique id', () => {
    expect(deck).toHaveLength(106);
    expect(new Set(deck.map(c => c.id)).size).toBe(deck.length);
  });

  it('has 20 money cards with the spec denomination counts', () => {
    const moneyCards = deck.filter(c => c.type === 'money');
    expect(moneyCards).toHaveLength(20);
    expect(countBy(moneyCards, c => String(c.value))).toEqual({
      '1': 6, '2': 5, '3': 3, '4': 3, '5': 2, '10': 1,
    });
  });

  it('has 34 action cards with the spec per-type counts', () => {
    const actions = deck.filter(c => c.type === 'action');
    expect(actions).toHaveLength(34);
    const expected: Record<ActionType, number> = {
      pass_go: 10,
      deal_breaker: 2,
      just_say_no: 3,
      sly_deal: 3,
      forced_deal: 3,
      debt_collector: 3,
      its_my_birthday: 3,
      house: 3,
      hotel: 2,
      double_the_rent: 2,
    };
    expect(countBy(actions, c => (c as { actionType: ActionType }).actionType)).toEqual(expected);
  });

  it('has 13 rent cards: 3 wild + 2 of each dual-color pair', () => {
    const rents = deck.filter(c => c.type === 'rent');
    expect(rents).toHaveLength(13);
    const wild = rents.filter(c => (c as { colors: unknown }).colors === 'all');
    expect(wild).toHaveLength(3);
    const duals = countBy(
      rents.filter(c => (c as { colors: unknown }).colors !== 'all'),
      c => ([...(c as { colors: string[] }).colors].sort().join('/')),
    );
    expect(Object.values(duals).every(n => n === 2)).toBe(true);
    expect(Object.keys(duals)).toHaveLength(5);
  });

  it('has 28 property cards with the spec per-color counts', () => {
    const props = deck.filter(c => c.type === 'property');
    expect(props).toHaveLength(28);
    const expected: Record<PropertyColor, number> = {
      brown: 2, blue: 2, utility: 2,
      green: 3, yellow: 3, red: 3, orange: 3, pink: 3, light_blue: 3,
      railroad: 4,
    };
    expect(countBy(props, c => (c as { color: PropertyColor }).color)).toEqual(expected);
  });

  it('has 11 property wildcards: 2 multicolor + spec 2-color counts', () => {
    const wildcards = deck.filter(c => c.type === 'property_wildcard');
    expect(wildcards).toHaveLength(11);
    const all = wildcards.filter(c => (c as { colors: unknown }).colors === 'all');
    expect(all).toHaveLength(2);
    const duals = countBy(
      wildcards.filter(c => (c as { colors: unknown }).colors !== 'all'),
      c => ([...(c as { colors: string[] }).colors].sort().join('/')),
    );
    expect(duals).toEqual({
      'green/railroad': 1,
      'light_blue/railroad': 1,
      'brown/light_blue': 1,
      'orange/pink': 2,
      'red/yellow': 2,
      'railroad/utility': 1,
      'blue/green': 1,
    });
    // Multicolor wildcards have no monetary value
    expect(all.every(c => c.value === 0)).toBe(true);
  });
});
