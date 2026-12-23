import { describe, expect, it } from 'vitest';
import { act, money, newGame, prop, rentCard, wild } from './helpers.js';

describe('turn structure (GAME_RULES §4-5)', () => {
  it('deals 5 cards each, then the first player auto-draws 2 (7 in hand, action phase, 3 actions)', () => {
    const g = newGame(2);
    expect(g.hand('p1')).toHaveLength(7);
    expect(g.hand('p2')).toHaveLength(5);
    const s = g.state();
    expect(s.currentPlayerIndex).toBe(0);
    expect(s.turnPhase).toBe('action');
    expect(s.actionsRemaining).toBe(3);
  });

  it('auto-draws 2 cards at the start of a turn when the hand is not empty', () => {
    const g = newGame(2);
    const before = g.hand('p2').length; // 5
    g.engine.endTurn('p1');
    expect(g.state().currentPlayerIndex).toBe(1);
    expect(g.hand('p2')).toHaveLength(before + 2);
    expect(g.state().turnPhase).toBe('action');
    expect(g.state().actionsRemaining).toBe(3);
  });

  it('auto-draws 5 cards at the start of a turn when the hand is empty', () => {
    const g = newGame(2);
    g.setHand('p2', []);
    g.engine.endTurn('p1');
    expect(g.state().currentPlayerIndex).toBe(1);
    expect(g.hand('p2')).toHaveLength(5);
  });

  it('reshuffles the discard pile into the draw pile when the draw pile is empty', () => {
    const g = newGame(2);
    g.setHand('p2', []);
    g.setDrawPile([]);
    g.setDiscardPile([money(1), money(2), money(3), money(4), money(5), money(1)]);
    g.engine.endTurn('p1');
    // p2 had an empty hand -> draws 5, sourced from the reshuffled discard pile
    expect(g.hand('p2')).toHaveLength(5);
    expect(g.state().drawPileCount).toBe(1);
  });

  it('allows exactly 3 actions per turn, rejects a 4th play, and resets to 3 on the next turn', () => {
    const g = newGame(2);
    const cards = [money(1), money(2), money(3), money(4)];
    g.setHand('p1', cards);
    g.setHand('p2', [money(1)]);
    for (const c of cards.slice(0, 3)) {
      expect(g.engine.playCard('p1', c.id)).toEqual({});
    }
    expect(g.state().actionsRemaining).toBe(0);
    expect(g.engine.playCard('p1', cards[3].id)).toEqual({ error: 'No actions remaining' });
    // The rejected card is still in hand
    expect(g.hand('p1').map(c => c.id)).toContain(cards[3].id);
    // Turn comes back around -> actions reset
    g.engine.endTurn('p1');
    g.engine.endTurn('p2');
    expect(g.state().currentPlayerIndex).toBe(0);
    expect(g.state().actionsRemaining).toBe(3);
  });

  it('enters the discard phase when the hand exceeds 7 at end of turn, and advances after discarding down to 7', () => {
    const g = newGame(2);
    const cards = Array.from({ length: 8 }, () => money(1));
    g.setHand('p1', cards);
    g.engine.endTurn('p1');
    expect(g.state().turnPhase).toBe('discard');
    expect(g.state().currentPlayerIndex).toBe(0);
    // Cannot play cards during the discard phase
    expect(g.engine.playCard('p1', cards[0].id)).toEqual({ error: 'Draw cards first' });
    g.engine.discard('p1', [cards[0].id]);
    expect(g.hand('p1')).toHaveLength(7);
    expect(g.state().currentPlayerIndex).toBe(1);
    expect(g.state().turnPhase).toBe('action');
  });

  it('supports partial discards, advances only at 7 cards, and validates the discard phase', () => {
    const g = newGame(2);
    // Discarding outside the discard phase is rejected
    g.setHand('p1', [money(1)]);
    expect(g.engine.discard('p1', [g.hand('p1')[0].id])).toEqual({ error: 'Not in discard phase' });
    const cards = Array.from({ length: 10 }, () => money(1));
    g.setHand('p1', cards);
    g.engine.endTurn('p1');
    expect(g.state().turnPhase).toBe('discard');
    // Discarding a card not in hand is rejected (no state change)
    expect(g.engine.discard('p1', ['t_nonexistent'])).toEqual({
      error: 'Card t_nonexistent not in hand',
    });
    expect(g.hand('p1')).toHaveLength(10);
    g.engine.discard('p1', [cards[0].id, cards[1].id]);
    expect(g.hand('p1')).toHaveLength(8);
    expect(g.state().turnPhase).toBe('discard');
    expect(g.state().currentPlayerIndex).toBe(0); // still p1's turn
    g.engine.discard('p1', [cards[2].id]);
    expect(g.hand('p1')).toHaveLength(7);
    expect(g.state().currentPlayerIndex).toBe(1);
  });

  it('validates turn ownership and hand membership on playCard', () => {
    const g = newGame(2);
    const c = money(1);
    g.setHand('p1', [c]);
    expect(g.engine.playCard('p2', c.id)).toEqual({ error: 'Not your turn' });
    expect(g.engine.playCard('p1', 't_nonexistent')).toEqual({ error: 'Card not in hand' });
    expect(g.engine.endTurn('p2')).toEqual({ error: 'Not your turn' });
  });

  it('banks money, action and rent cards played with asMoney, but never property cards', () => {
    const g = newGame(2);
    const p = prop('brown', 1);
    const w = wild(['red', 'yellow'], 3);
    const m = money(5);
    const a = act('pass_go', 1);
    const r = rentCard(['brown', 'light_blue'], 1);
    g.setHand('p1', [p, w, m, a, r]);
    // Property (and wildcard) cards cannot be banked — rejected without consuming an action
    expect(g.engine.playCard('p1', p.id, { asMoney: true })).toEqual({
      error: 'Property cards cannot be banked',
    });
    expect(g.engine.playCard('p1', w.id, { asMoney: true })).toEqual({
      error: 'Property cards cannot be banked',
    });
    expect(g.state().actionsRemaining).toBe(3);
    expect(g.engine.playCard('p1', m.id, { asMoney: true })).toEqual({});
    expect(g.engine.playCard('p1', a.id, { asMoney: true })).toEqual({});
    expect(g.engine.playCard('p1', r.id, { asMoney: true })).toEqual({});
    expect(g.bank('p1').map(c => c.id)).toEqual([m.id, a.id, r.id]);
    expect(g.hand('p1').map(c => c.id)).toEqual([p.id, w.id]);
  });
});
