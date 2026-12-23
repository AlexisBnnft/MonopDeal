import { describe, expect, it } from 'vitest';
import {
  act, money, newGame, prop, rentFor, setOf, wild,
} from './helpers.js';

describe('payments (GAME_RULES §8)', () => {
  it('moves banked money from the payer to the collector when rent is accepted', () => {
    const g = newGame(2);
    g.setProperties('p1', [setOf('brown', [prop('brown'), prop('brown')])]); // rent 2
    const rc = rentFor('brown');
    g.setHand('p1', [rc]);
    const payment = money(2);
    g.setBank('p2', [payment]);
    g.engine.playCard('p1', rc.id, { color: 'brown' });
    expect(g.state().pendingAction?.amount).toBe(2);
    expect(g.engine.respond('p2', true, [payment.id])).toEqual({});
    expect(g.bank('p1').map(c => c.id)).toContain(payment.id);
    expect(g.bank('p2')).toHaveLength(0);
    expect(g.state().pendingAction).toBeNull(); // single target -> resolved
  });

  it('enforces minimum payment: must pay as much as you can', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    g.setHand('p1', [dc]);
    const m3 = money(3);
    const m5 = money(5);
    g.setBank('p2', [m3, m5]); // 8M on the table, owes 5M
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    // Paying only 3M while able to pay more is rejected
    expect(g.engine.respond('p2', true, [m3.id])).toEqual({
      error: 'You must pay as much as you can',
    });
    // Paying everything (8M >= 5M owed) is accepted; overpayment is kept
    expect(g.engine.respond('p2', true, [m3.id, m5.id])).toEqual({});
    expect(g.bank('p1').map(c => c.id).sort()).toEqual([m3.id, m5.id].sort());
    expect(g.bank('p2')).toHaveLength(0);
  });

  it('forgives the remaining debt when the payer cannot cover the full amount', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    g.setHand('p1', [dc]);
    const m3 = money(3);
    g.setBank('p2', [m3]); // only 3M on the table, owes 5M
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.respond('p2', true, [m3.id])).toEqual({});
    expect(g.bank('p1').map(c => c.id)).toContain(m3.id);
    expect(g.state().pendingAction).toBeNull();
  });

  it('keeps overpayment with no change given', () => {
    const g = newGame(2);
    const bday = act('its_my_birthday', 2);
    g.setHand('p1', [bday]);
    const m5 = money(5);
    g.setBank('p2', [m5]); // owes 2M, pays 5M
    g.engine.playCard('p1', bday.id);
    expect(g.engine.respond('p2', true, [m5.id])).toEqual({});
    expect(g.bank('p1').map(c => c.id)).toContain(m5.id);
  });

  it('requires selecting payment cards, and auto-resolves when there is nothing to pay with', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    g.setHand('p1', [dc]);
    const m5 = money(5);
    g.setBank('p2', [m5]);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.respond('p2', true)).toEqual({ error: 'Must select cards to pay with' });

    const g2 = newGame(2);
    const dc2 = act('debt_collector', 3);
    g2.setHand('p1', [dc2]);
    g2.setBank('p2', []);
    g2.setProperties('p2', []);
    g2.engine.playCard('p1', dc2.id, { targetPlayerId: 'p2' });
    expect(g2.engine.respond('p2', true)).toEqual({}); // nothing on the table -> pays nothing
    expect(g2.state().pendingAction).toBeNull();
    expect(g2.bank('p1')).toHaveLength(0);
  });

  it('transfers property cards paid as debt into the collector\'s property area', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    g.setHand('p1', [dc]);
    const b1 = prop('brown', 1);
    const m4 = money(4);
    g.setProperties('p2', [setOf('brown', [b1])]);
    g.setBank('p2', [m4]); // total 5M on table, owes 5M
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.respond('p2', true, [b1.id, m4.id])).toEqual({});
    // Property stays property: it lands in p1's property area, not the bank
    expect(g.sets('p1').find(s => s.color === 'brown')?.cards.map(c => c.id)).toContain(b1.id);
    expect(g.bank('p1').map(c => c.id)).toContain(m4.id);
    expect(g.sets('p2')).toHaveLength(0);
    expect(g.bank('p2')).toHaveLength(0);
  });

  it('rejects paying with a multicolor wildcard (0M value) and excludes it from table value', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    g.setHand('p1', [dc]);
    const wc = wild('all', 0);
    const m5 = money(5);
    g.setProperties('p2', [setOf('green', [wc])]);
    g.setBank('p2', [m5]);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.respond('p2', true, [wc.id, m5.id])).toEqual({
      error: 'Multicolor wildcards cannot be used for payment',
    });
    // Paying with just the money is fine
    expect(g.engine.respond('p2', true, [m5.id])).toEqual({});

    // A multicolor wildcard alone counts as 0M of table value -> "nothing to pay"
    const g2 = newGame(2);
    const dc2 = act('debt_collector', 3);
    g2.setHand('p1', [dc2]);
    const wc2 = wild('all', 0);
    g2.setProperties('p2', [setOf('green', [wc2])]);
    g2.setBank('p2', []);
    g2.engine.playCard('p1', dc2.id, { targetPlayerId: 'p2' });
    expect(g2.engine.respond('p2', true)).toEqual({});
    expect(g2.state().pendingAction).toBeNull();
    expect(g2.bank('p1')).toHaveLength(0);
  });
});

describe('Just Say No chains (GAME_RULES §7.16, §15.3)', () => {
  it('rejects JSN refusals and counters when the player holds no Just Say No', () => {
    // Target cannot refuse without a JSN
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    g.setHand('p1', [dc]);
    g.setHand('p2', []);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.respond('p2', false)).toEqual({
      error: 'You need a Just Say No card to refuse',
    });
    // Source cannot counter without a JSN
    const g2 = newGame(2);
    const dc2 = act('debt_collector', 3);
    const jsn = act('just_say_no', 4);
    g2.setHand('p1', [dc2]); // no JSN for p1
    g2.setHand('p2', [jsn]);
    g2.engine.playCard('p1', dc2.id, { targetPlayerId: 'p2' });
    g2.engine.respond('p2', false);
    expect(g2.engine.respond('p1', true)).toEqual({
      error: 'You need a Just Say No card to counter',
    });
  });

  it('cancels the action when the target says JSN and the source declines to counter', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    const jsn = act('just_say_no', 4);
    g.setHand('p1', [dc]);
    g.setHand('p2', [jsn]);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.respond('p2', false)).toEqual({});
    const chain = g.state().pendingAction?.jsnChain;
    expect(chain?.actionCancelled).toBe(true);
    expect(chain?.awaitingCounterFrom).toBe('p1');
    expect(g.hand('p2')).toHaveLength(0); // JSN consumed
    expect(g.engine.getFullDiscardPile().map(c => c.id)).toContain(jsn.id);
    // Source declines to counter -> action stays cancelled, target pays nothing
    expect(g.engine.respond('p1', false)).toEqual({});
    expect(g.state().pendingAction).toBeNull();
    expect(g.bank('p1')).toHaveLength(0);
  });

  it('re-enables the action when the source counters with its own JSN', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    const jsnA = act('just_say_no', 4);
    const jsnB = act('just_say_no', 4);
    const m5 = money(5);
    g.setHand('p1', [dc, jsnA]);
    g.setHand('p2', [jsnB]);
    g.setBank('p2', [m5]);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    g.engine.respond('p2', false); // cancelled, awaiting p1
    expect(g.engine.respond('p1', true)).toEqual({}); // p1 counters with JSN
    const chain = g.state().pendingAction?.jsnChain;
    expect(chain?.actionCancelled).toBe(false);
    expect(chain?.awaitingCounterFrom).toBe('p2');
    // Target declines to counter again -> action stands, target must still pay
    expect(g.engine.respond('p2', false)).toEqual({});
    expect(g.state().pendingAction).not.toBeNull();
    expect(g.engine.respond('p2', true, [m5.id])).toEqual({});
    expect(g.bank('p1').map(c => c.id)).toContain(m5.id);
    expect(g.state().pendingAction).toBeNull();
  });

  it('supports multi-level JSN counter chains', () => {
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    const jsnA = act('just_say_no', 4);
    const jsnB = act('just_say_no', 4);
    const jsnC = act('just_say_no', 4);
    g.setHand('p1', [dc, jsnA]);
    g.setHand('p2', [jsnB, jsnC]);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    g.engine.respond('p2', false); // p2 JSN -> cancelled, awaiting p1
    g.engine.respond('p1', true);  // p1 counter -> stands, awaiting p2
    g.engine.respond('p2', true);  // p2 counter -> cancelled, awaiting p1
    expect(g.state().pendingAction?.jsnChain?.actionCancelled).toBe(true);
    expect(g.state().pendingAction?.jsnChain?.awaitingCounterFrom).toBe('p1');
    g.engine.respond('p1', false); // p1 declines -> stays cancelled
    expect(g.state().pendingAction).toBeNull();
    expect(g.bank('p1')).toHaveLength(0); // p2 never paid
    // All three JSN cards were consumed into the discard pile
    const discarded = g.engine.getFullDiscardPile().map(c => c.id);
    expect(discarded).toContain(jsnA.id);
    expect(discarded).toContain(jsnB.id);
    expect(discarded).toContain(jsnC.id);
  });

  it('negates a multi-target action only for the player who said JSN', () => {
    const g = newGame(3);
    const bday = act('its_my_birthday', 2);
    const jsn = act('just_say_no', 4);
    const m2 = money(2);
    g.setHand('p1', [bday]);
    g.setHand('p2', [jsn]);
    g.setBank('p3', [m2]);
    g.engine.playCard('p1', bday.id); // targets p2 and p3, 2M each
    g.engine.respond('p2', false); // p2 says JSN -> chain awaits p1
    // While the chain is open, other targets cannot respond
    expect(g.engine.respond('p3', true, [m2.id])).toEqual({
      error: 'Waiting for Just Say No chain to resolve',
    });
    g.engine.respond('p1', false); // p1 declines -> p2's payment negated only
    expect(g.state().pendingAction).not.toBeNull(); // p3 still owes
    expect(g.engine.respond('p3', true, [m2.id])).toEqual({});
    expect(g.state().pendingAction).toBeNull();
    expect(g.bank('p1').map(c => c.id)).toEqual([m2.id]); // only p3 paid
  });

  it('blocks other actions while a pending action is unresolved and validates who may respond', () => {
    // Pending action blocks plays and endTurn
    const g = newGame(2);
    const dc = act('debt_collector', 3);
    const m1 = money(1);
    g.setHand('p1', [dc, m1]);
    g.setHand('p2', []);
    g.setBank('p2', []);
    g.engine.playCard('p1', dc.id, { targetPlayerId: 'p2' });
    expect(g.engine.playCard('p1', m1.id)).toEqual({
      error: 'Pending action must be resolved first',
    });
    expect(g.engine.endTurn('p1')).toEqual({
      error: 'Pending action must be resolved first',
    });
    // Resolve (p2 has nothing to pay with) then play normally
    g.engine.respond('p2', true);
    expect(g.state().pendingAction).toBeNull();
    expect(g.engine.playCard('p1', m1.id, { asMoney: true })).toEqual({});

    // Only targets may respond, and only once
    const g2 = newGame(3);
    const dc2 = act('debt_collector', 3);
    g2.setHand('p1', [dc2]);
    g2.setBank('p2', [money(5)]);
    g2.engine.playCard('p1', dc2.id, { targetPlayerId: 'p2' });
    expect(g2.engine.respond('p3', true, [])).toEqual({
      error: 'Not your action to respond to',
    });
    g2.engine.respond('p2', true, [g2.bank('p2')[0].id]);
    expect(g2.state().pendingAction).toBeNull(); // single target -> fully resolved
    expect(g2.engine.respond('p2', true, [])).toEqual({ error: 'No pending action' });
  });
});
