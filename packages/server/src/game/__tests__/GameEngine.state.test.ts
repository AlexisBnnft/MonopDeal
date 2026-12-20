import { describe, it, expect } from 'vitest';
import type { AnyCard } from '@monopoly-deal/shared';
import { GameEngine } from '../GameEngine.js';
import {
  makeEngine, giveBank, giveSet, giveOrphans,
  money, prop, action,
} from './helpers.js';

const NO_TIMERS = { turnTimeoutMs: 0, respondTimeoutMs: 0 };

describe('getState(viewerId) — confidentialité de la banque (règle 6.1)', () => {
  it('banque pleine pour le viewer, masquée pour les autres avec bankTotal/bankCount', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const a1 = money(5);
    const a2 = money(3);
    const b1 = money(4);
    giveBank(raw, 'A', [a1, a2]);
    giveBank(raw, 'B', [b1]);

    const stA = engine.getState('A');
    const pa = stA.players.find(p => p.id === 'A')!;
    const pb = stA.players.find(p => p.id === 'B')!;
    const pc = stA.players.find(p => p.id === 'C')!;

    // Viewer : banque pleine + totaux
    expect(pa.bank.map(c => c.id)).toEqual([a1.id, a2.id]);
    expect(pa.bankTotal).toBe(8);
    expect(pa.bankCount).toBe(2);

    // Adversaires : banque vide mais totaux remplis
    expect(pb.bank).toEqual([]);
    expect(pb.bankTotal).toBe(4);
    expect(pb.bankCount).toBe(1);
    expect(pc.bank).toEqual([]);
    expect(pc.bankTotal).toBe(0);
    expect(pc.bankCount).toBe(0);

    // Vue de B : sa propre banque est pleine, celle de A masquée
    const stB = engine.getState('B');
    expect(stB.players.find(p => p.id === 'B')!.bank.map(c => c.id)).toEqual([b1.id]);
    expect(stB.players.find(p => p.id === 'A')!.bank).toEqual([]);
    expect(stB.players.find(p => p.id === 'A')!.bankTotal).toBe(8);
  });

  it('orphelins et propertySets visibles pour tous', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    const house = action('house', 3);
    giveOrphans(raw, 'B', [house]);
    giveSet(raw, 'B', 'brown', [prop('brown'), prop('brown')]);

    const stA = engine.getState('A'); // A observe B
    const pb = stA.players.find(p => p.id === 'B')!;

    expect(pb.orphans.map(c => c.id)).toContain(house.id);
    expect(pb.propertySets.length).toBe(1);
    expect(pb.propertySets[0].color).toBe('brown');
    expect(pb.propertySets[0].isComplete).toBe(true);
  });

  it('expose discardPileCount, turnEndsAt et les nouveaux champs du contrat', () => {
    const { engine, raw } = makeEngine(NO_TIMERS);
    raw.discardPile = [money(1), money(2), money(3), money(4)];

    const st = engine.getState('A');

    expect(st.discardPileCount).toBe(4);
    expect(st.discardPile.length).toBe(3);
    expect(st.turnEndsAt).toBeNull(); // timers désactivés
    expect(st.players.every(p => typeof p.bankTotal === 'number' && typeof p.bankCount === 'number')).toBe(true);
    expect(st.players.every(p => Array.isArray(p.orphans))).toBe(true);
  });

  it('turnEndsAt expose la deadline de réponse quand un pendingAction est en cours', () => {
    const { engine, raw } = makeEngine({ turnTimeoutMs: 60000, respondTimeoutMs: 30000 });
    const stBefore = engine.getState('A');
    const turnDeadline = stBefore.turnEndsAt!;
    expect(turnDeadline).not.toBeNull();

    // A joue un Debt Collector sur B -> pendingAction, deadline de réponse
    const dc = action('debt_collector', 3);
    raw.hands.get('A').push(dc);
    raw.drawPile = [money(1), money(1)];
    engine.draw('A');
    expect(engine.playCard('A', dc.id, { targetPlayerId: 'B' }).error).toBeUndefined();

    const stDuring = engine.getState('A');
    expect(stDuring.pendingAction).not.toBeNull();
    expect(stDuring.turnEndsAt).not.toBeNull();
    // deadline de réponse (30s) différente de la deadline de tour (60s)
    expect(stDuring.turnEndsAt!).toBeLessThan(turnDeadline);
  });
});

describe('randomStart — premier joueur tiré au sort (parties contre l\'IA)', () => {
  it('le joueur qui commence est aléatoire et reçoit la pioche d\'ouverture', () => {
    const starters = new Set<number>();
    for (let i = 0; i < 40; i++) {
      const engine = new GameEngine(
        [{ id: 'A', name: 'A' }, { id: 'B', name: 'B' }, { id: 'C', name: 'C' }],
        { turnTimeoutMs: 0, respondTimeoutMs: 0, randomStart: true },
      );
      const raw = engine as any;
      const idx = raw.currentPlayerIndex as number;
      expect(idx).toBeGreaterThanOrEqual(0);
      expect(idx).toBeLessThan(3);
      starters.add(idx);
      // Le joueur tirée a reçu la pioche auto d'ouverture : 7 cartes, les autres 5.
      for (const [j, id] of ['A', 'B', 'C'].entries()) {
        expect(raw.hands.get(id).length).toBe(j === idx ? 7 : 5);
      }
      expect(raw.turnPhase).toBe('action');
    }
    // 40 tirages à 3 joueurs : quasi impossible que ce soit toujours le même.
    expect(starters.size).toBeGreaterThan(1);
  });

  it('sans randomStart, le premier joueur listed commence toujours (défaut)', () => {
    for (let i = 0; i < 5; i++) {
      const engine = new GameEngine(
        [{ id: 'A', name: 'A' }, { id: 'B', name: 'B' }],
        { turnTimeoutMs: 0, respondTimeoutMs: 0 },
      );
      expect((engine as any).currentPlayerIndex).toBe(0);
    }
  });
});
