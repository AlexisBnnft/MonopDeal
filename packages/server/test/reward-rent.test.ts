/**
 * Tests du fix reward loyer : le bonus rentCollected est payé à la COLLECTE
 * réelle (rentCollection), plus au play-time (rewardAgentChoose).
 * Régression directe de l'observation utilisateur : « une IA a joué un loyer
 * tour 1 alors qu'aucun adversaire n'avait d'argent » — avant le fix, ce play
 * rapportait +0.015 quand même.
 */

import { describe, expect, it } from 'vitest';
import type { AnyCard, GameState, Player } from '@monopoly-deal/shared';
import { RewardTracker, REWARD } from '../../ai/src/worker/rewards.js';
import type { DecisionPoint } from '../src/game/ai/decisions/types.js';

function rentCard(id: string): AnyCard {
  return { id, type: 'rent', name: 'Loyer', description: '', value: 1, colors: ['red', 'blue'] };
}

function makePlayer(id: string, partial: Partial<Player> = {}): Player {
  return {
    id, name: id, handCount: 0, bank: [], bankTotal: 0, bankCount: 0,
    orphans: [], propertySets: [], connected: true, ...partial,
  };
}

function makeState(players: Player[]): GameState {
  return {
    players,
    currentPlayerIndex: 0,
    actionsRemaining: 3,
    turnPhase: 'action',
    drawPileCount: 50,
    discardPileCount: 0,
    discardPile: [],
    phase: 'playing',
    turnNumber: 1,
    turnEndsAt: null,
    pendingAction: null,
  };
}

describe('reward loyer : payé à la collecte réelle', () => {
  it('rentCollection est proportionnel à la collecte, plafonné à ×2 (DTR)', () => {
    const t = new RewardTracker('p0');
    expect(t.rentCollection(0, 4)).toBe(0);                                   // rien encaissé → 0
    expect(t.accumulated).toBe(0);
    expect(t.rentCollection(2, 4)).toBeCloseTo(REWARD.rentCollected * 0.5);  // moitié encaissée
    expect(t.rentCollection(4, 4)).toBeCloseTo(REWARD.rentCollected);        // plein montant
    expect(t.rentCollection(8, 4)).toBeCloseTo(REWARD.rentCollected * 2);    // DTR plein → ×2
    expect(t.rentCollection(12, 4)).toBeCloseTo(REWARD.rentCollected * 2);  // overpayment plafonné à ×2
    expect(t.rentCollection(5, 0)).toBe(0);                                  // guard baseAmount = 0
  });

  it('rewardAgentChoose ne paie PLUS un loyer au play-time (loyer tour 1 vs banques vides)', () => {
    const tracker = new RewardTracker('p0');
    const rent = rentCard('rent1');
    const state = makeState([makePlayer('p0'), makePlayer('p1', { handCount: 5, bankTotal: 0, bankCount: 0 })]);
    const before = tracker.snapshot(state, [rent]);
    const dp: DecisionPoint = {
      kind: 'turn-action',
      candidates: [{ index: 1, label: 'play loyer' }],
      mask: new Array<boolean>(128).fill(false),
    };
    // Après le choose : la carte loyer a quitté la main et part en défausse,
    // les adversaires n'ont rien à payer (banques vides).
    tracker.rewardAgentChoose(before, dp, 1, state, [], new Set(['rent1']));
    expect(tracker.accumulated).toBe(0); // avant le fix : +REWARD.rentCollected
  });

  it('rewardAgentChoose garde les autres bonus de play (propriété, action)', () => {
    const tracker = new RewardTracker('p0');
    const prop: AnyCard = { id: 'prop1', type: 'property', name: 'Rouge', description: '', value: 1, color: 'red' };
    const state = makeState([makePlayer('p0'), makePlayer('p1')]);
    const before = tracker.snapshot(state, [prop]);
    const dp: DecisionPoint = { kind: 'turn-action', candidates: [], mask: new Array<boolean>(128).fill(false) };
    // la propriété passe de la main à la table
    const meAfter = makePlayer('p0', { propertySets: [{ id: 's1', color: 'red', cards: [prop], hasHouse: false, hasHotel: false, isComplete: false }] });
    const stateAfter = makeState([meAfter, makePlayer('p1')]);
    tracker.rewardAgentChoose(before, dp, 1, stateAfter, [], new Set());
    expect(tracker.accumulated).toBeCloseTo(REWARD.propertyPlayed);
  });
});
