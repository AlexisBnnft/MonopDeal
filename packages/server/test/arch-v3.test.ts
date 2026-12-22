/**
 * Architecture v3 « candidate-centric » tests (docs/architecture-v3.md).
 *
 * Covers:
 * - encodeV3 dimensions and the candidate/mask invariant
 *   (set(candIdx) == valid mask indices) on real engine decision points;
 * - payment candidate features (overpayment / remaining — the plan's
 *   blocker n°1) on a synthetic payment decision point;
 * - rent-color param amount features on a synthetic param point;
 * - InferNetworkV3 forward: masked softmax, scatter, argmax;
 * - loadPolicyNet v2/v3 dispatch.
 */

import { describe, expect, it } from 'vitest';
import type { AnyCard, GameState, Player, PropertyColor } from '@monopoly-deal/shared';
import { RENT_VALUES, SET_SIZE } from '@monopoly-deal/shared';
import { GameEngine } from '../src/game/GameEngine.js';
import { DecisionDriver } from '../src/game/ai/decisions/DecisionDriver.js';
import {
  IDX_PARAM_SLOT_BASE, IDX_PAY_FINISH, IDX_PAY_SLOT_BASE,
  MAX_ACTIONS,
  type DecisionPoint,
} from '../src/game/ai/decisions/types.js';
import {
  encodeV3, CARD_RAW, CTX_RAW, CAND_RAW, MAX_CANDS,
} from '../../ai/src/features/CandidateEncoder.js';
import { InferNetworkV3, type InferNetworkV3Weights } from '../../ai/src/infer/InferNetworkV3.js';
import { loadPolicyNet, encodeForPolicy, forwardPolicy, argmaxPolicy } from '../../ai/src/infer/loadPolicy.js';

// ─── Synthetic state helpers ───────────────────────────────────────────────

function moneyCard(id: string, value: number): AnyCard {
  return { id, type: 'money', name: `${value}M`, description: '', value };
}

function propertyCard(id: string, color: PropertyColor, value = 1): AnyCard {
  return { id, type: 'property', name: `${color} prop`, description: '', value, color };
}

function rentCard(id: string, colors: [PropertyColor, PropertyColor] | 'all'): AnyCard {
  return { id, type: 'rent', name: 'Rent', description: '', value: 1, colors };
}

function makePlayer(id: string, partial: Partial<Player> = {}): Player {
  return {
    id, name: id, handCount: 0, bank: [], bankTotal: 0, bankCount: 0,
    orphans: [], propertySets: [], connected: true, ...partial,
  };
}

function makeState(players: Player[], partial: Partial<GameState> = {}): GameState {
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
    ...partial,
  };
}

function buildMask(indices: number[]): boolean[] {
  const mask = new Array<boolean>(MAX_ACTIONS).fill(false);
  for (const i of indices) mask[i] = true;
  return mask;
}

/** set(candIdx) must equal exactly the masked-valid indices. */
function expectCandMaskInvariant(enc: ReturnType<typeof encodeV3>): void {
  const fromCands = new Set<number>();
  for (let k = 0; k < enc.nCands; k++) fromCands.add(enc.candIdx[k]);
  const fromMask = new Set<number>();
  for (let j = 0; j < MAX_ACTIONS; j++) if (enc.mask[j]) fromMask.add(j);
  expect(fromCands).toEqual(fromMask);
  expect(enc.nCands).toBeLessThanOrEqual(MAX_CANDS);
}

// ─── encodeV3 on a real engine decision point ─────────────────────────────

describe('encodeV3 (real engine)', () => {
  it('encodes a turn-action decision point with the candidate/mask invariant', () => {
    const engine = new GameEngine([{ id: 'p0', name: 'A' }, { id: 'p1', name: 'B' }]);
    const driver = new DecisionDriver(engine, 'p0');
    // Kick off like the worker episode runner does.
    const s0 = engine.getState();
    engine.draw(s0.players[s0.currentPlayerIndex].id);
    const dp = driver.current();
    expect(dp).not.toBeNull();
    expect(dp!.kind).toBe('turn-action');

    const hand = engine.getHand('p0');
    const enc = encodeV3(engine.getState(), hand, 'p0', dp!, engine.getFullDiscardPile());

    expect(enc.ctx.length).toBe(CTX_RAW);
    expect(enc.cards.length).toBe(enc.nCards * CARD_RAW);
    expect(enc.cands.length).toBe(enc.nCands * CAND_RAW);
    expect(enc.candIdx.length).toBe(enc.nCands);
    expect(enc.nCards).toBeGreaterThan(0); // opening hands are visible
    expectCandMaskInvariant(enc);
    // end-turn is always a turn-action candidate
    expect(enc.mask[0]).toBe(true);
    expect(Array.from(enc.candIdx)).toContain(0);
  });

  it('keeps the invariant across a full random game (all context kinds)', () => {
    const engine = new GameEngine([{ id: 'p0', name: 'A' }, { id: 'p1', name: 'B' }]);
    const driver = new DecisionDriver(engine, 'p0');
    const s0 = engine.getState();
    engine.draw(s0.players[s0.currentPlayerIndex].id);

    const kinds = new Set<string>();
    let decisions = 0;
    for (let i = 0; i < 400; i++) {
      const state = engine.getState();
      if (state.phase === 'finished') break;
      const dp = driver.current();
      if (dp) {
        kinds.add(dp.paramKind ? `${dp.kind}/${dp.paramKind}` : dp.kind);
        const enc = encodeV3(state, engine.getHand('p0'), 'p0', dp, engine.getFullDiscardPile());
        expectCandMaskInvariant(enc);
        decisions++;
        // Pick the first valid candidate to keep the game moving.
        const idx = dp.mask.indexOf(true);
        const res = driver.choose(idx);
        if (res.error) break;
        continue;
      }
      // No p0 decision: advance the game like the episode runner does.
      const pa = state.pendingAction;
      if (pa) {
        if (pa.jsnChain) { engine.respond(pa.jsnChain.awaitingCounterFrom, false); continue; }
        const target = pa.targetPlayerIds.find(id => !pa.respondedPlayerIds.includes(id));
        if (target) { engine.respond(target, false); continue; }
      }
      const cur = state.players[state.currentPlayerIndex].id;
      if (state.turnPhase === 'draw') { engine.draw(cur); continue; }
      if (state.turnPhase === 'discard') {
        const h = engine.getHand(cur);
        engine.discard(cur, h.length > 7 ? h.slice(7).map(c => c.id) : []);
        continue;
      }
      engine.endTurn(cur);
    }
    expect(decisions).toBeGreaterThan(10);
    expect(kinds.has('turn-action')).toBe(true);
  });
});

// ─── Payment candidate features (overpayment — blocker n°1) ───────────────

describe('encodeV3 payment candidates', () => {
  const PAY_CARD_VALUE = 139;
  const OVERPAYMENT = 140;
  const REMAINING = 141;
  const AMOUNT = 134;
  const CAND_TYPE = 0; // one-hot block start; pay-card = 6, pay-finish = 7

  function paymentEnc(paidSoFar: number, owed: number) {
    const me = makePlayer('p0', {
      bank: [moneyCard('m10', 10), moneyCard('m2', 2), moneyCard('m1', 1)],
      bankTotal: 13,
      bankCount: 3,
    });
    const opp = makePlayer('p1', { handCount: 5 });
    const state = makeState([me, opp], {
      pendingAction: {
        type: 'rent', sourcePlayerId: 'p1', targetPlayerIds: ['p0'],
        amount: owed, respondedPlayerIds: [],
      },
    });
    const dp: DecisionPoint = {
      kind: 'payment',
      candidates: [
        { index: IDX_PAY_SLOT_BASE + 0, label: 'pay 10M', sem: { cardId: 'm10' } },
        { index: IDX_PAY_SLOT_BASE + 1, label: 'pay 2M', sem: { cardId: 'm2' } },
        { index: IDX_PAY_SLOT_BASE + 2, label: 'pay 1M', sem: { cardId: 'm1' } },
        { index: IDX_PAY_FINISH, label: 'finish payment' },
      ],
      mask: buildMask([IDX_PAY_SLOT_BASE, IDX_PAY_SLOT_BASE + 1, IDX_PAY_SLOT_BASE + 2, IDX_PAY_FINISH]),
      amountOwed: owed,
      amountPaidSoFar: paidSoFar,
    };
    const enc = encodeV3(state, [], 'p0', dp, []);
    expectCandMaskInvariant(enc);
    return enc;
  }

  function candRow(enc: ReturnType<typeof encodeV3>, index: number): Float32Array {
    const k = Array.from(enc.candIdx).indexOf(index);
    expect(k).toBeGreaterThanOrEqual(0);
    return enc.cands.subarray(k * CAND_RAW, (k + 1) * CAND_RAW);
  }

  it('embeds the paid card value and the resulting overpayment per candidate', () => {
    const enc = paymentEnc(0, 5);
    const pay10 = candRow(enc, IDX_PAY_SLOT_BASE);
    expect(pay10[CAND_TYPE + 6]).toBe(1); // pay-card one-hot
    expect(pay10[PAY_CARD_VALUE]).toBeCloseTo(1.0, 5);        // 10M / 10
    expect(pay10[OVERPAYMENT]).toBeCloseTo(0.5, 5);            // (0 + 10 - 5) / 10
    expect(pay10[REMAINING]).toBeCloseTo(0, 5);                // max(0, 5 - 0 - 10)
    expect(pay10[AMOUNT]).toBeCloseTo(1.0, 5);                 // card value

    const pay2 = candRow(enc, IDX_PAY_SLOT_BASE + 1);
    expect(pay2[PAY_CARD_VALUE]).toBeCloseTo(0.2, 5);
    expect(pay2[OVERPAYMENT]).toBeCloseTo(0, 5);               // 0 + 2 < 5
    expect(pay2[REMAINING]).toBeCloseTo(0.3, 5);               // (5 - 0 - 2) / 10
  });

  it('computes overpayment from amountPaidSoFar', () => {
    const enc = paymentEnc(4, 5);
    const pay2 = candRow(enc, IDX_PAY_SLOT_BASE + 1);
    expect(pay2[OVERPAYMENT]).toBeCloseTo(0.1, 5);             // (4 + 2 - 5) / 10
    expect(pay2[REMAINING]).toBeCloseTo(0, 5);                 // max(0, 5 - 4 - 2)
  });

  it('gives pay-finish the remaining amount and current overpayment', () => {
    const enc = paymentEnc(6, 5);
    const finish = candRow(enc, IDX_PAY_FINISH);
    expect(finish[CAND_TYPE + 7]).toBe(1); // pay-finish one-hot
    expect(finish[AMOUNT]).toBeCloseTo(0, 5);                  // nothing remaining
    expect(finish[OVERPAYMENT]).toBeCloseTo(0.1, 5);           // (6 - 5) / 10
    expect(finish[PAY_CARD_VALUE]).toBeCloseTo(0, 5);
  });
});

// ─── Param candidate features (rent-color amount) ─────────────────────────

describe('encodeV3 param candidates', () => {
  it('embeds the rent amount chargeable for each rent-color candidate', () => {
    const redSet = {
      id: 's1', color: 'red' as PropertyColor,
      cards: [propertyCard('r1', 'red'), propertyCard('r2', 'red')],
      hasHouse: false, hasHotel: false, isComplete: false,
    };
    const me = makePlayer('p0', { propertySets: [redSet] });
    const opp = makePlayer('p1', { handCount: 5 });
    const state = makeState([me, opp]);
    const rent = rentCard('rent1', ['red', 'blue']);
    const hand = [rent];
    const dp: DecisionPoint = {
      kind: 'param',
      paramKind: 'rent-color',
      activeCardId: 'rent1',
      paramChainDepth: 2,
      candidates: [
        { index: IDX_PARAM_SLOT_BASE, label: 'color red', sem: { color: 'red' } },
        { index: IDX_PARAM_SLOT_BASE + 1, label: 'color blue', sem: { color: 'blue' } },
        { index: 47, label: 'cancel' },
      ],
      mask: buildMask([IDX_PARAM_SLOT_BASE, IDX_PARAM_SLOT_BASE + 1, 47]),
    };
    const enc = encodeV3(state, hand, 'p0', dp, []);
    expectCandMaskInvariant(enc);

    const kRed = Array.from(enc.candIdx).indexOf(IDX_PARAM_SLOT_BASE);
    const kBlue = Array.from(enc.candIdx).indexOf(IDX_PARAM_SLOT_BASE + 1);
    const red = enc.cands.subarray(kRed * CAND_RAW, (kRed + 1) * CAND_RAW);
    const blue = enc.cands.subarray(kBlue * CAND_RAW, (kBlue + 1) * CAND_RAW);
    // 2 red properties -> RENT_VALUES.red[1] = 3
    expect(red[134]).toBeCloseTo(RENT_VALUES.red[1] / 10, 5);
    // no blue set -> 0
    expect(blue[134]).toBeCloseTo(0, 5);
    // target color one-hot: red = index 7 in PROPERTY_COLORS
    expect(red[66 + 7]).toBe(1);
    expect(blue[66 + 7]).toBe(0);
    // involved card = the rent card (active card), rent colors multi-hot
    expect(red[13 + 3]).toBe(1); // rent type one-hot in the involved-card block
    expect(red[13 + 43 + 7]).toBe(1); // red in rent colors multi-hot
  });
});

// ─── InferNetworkV3 forward ───────────────────────────────────────────────

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomV3Weights(seed = 7): InferNetworkV3Weights {
  const rnd = mulberry32(seed);
  const arr = (n: number, scale = 0.05) =>
    Array.from({ length: n }, () => (rnd() * 2 - 1) * scale);
  return {
    wc: arr(53 * 32), bc: arr(32),
    wx: arr(161 * 64), bx: arr(64),
    wk: arr(143 * 48), bk: arr(48),
    ws1: arr(112 * 256), bs1: arr(256),
    ws2: arr(256 * 256), bs2: arr(256),
    ws3: arr(256 * 256), bs3: arr(256),
    wo: arr(256), bo: arr(1),
    wv1: arr(64 * 128), bv1: arr(128),
    wv2: arr(128), bv2: arr(1),
  };
}

describe('InferNetworkV3', () => {
  it('scatters candidate logits and softmaxes over valid actions only', () => {
    const me = makePlayer('p0', { bank: [moneyCard('m5', 5)], bankTotal: 5, bankCount: 1 });
    const opp = makePlayer('p1', { handCount: 4 });
    const state = makeState([me, opp]);
    const dp: DecisionPoint = {
      kind: 'turn-action',
      candidates: [
        { index: 0, label: 'end-turn' },
        { index: 1, label: 'play x', sem: { cardId: 'c1' } },
        { index: 16, label: 'bank y', sem: { cardId: 'm5' } },
      ],
      mask: buildMask([0, 1, 16]),
    };
    const hand = [propertyCard('c1', 'brown')];
    const enc = encodeV3(state, hand, 'p0', dp, []);

    const net = new InferNetworkV3(randomV3Weights());
    const { probs, value, logits } = net.forward(enc);

    expect(probs.length).toBe(MAX_ACTIONS);
    let sum = 0;
    for (let j = 0; j < MAX_ACTIONS; j++) {
      if (enc.mask[j]) {
        sum += probs[j];
        expect(logits[j]).toBeGreaterThan(-1e8); // finite candidate logit
      } else {
        expect(probs[j]).toBe(0);
        expect(logits[j]).toBe(-1e9);
      }
    }
    expect(sum).toBeCloseTo(1, 5);
    expect(Number.isFinite(value)).toBe(true);

    const idx = net.argmaxAction(probs, enc.mask);
    expect(enc.mask[idx]).toBe(true);
  });

  it('validates weight shapes and JSON format tags', () => {
    const w = randomV3Weights();
    expect(() => new InferNetworkV3({ ...w, wc: w.wc.slice(0, 10) })).toThrow(/wc/);
    expect(() => InferNetworkV3.fromJSON({ format: 'monopdeal-ppo-v2', weights: w })).toThrow(/format/);
    const net = InferNetworkV3.fromJSON({ format: 'monopdeal-ppo-v3', arch: 'cand-centric-v1', weights: w });
    expect(net).toBeInstanceOf(InferNetworkV3);
  });
});

// ─── loadPolicyNet dispatch ────────────────────────────────────────────────

describe('loadPolicyNet', () => {
  it('dispatches v2 and v3 documents and rejects version mismatches', () => {
    const rnd = mulberry32(99);
    const arr = (n: number) => Array.from({ length: n }, () => (rnd() * 2 - 1) * 0.05);
    const v2Doc = {
      format: 'monopdeal-ppo-v2',
      arch: 'ln-resmlp-v1',
      weights: {
        w1: arr(288 * 512), b1: arr(512), ln1g: arr(512), ln1b: arr(512),
        w2: arr(512 * 512), b2: arr(512), ln2g: arr(512), ln2b: arr(512),
        w3: arr(512 * 512), b3: arr(512), ln3g: arr(512), ln3b: arr(512),
        wp: arr(512 * 128), bp: arr(128),
        wv1: arr(512 * 128), bv1: arr(128), wv2: arr(128), bv2: arr(1),
      },
    };
    const v3Doc = {
      format: 'monopdeal-ppo-v3',
      arch: 'cand-centric-v1',
      weights: randomV3Weights(3),
    };

    const v2 = loadPolicyNet(v2Doc);
    const v3 = loadPolicyNet(v3Doc);
    expect(v2.version).toBe(2);
    expect(v3.version).toBe(3);

    // encodeForPolicy produces the input matching the net version.
    const me = makePlayer('p0', {});
    const opp = makePlayer('p1', { handCount: 3 });
    const state = makeState([me, opp]);
    const dp: DecisionPoint = {
      kind: 'turn-action',
      candidates: [{ index: 0, label: 'end-turn' }],
      mask: buildMask([0]),
    };
    const inputV2 = encodeForPolicy(v2, state, [], 'p0', dp, []);
    const inputV3 = encodeForPolicy(v3, state, [], 'p0', dp, []);
    expect(inputV2.version).toBe(2);
    expect(inputV3.version).toBe(3);

    // forwardPolicy runs both; mismatched pairs throw.
    const outV2 = forwardPolicy(v2, inputV2);
    const outV3 = forwardPolicy(v3, inputV3);
    expect(outV2.probs.length).toBe(MAX_ACTIONS);
    expect(outV3.probs.length).toBe(MAX_ACTIONS);
    expect(() => forwardPolicy(v2, inputV3)).toThrow(/version/);
    expect(() => forwardPolicy(v3, inputV2)).toThrow(/version/);

    // argmaxPolicy stays inside the mask for both versions.
    expect(argmaxPolicy(v2, inputV2)).toBe(0);
    expect(argmaxPolicy(v3, inputV3)).toBe(0);
  });
});
