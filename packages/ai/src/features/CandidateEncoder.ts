/**
 * CandidateEncoder — observation encoder for the v3 « candidate-centric »
 * policy (docs/architecture-v3.md). Replaces the flat 288-d encodeState for
 * v3 weights: instead of one aggregated feature vector, it emits
 *   - per-card raw features (CARD_RAW = 53) for every visible card,
 *   - a game-context vector (CTX_RAW = 97),
 *   - per-candidate raw features (CAND_RAW = 143) for every valid candidate
 *     at the current decision point, plus the candidate's primitive index.
 *
 * The network (InferNetworkV3 / TorchPolicyV3) embeds cards and candidates
 * with learned linear layers, pools the card embeddings (Deep Sets
 * mean+max), and scores each candidate against the context vector. Logits
 * are scattered back onto the 128 primitive action indices, so PPO and the
 * driver are untouched.
 *
 * Candidate semantics come from DecisionCandidate.sem, populated by the same
 * enumerators the DecisionDriver uses (contexts.ts) — single source of truth.
 *
 * Invariant (checked by tests): the set of candidate primitive indices equals
 * exactly the set of masked-valid indices of the DecisionPoint.
 */

import {
  PROPERTY_COLORS, SET_SIZE, RENT_VALUES,
  type GameState, type AnyCard, type Player, type PropertyColor,
  type PropertySet, type WildcardCard, type PendingAction,
} from '@monopoly-deal/shared';
import { sortHand } from '../../../server/src/game/ai/decisions/sortHand.js';
import { propCount } from '../../../server/src/game/ai/decisions/contexts.js';
import {
  DECISION_KIND_ORDER,
  IDX_BANK_SLOT_BASE, IDX_DISCARD_SLOT_BASE, IDX_END_TURN, IDX_ENTER_REARRANGE,
  IDX_PARAM_CANCEL, IDX_PARAM_SLOT_BASE, IDX_PAY_FINISH, IDX_PAY_SLOT_BASE,
  IDX_PLAY_SLOT_BASE, IDX_REARRANGE_SKIP, IDX_REARRANGE_SLOT_BASE,
  IDX_RESPOND_ACCEPT, IDX_RESPOND_REJECT,
  type DecisionPoint, type ParamKind, type CandidateSem,
} from '../../../server/src/game/ai/decisions/types.js';

// ─── Dimensions (must match docs/architecture-v3.md and model.py) ──────────

export const CARD_RAW = 53;
export const CARD_EMB = 32;
export const CTX_RAW = 97;
export const CTX_EMB = 64;
export const BOARD_DIM = 64;           // meanpool(32) + maxpool(32)
export const CTX_IN = CTX_RAW + BOARD_DIM; // 161
export const CAND_RAW = 143;
export const CAND_EMB = 48;
export const SCORER_IN = CAND_EMB + CTX_EMB; // 112
export const SCORER_HIDDEN = 256;
export const VALUE_HIDDEN = 128;
export const MAX_ACTIONS = 128;
export const MAX_CARDS = 128;
export const MAX_CANDS = 40;

const NUM_COLORS = PROPERTY_COLORS.length; // 10
const ACTION_TYPES = [
  'pass_go', 'deal_breaker', 'just_say_no', 'sly_deal',
  'forced_deal', 'debt_collector', 'its_my_birthday',
  'house', 'hotel', 'double_the_rent',
] as const;
const MONEY_DENOMS = [1, 2, 3, 4, 5, 10];
const PARAM_KINDS: ParamKind[] = [
  'wildcard-color', 'upgrade-set', 'target-opponent', 'steal-card', 'db-set',
  'fd-their-card', 'fd-my-card', 'rent-color', 'rent-target', 'rent-dtr',
  'rearrange-color',
];
const MAX_OPPONENTS = 3;

// Candidate type one-hot order (13)
const CAND_END_TURN = 0;
const CAND_PLAY = 1;
const CAND_BANK = 2;
const CAND_ENTER_REARRANGE = 3;
const CAND_PARAM_SLOT = 4;
const CAND_PARAM_CANCEL = 5;
const CAND_PAY_CARD = 6;
const CAND_PAY_FINISH = 7;
const CAND_DISCARD = 8;
const CAND_RESPOND_ACCEPT = 9;
const CAND_RESPOND_REJECT = 10;
const CAND_REARRANGE_SKIP = 11;
const CAND_REARRANGE_CARD = 12;

// Location one-hot order (4)
const LOC_HAND = 0;
const LOC_TABLE = 1;
const LOC_BANK = 2;
const LOC_DISCARD = 3;

const COLOR_IDX: Record<string, number> = {};
for (let i = 0; i < PROPERTY_COLORS.length; i++) COLOR_IDX[PROPERTY_COLORS[i]] = i;
const ACTION_IDX: Record<string, number> = {};
for (let i = 0; i < ACTION_TYPES.length; i++) ACTION_IDX[ACTION_TYPES[i]] = i;
const DENOM_IDX: Record<number, number> = {};
for (let i = 0; i < MONEY_DENOMS.length; i++) DENOM_IDX[MONEY_DENOMS[i]] = i;

/** One observation for the v3 network: ragged card/candidate matrices plus
 *  the fixed context vector and the primitive candidate indices. */
export interface V3Obs {
  ctx: Float32Array;        // CTX_RAW
  cards: Float32Array;      // nCards * CARD_RAW
  nCards: number;
  cands: Float32Array;      // nCands * CAND_RAW
  candIdx: Int32Array;      // nCands primitive action indices
  nCands: number;
  mask: boolean[];          // MAX_ACTIONS (identical to the DecisionPoint mask)
}

interface CardEntry {
  card: AnyCard;
  loc: number;               // LOC_* 
  setColor?: PropertyColor;
  setProgress: number;       // propCount / SET_SIZE of the containing set
  setComplete: boolean;
  setHouseHotel: boolean;
}

// ─── Card raw features (CARD_RAW = 53) ─────────────────────────────────────

function writeCardRaw(out: Float32Array, o: number, e: CardEntry): void {
  const card = e.card;
  // 0..4 type one-hot
  if (card.type === 'property') out[o + 0] = 1;
  else if (card.type === 'property_wildcard') out[o + 1] = 1;
  else if (card.type === 'action') out[o + 2] = 1;
  else if (card.type === 'rent') out[o + 3] = 1;
  else out[o + 4] = 1; // money
  // 5..15 color one-hot (10 = none)
  let colorIdx = NUM_COLORS;
  if (card.type === 'property') colorIdx = COLOR_IDX[card.color] ?? NUM_COLORS;
  else if (card.type === 'property_wildcard') {
    const wc = card as WildcardCard;
    colorIdx = wc.currentColor ? (COLOR_IDX[wc.currentColor] ?? NUM_COLORS) : NUM_COLORS;
  }
  out[o + 5 + colorIdx] = 1;
  // 16 multicolor wildcard, 17 has currentColor
  if (card.type === 'property_wildcard') {
    const wc = card as WildcardCard;
    if (wc.colors === 'all') out[o + 16] = 1;
    if (wc.currentColor) out[o + 17] = 1;
  }
  // 18 value
  out[o + 18] = card.value / 10;
  // 19..25 money denom one-hot (25 = none)
  if (card.type === 'money') {
    out[o + 19 + (DENOM_IDX[card.value] ?? MONEY_DENOMS.length)] = 1;
  } else {
    out[o + 19 + MONEY_DENOMS.length] = 1;
  }
  // 26..29 location one-hot
  out[o + 26 + e.loc] = 1;
  // 30..32 set context
  out[o + 30] = e.setProgress;
  out[o + 31] = e.setComplete ? 1 : 0;
  out[o + 32] = e.setHouseHotel ? 1 : 0;
  // 33..42 action type one-hot
  if (card.type === 'action') {
    const ai = ACTION_IDX[card.actionType];
    if (ai !== undefined) out[o + 33 + ai] = 1;
  }
  // 43..52 rent colors multi-hot
  if (card.type === 'rent') {
    const colors = card.colors === 'all' ? PROPERTY_COLORS : card.colors;
    for (const c of colors) {
      const ci = COLOR_IDX[c];
      if (ci !== undefined) out[o + 43 + ci] = 1;
    }
  }
}

// ─── Card table ────────────────────────────────────────────────────────────

function setEntry(card: AnyCard, set: PropertySet): CardEntry {
  const pc = propCount(set);
  return {
    card,
    loc: LOC_TABLE,
    setColor: set.color,
    setProgress: pc / SET_SIZE[set.color],
    setComplete: set.isComplete,
    setHouseHotel: set.hasHouse || set.hasHotel,
  };
}

function buildCardTable(
  state: GameState, hand: AnyCard[], myId: string, discardPile: AnyCard[],
): { table: Map<string, CardEntry>; ordered: CardEntry[] } {
  const table = new Map<string, CardEntry>();
  const ordered: CardEntry[] = [];
  const add = (e: CardEntry) => {
    if (ordered.length >= MAX_CARDS) return;
    if (table.has(e.card.id)) return;
    table.set(e.card.id, e);
    ordered.push(e);
  };
  // My hand (sorted for determinism — pooling is permutation-invariant anyway)
  for (const c of sortHand(hand)) {
    add({ card: c, loc: LOC_HAND, setProgress: 0, setComplete: false, setHouseHotel: false });
  }
  // Table sets + orphans + banks, mine first then opponents
  const me = state.players.find(p => p.id === myId);
  const others = state.players.filter(p => p.id !== myId);
  for (const p of [me, ...others]) {
    if (!p) continue;
    for (const set of p.propertySets) {
      for (const c of set.cards) add(setEntry(c, set));
    }
    for (const c of p.orphans ?? []) {
      add({ card: c, loc: LOC_TABLE, setProgress: 0, setComplete: false, setHouseHotel: false });
    }
    for (const c of p.bank) {
      add({ card: c, loc: LOC_BANK, setProgress: 0, setComplete: false, setHouseHotel: false });
    }
  }
  // Discard pile
  for (const c of discardPile) {
    add({ card: c, loc: LOC_DISCARD, setProgress: 0, setComplete: false, setHouseHotel: false });
  }
  return { table, ordered };
}

// ─── Context vector (CTX_RAW = 97) ─────────────────────────────────────────

function bankStats(p: Player): { total: number; count: number; maxBill: number; ge5: number; denoms: number[] } {
  // bankTotal/bankCount are always filled by GameEngine.getState (full view
  // and projected views alike); denominations come from the bank array,
  // which is empty for opponents in projected (live-play) views.
  const total = p.bankTotal ?? p.bank.reduce((s, c) => s + c.value, 0);
  const count = p.bankCount ?? p.bank.length;
  let maxBill = 0;
  let ge5 = 0;
  const denoms = new Array<number>(MONEY_DENOMS.length).fill(0);
  for (const c of p.bank) {
    if (c.value > maxBill) maxBill = c.value;
    if (c.value >= 5) ge5++;
    const di = DENOM_IDX[c.value];
    if (di !== undefined) denoms[di]++;
  }
  return { total, count, maxBill, ge5, denoms };
}

function setProgressOf(p: Player, color: PropertyColor): number {
  let best = 0;
  for (const s of p.propertySets) {
    if (s.color !== color) continue;
    const prog = propCount(s) / SET_SIZE[color];
    if (prog > best) best = prog;
  }
  return best;
}

function nearCompleteCount(p: Player): number {
  let n = 0;
  for (const s of p.propertySets) {
    if (s.isComplete) continue;
    const pc = propCount(s);
    if (pc >= SET_SIZE[s.color] - 1 && pc > 0) n++;
  }
  return n;
}

function completeCount(p: Player): number {
  let n = 0;
  for (const s of p.propertySets) if (s.isComplete) n++;
  return n;
}

function maxProgressOf(p: Player): number {
  let best = 0;
  for (const s of p.propertySets) {
    const prog = s.isComplete ? 1 : propCount(s) / SET_SIZE[s.color];
    if (prog > best) best = prog;
  }
  return best;
}

function writeContext(
  out: Float32Array, state: GameState, hand: AnyCard[], myId: string,
  dp: DecisionPoint, nCards: number,
): void {
  let i = 0;
  const me = state.players.find(p => p.id === myId);
  const opponents = state.players.filter(p => p.id !== myId);
  const pa: PendingAction | null = state.pendingAction;
  const myTurn = state.players[state.currentPlayerIndex]?.id === myId;

  // 0..3 turnPhase one-hot
  const tp = state.turnPhase;
  out[i++] = tp === 'draw' ? 1 : 0;
  out[i++] = tp === 'action' ? 1 : 0;
  out[i++] = tp === 'discard' ? 1 : 0;
  out[i++] = tp === 'waiting' ? 1 : 0;
  // 4..9 scalars
  out[i++] = state.actionsRemaining / 3;
  out[i++] = Math.min(state.turnNumber / 40, 1);
  out[i++] = state.players.length / 4;
  out[i++] = hand.length / 15;
  out[i++] = Math.min(state.drawPileCount / 40, 1);
  out[i++] = myTurn ? 1 : 0;
  // 10..16 pending action type one-hot (0 = none)
  out[i++] = pa ? 0 : 1;
  out[i++] = pa?.type === 'rent' ? 1 : 0;
  out[i++] = pa?.type === 'debt_collector' ? 1 : 0;
  out[i++] = pa?.type === 'its_my_birthday' ? 1 : 0;
  out[i++] = pa?.type === 'deal_breaker' ? 1 : 0;
  out[i++] = pa?.type === 'sly_deal' ? 1 : 0;
  out[i++] = pa?.type === 'forced_deal' ? 1 : 0;
  // 17 amount, 18..20 source opp slot, 21 targets me, 22..23 jsn chain
  out[i++] = pa ? Math.min((pa.amount ?? 0) / 10, 1) : 0;
  const srcIdx = pa ? opponents.findIndex(o => o.id === pa.sourcePlayerId) : -1;
  for (let k = 0; k < MAX_OPPONENTS; k++) out[i++] = srcIdx === k ? 1 : 0;
  out[i++] = pa && pa.targetPlayerIds.includes(myId) ? 1 : 0;
  out[i++] = pa?.jsnChain ? 1 : 0;
  out[i++] = pa?.jsnChain?.awaitingCounterFrom === myId ? 1 : 0;
  // 24..29 decision kind one-hot
  const ki = DECISION_KIND_ORDER.indexOf(dp.kind);
  for (let k = 0; k < 6; k++) out[i++] = ki === k ? 1 : 0;
  // 30..41 paramKind one-hot (41 = none)
  const pk = dp.paramKind ? PARAM_KINDS.indexOf(dp.paramKind) : -1;
  for (let k = 0; k < PARAM_KINDS.length; k++) out[i++] = pk === k ? 1 : 0;
  out[i++] = pk < 0 ? 1 : 0;
  // 42..44
  out[i++] = (dp.paramChainDepth ?? 0) / 4;
  out[i++] = Math.min((dp.amountOwed ?? pa?.amount ?? 0) / 10, 1);
  out[i++] = Math.min((dp.amountPaidSoFar ?? 0) / 10, 1);
  // 45..54 my set progression per color
  if (me) {
    for (const c of PROPERTY_COLORS) out[i++] = setProgressOf(me, c);
  } else {
    i += NUM_COLORS;
  }
  // 55..57
  out[i++] = me ? Math.min(completeCount(me) / 3, 1) : 0;
  out[i++] = me ? Math.min(nearCompleteCount(me) / 3, 1) : 0;
  out[i++] = me ? Math.min((me.orphans?.length ?? 0) / 5, 1) : 0;
  // 58..67 my bank
  if (me) {
    const bs = bankStats(me);
    out[i++] = Math.min(bs.total / 20, 1);
    out[i++] = Math.min(bs.count / 10, 1);
    for (let d = 0; d < MONEY_DENOMS.length; d++) out[i++] = Math.min(bs.denoms[d] / 3, 1);
    out[i++] = Math.min(bs.maxBill / 10, 1);
    out[i++] = Math.min(bs.ge5 / 3, 1);
  } else {
    i += 10;
  }
  // 68..91 per-opponent slots (8 each)
  for (let oi = 0; oi < MAX_OPPONENTS; oi++) {
    const opp = opponents[oi];
    if (!opp) { i += 8; continue; }
    const bs = bankStats(opp);
    out[i++] = Math.min(bs.total / 20, 1);
    out[i++] = Math.min(bs.count / 10, 1);
    out[i++] = Math.min(bs.maxBill / 10, 1);
    out[i++] = Math.min(bs.ge5 / 3, 1);
    out[i++] = Math.min(completeCount(opp) / 3, 1);
    out[i++] = maxProgressOf(opp);
    out[i++] = Math.min(opp.handCount / 10, 1);
    out[i++] = Math.min(nearCompleteCount(opp) / 3, 1);
  }
  // 92 active card in hand
  out[i++] = dp.activeCardId && hand.some(c => c.id === dp.activeCardId) ? 1 : 0;
  // 93 discard count
  out[i++] = Math.min(state.discardPileCount / 40, 1);
  // 94 my table cards
  if (me) {
    let n = me.orphans?.length ?? 0;
    for (const s of me.propertySets) n += s.cards.length;
    out[i++] = Math.min(n / 20, 1);
  } else {
    out[i++] = 0;
  }
  // 95 visible cards encoded
  out[i++] = Math.min(nCards / 40, 1);
  // 96 sum of opponent hand counts
  let totalOppHands = 0;
  for (const o of opponents) totalOppHands += o.handCount;
  out[i++] = Math.min(totalOppHands / 30, 1);
}

// ─── Candidate features (CAND_RAW = 143) ───────────────────────────────────

function candTypeOf(index: number): number {
  if (index === IDX_END_TURN) return CAND_END_TURN;
  if (index >= IDX_PLAY_SLOT_BASE && index < IDX_PLAY_SLOT_BASE + 15) return CAND_PLAY;
  if (index >= IDX_BANK_SLOT_BASE && index < IDX_BANK_SLOT_BASE + 15) return CAND_BANK;
  if (index === IDX_ENTER_REARRANGE) return CAND_ENTER_REARRANGE;
  if (index >= IDX_PARAM_SLOT_BASE && index < IDX_PARAM_SLOT_BASE + 15) return CAND_PARAM_SLOT;
  if (index === IDX_PARAM_CANCEL) return CAND_PARAM_CANCEL;
  if (index >= IDX_PAY_SLOT_BASE && index < IDX_PAY_SLOT_BASE + 15) return CAND_PAY_CARD;
  if (index === IDX_PAY_FINISH) return CAND_PAY_FINISH;
  if (index >= IDX_DISCARD_SLOT_BASE && index < IDX_DISCARD_SLOT_BASE + 15) return CAND_DISCARD;
  if (index === IDX_RESPOND_ACCEPT) return CAND_RESPOND_ACCEPT;
  if (index === IDX_RESPOND_REJECT) return CAND_RESPOND_REJECT;
  if (index === IDX_REARRANGE_SKIP) return CAND_REARRANGE_SKIP;
  if (index >= IDX_REARRANGE_SLOT_BASE && index < IDX_REARRANGE_SLOT_BASE + 15) return CAND_REARRANGE_CARD;
  return CAND_END_TURN; // reserved indices never appear as candidates
}

/** Rent I would charge on `color` with my first set of that color (mirrors
 *  the engine's rent validation: first set of the color is the one charged). */
function rentForColor(me: Player, color: PropertyColor): number {
  const set = me.propertySets.find(s => s.color === color);
  if (!set) return 0;
  const pc = propCount(set);
  if (pc === 0) return 0;
  const rentIdx = Math.min(pc, RENT_VALUES[color].length) - 1;
  let r = RENT_VALUES[color][rentIdx] ?? 0;
  if (set.hasHouse) r += 3;
  if (set.hasHotel) r += 4;
  return r;
}

/** Set progress if `card` joined my table now (play / wildcard-color). */
function progressIfPlayed(me: Player, card: AnyCard, colorOverride?: PropertyColor): number {
  if (card.type === 'property') {
    const color = colorOverride ?? card.color;
    return Math.min((setProgressOf(me, color) * SET_SIZE[color] + 1) / SET_SIZE[color], 1);
  }
  if (card.type === 'property_wildcard') {
    const wc = card as WildcardCard;
    const colors = colorOverride ? [colorOverride] : (wc.colors === 'all' ? PROPERTY_COLORS : wc.colors);
    let best = 0;
    for (const color of colors) {
      const prog = Math.min((setProgressOf(me, color) * SET_SIZE[color] + 1) / SET_SIZE[color], 1);
      if (prog > best) best = prog;
    }
    return best;
  }
  return 0;
}

function writeCandidate(
  out: Float32Array, o: number,
  state: GameState, myId: string, dp: DecisionPoint,
  cand: { index: number; sem?: CandidateSem }, table: Map<string, CardEntry>,
): void {
  const me = state.players.find(p => p.id === myId);
  const opponents = state.players.filter(p => p.id !== myId);
  const sem = cand.sem;
  const ctype = candTypeOf(cand.index);

  // 0..12 candidate type one-hot
  out[o + ctype] = 1;

  // involved card (13..65)
  let involvedId: string | undefined;
  if (ctype === CAND_PLAY || ctype === CAND_BANK || ctype === CAND_DISCARD
    || ctype === CAND_PAY_CARD || ctype === CAND_REARRANGE_CARD) {
    involvedId = sem?.cardId;
  } else if (ctype === CAND_PARAM_SLOT) {
    involvedId = dp.activeCardId;
  }
  const involved = involvedId ? table.get(involvedId) : undefined;
  if (involved) writeCardRaw(out, o + 13, involved);

  // 66..76 target color one-hot (10 = none)
  const targetColor = sem?.color ?? sem?.targetSetColor;
  const tci = targetColor ? (COLOR_IDX[targetColor] ?? NUM_COLORS) : NUM_COLORS;
  out[o + 66 + tci] = 1;

  // 77..80 target opponent one-hot (3 = none)
  let toi = MAX_OPPONENTS;
  if (sem?.targetPlayerId) {
    const k = opponents.findIndex(p => p.id === sem.targetPlayerId);
    if (k >= 0) toi = k;
  }
  out[o + 77 + toi] = 1;

  // 81..133 target card raw
  const targetId = sem?.targetCardId ?? sem?.offeredCardId ?? sem?.dtrCardId;
  const target = targetId ? table.get(targetId) : undefined;
  if (target) writeCardRaw(out, o + 81, target);

  // 134 amount
  let amount = 0;
  if (ctype === CAND_PARAM_SLOT && dp.paramKind === 'rent-color' && targetColor && me) {
    amount = rentForColor(me, targetColor);
  } else if (ctype === CAND_PAY_CARD && involved) {
    amount = involved.card.value;
  } else if (ctype === CAND_PAY_FINISH) {
    amount = Math.max(0, (dp.amountOwed ?? 0) - (dp.amountPaidSoFar ?? 0));
  } else if (ctype === CAND_RESPOND_ACCEPT) {
    amount = dp.amountOwed ?? 0;
  }
  out[o + 134] = Math.min(amount / 10, 1);

  // 135..138 flags
  const isAction = (e: CardEntry | undefined, t: string) =>
    e?.card.type === 'action' && (e.card as { actionType: string }).actionType === t;
  out[o + 135] = (isAction(involved, 'double_the_rent') || isAction(target, 'double_the_rent')) ? 1 : 0;
  out[o + 136] = (isAction(involved, 'just_say_no') || isAction(target, 'just_say_no')) ? 1 : 0;
  out[o + 137] = (isAction(involved, 'house') || isAction(involved, 'hotel')) ? 1 : 0;
  out[o + 138] = involved?.card.type === 'property_wildcard'
    && (involved.card as WildcardCard).colors === 'all' ? 1 : 0;

  // 139..141 payment block (pay-card / pay-finish only)
  if (dp.kind === 'payment' && (ctype === CAND_PAY_CARD || ctype === CAND_PAY_FINISH)) {
    const owed = dp.amountOwed ?? 0;
    const paid = dp.amountPaidSoFar ?? 0;
    const value = ctype === CAND_PAY_CARD && involved ? involved.card.value : 0;
    out[o + 139] = Math.min(value / 10, 1);
    out[o + 140] = Math.min(Math.max(0, paid + value - owed) / 10, 1);
    out[o + 141] = Math.min(Math.max(0, owed - paid - value) / 10, 1);
  }

  // 142 set progress if played
  if (me && involved && (ctype === CAND_PLAY
    || (ctype === CAND_PARAM_SLOT && dp.paramKind === 'wildcard-color'))) {
    out[o + 142] = progressIfPlayed(me, involved.card, sem?.color);
  }
}

// ─── Public encoder ────────────────────────────────────────────────────────

export function encodeV3(
  state: GameState, hand: AnyCard[], myId: string,
  dp: DecisionPoint, discardPile?: AnyCard[],
): V3Obs {
  const discard = discardPile ?? [];
  const { table, ordered } = buildCardTable(state, hand, myId, discard);
  const nCards = ordered.length;

  const cards = new Float32Array(nCards * CARD_RAW);
  for (let c = 0; c < nCards; c++) writeCardRaw(cards, c * CARD_RAW, ordered[c]);

  const ctx = new Float32Array(CTX_RAW);
  writeContext(ctx, state, hand, myId, dp, nCards);

  const cands = dp.candidates.slice(0, MAX_CANDS);
  const nCands = cands.length;
  const candFeatures = new Float32Array(nCands * CAND_RAW);
  const candIdx = new Int32Array(nCands);
  for (let k = 0; k < nCands; k++) {
    candIdx[k] = cands[k].index;
    writeCandidate(candFeatures, k * CAND_RAW, state, myId, dp, cands[k], table);
  }

  return {
    ctx,
    cards,
    nCards,
    cands: candFeatures,
    candIdx,
    nCands,
    mask: [...dp.mask],
  };
}
