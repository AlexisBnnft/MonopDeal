/**
 * InferNetworkV3 — forward-only TS inference for the v3 « candidate-centric »
 * architecture (docs/architecture-v3.md). Training happens in Python
 * (TorchPolicyV3); this class only ever runs forward passes, on weights
 * exported to the `monopdeal-ppo-v3` JSON format. Must match model.py
 * EXACTLY (parity enforced by scripts/check_parity.py --arch v3).
 *
 * Architecture:
 *   card_embs = ReLU(Linear(CARD_RAW -> CARD_EMB))(cards)      # (N, 32)
 *   board     = concat(meanpool, maxpool)(card_embs)           # (64,)
 *   ctx_emb   = ReLU(Linear(CTX_RAW+64 -> CTX_EMB))(ctx,board)  # (64,)
 *   cand_embs = ReLU(Linear(CAND_RAW -> CAND_EMB))(cands)      # (M, 48)
 *   logit_c   = MLP(112->256->256->256->1)(cand_emb, ctx_emb)  # (M,)
 *   logits128[candIdx[m]] = logit_c[m]; -1e9 elsewhere (mask)
 *   probs     = softmax(logits128)
 *   value     = Linear(128->1)(ReLU(Linear(64->128)(ctx_emb)))
 *
 * Weight matrices are row-major [in, out] flattened, same convention as v2.
 */

import {
  CARD_RAW, CARD_EMB, CTX_RAW, CTX_EMB, BOARD_DIM, CTX_IN,
  CAND_RAW, CAND_EMB, SCORER_IN, SCORER_HIDDEN, VALUE_HIDDEN,
  MAX_ACTIONS, type V3Obs,
} from '../features/CandidateEncoder.js';

const INVALID_LOGIT = -1e9;

/** Weight arrays in the v3 JSON layout (row-major [in, out] matrices). */
export interface InferNetworkV3Weights {
  wc: ArrayLike<number>; bc: ArrayLike<number>;   // card_emb  CARD_RAW*CARD_EMB, CARD_EMB
  wx: ArrayLike<number>; bx: ArrayLike<number>;   // ctx_emb   CTX_IN*CTX_EMB, CTX_EMB
  wk: ArrayLike<number>; bk: ArrayLike<number>;   // cand_emb  CAND_RAW*CAND_EMB, CAND_EMB
  ws1: ArrayLike<number>; bs1: ArrayLike<number>; // scorer   SCORER_IN*H, H
  ws2: ArrayLike<number>; bs2: ArrayLike<number>; //           H*H, H
  ws3: ArrayLike<number>; bs3: ArrayLike<number>; //           H*H, H
  wo: ArrayLike<number>; bo: ArrayLike<number>;   //           H*1, 1
  wv1: ArrayLike<number>; bv1: ArrayLike<number>; // value     CTX_EMB*VALUE_HIDDEN, VALUE_HIDDEN
  wv2: ArrayLike<number>; bv2: ArrayLike<number>; //           VALUE_HIDDEN*1, 1
}

export interface V3ForwardResult {
  probs: Float32Array;  // length MAX_ACTIONS, softmax over valid actions only
  value: number;
  logits: Float32Array; // length MAX_ACTIONS, invalid entries are -1e9
}

function toF32(a: ArrayLike<number>, expected: number, name: string): Float32Array {
  if (a.length !== expected) {
    throw new Error(`InferNetworkV3: weight '${name}' has length ${a.length}, expected ${expected}`);
  }
  return Float32Array.from(a as ArrayLike<number>);
}

export class InferNetworkV3 {
  private readonly wc: Float32Array; private readonly bc: Float32Array;
  private readonly wx: Float32Array; private readonly bx: Float32Array;
  private readonly wk: Float32Array; private readonly bk: Float32Array;
  private readonly ws1: Float32Array; private readonly bs1: Float32Array;
  private readonly ws2: Float32Array; private readonly bs2: Float32Array;
  private readonly ws3: Float32Array; private readonly bs3: Float32Array;
  private readonly wo: Float32Array; private readonly bo: Float32Array;
  private readonly wv1: Float32Array; private readonly bv1: Float32Array;
  private readonly wv2: Float32Array; private readonly bv2: Float32Array;

  constructor(weights: InferNetworkV3Weights) {
    this.wc = toF32(weights.wc, CARD_RAW * CARD_EMB, 'wc');
    this.bc = toF32(weights.bc, CARD_EMB, 'bc');
    this.wx = toF32(weights.wx, CTX_IN * CTX_EMB, 'wx');
    this.bx = toF32(weights.bx, CTX_EMB, 'bx');
    this.wk = toF32(weights.wk, CAND_RAW * CAND_EMB, 'wk');
    this.bk = toF32(weights.bk, CAND_EMB, 'bk');
    this.ws1 = toF32(weights.ws1, SCORER_IN * SCORER_HIDDEN, 'ws1');
    this.bs1 = toF32(weights.bs1, SCORER_HIDDEN, 'bs1');
    this.ws2 = toF32(weights.ws2, SCORER_HIDDEN * SCORER_HIDDEN, 'ws2');
    this.bs2 = toF32(weights.bs2, SCORER_HIDDEN, 'bs2');
    this.ws3 = toF32(weights.ws3, SCORER_HIDDEN * SCORER_HIDDEN, 'ws3');
    this.bs3 = toF32(weights.bs3, SCORER_HIDDEN, 'bs3');
    this.wo = toF32(weights.wo, SCORER_HIDDEN, 'wo');
    this.bo = toF32(weights.bo, 1, 'bo');
    this.wv1 = toF32(weights.wv1, CTX_EMB * VALUE_HIDDEN, 'wv1');
    this.bv1 = toF32(weights.bv1, VALUE_HIDDEN, 'bv1');
    this.wv2 = toF32(weights.wv2, VALUE_HIDDEN, 'wv2');
    this.bv2 = toF32(weights.bv2, 1, 'bv2');
  }

  /** Load from the v3 weight JSON document (`monopdeal-ppo-v3` format). */
  static fromJSON(json: unknown): InferNetworkV3 {
    const doc = json as Record<string, unknown>;
    if (doc === null || typeof doc !== 'object') {
      throw new Error('InferNetworkV3.fromJSON: expected a JSON object');
    }
    if (doc.format !== undefined && doc.format !== 'monopdeal-ppo-v3') {
      throw new Error(`InferNetworkV3.fromJSON: unsupported format '${String(doc.format)}' (expected 'monopdeal-ppo-v3')`);
    }
    if (doc.arch !== undefined && doc.arch !== 'cand-centric-v1') {
      throw new Error(`InferNetworkV3.fromJSON: unsupported arch '${String(doc.arch)}' (expected 'cand-centric-v1')`);
    }
    if (doc.cardRaw !== undefined && doc.cardRaw !== CARD_RAW) {
      throw new Error(`InferNetworkV3.fromJSON: cardRaw ${String(doc.cardRaw)} != ${CARD_RAW}`);
    }
    if (doc.ctxRaw !== undefined && doc.ctxRaw !== CTX_RAW) {
      throw new Error(`InferNetworkV3.fromJSON: ctxRaw ${String(doc.ctxRaw)} != ${CTX_RAW}`);
    }
    if (doc.candRaw !== undefined && doc.candRaw !== CAND_RAW) {
      throw new Error(`InferNetworkV3.fromJSON: candRaw ${String(doc.candRaw)} != ${CAND_RAW}`);
    }
    if (doc.maxActions !== undefined && doc.maxActions !== MAX_ACTIONS) {
      throw new Error(`InferNetworkV3.fromJSON: maxActions ${String(doc.maxActions)} != ${MAX_ACTIONS}`);
    }
    const weights = (doc.weights ?? doc) as Record<string, unknown>;
    return new InferNetworkV3(weights as unknown as InferNetworkV3Weights);
  }

  forward(obs: V3Obs): V3ForwardResult {
    const { ctx, cards, nCards, cands, candIdx, nCands, mask } = obs;
    if (ctx.length !== CTX_RAW) {
      throw new Error(`InferNetworkV3.forward: ctx length ${ctx.length}, expected ${CTX_RAW}`);
    }
    if (cards.length !== nCards * CARD_RAW) {
      throw new Error(`InferNetworkV3.forward: cards length ${cards.length} != nCards ${nCards} * ${CARD_RAW}`);
    }
    if (cands.length !== nCands * CAND_RAW) {
      throw new Error(`InferNetworkV3.forward: cands length ${cands.length} != nCands ${nCands} * ${CAND_RAW}`);
    }
    if (candIdx.length !== nCands) {
      throw new Error(`InferNetworkV3.forward: candIdx length ${candIdx.length} != nCands ${nCands}`);
    }
    if (mask.length !== MAX_ACTIONS) {
      throw new Error(`InferNetworkV3.forward: mask length ${mask.length}, expected ${MAX_ACTIONS}`);
    }

    // ─── Card embeddings + board pooling (mean + max) ────────────────────
    const board = new Float32Array(BOARD_DIM);
    if (nCards > 0) {
      const emb = new Float32Array(CARD_EMB);
      const maxPool = new Float32Array(CARD_EMB).fill(-Infinity);
      for (let c = 0; c < nCards; c++) {
        // emb = ReLU(Wc · x + bc)
        emb.set(this.bc);
        const off = c * CARD_RAW;
        for (let i = 0; i < CARD_RAW; i++) {
          const v = cards[off + i];
          if (v === 0) continue;
          const woff = i * CARD_EMB;
          for (let j = 0; j < CARD_EMB; j++) emb[j] += v * this.wc[woff + j];
        }
        for (let j = 0; j < CARD_EMB; j++) {
          const r = emb[j] > 0 ? emb[j] : 0;
          board[j] += r;             // meanpool accumulator
          if (r > maxPool[j]) maxPool[j] = r;
        }
      }
      for (let j = 0; j < CARD_EMB; j++) {
        board[j] /= nCards;
        board[CARD_EMB + j] = maxPool[j] === -Infinity ? 0 : maxPool[j];
      }
    }

    // ─── Context embedding ───────────────────────────────────────────────
    // ctx_in = concat(ctx_raw, board) -> ReLU(Wx · ctx_in + bx)
    const ctxEmb = new Float32Array(CTX_EMB);
    ctxEmb.set(this.bx);
    for (let i = 0; i < CTX_RAW; i++) {
      const v = ctx[i];
      if (v === 0) continue;
      const woff = i * CTX_EMB;
      for (let j = 0; j < CTX_EMB; j++) ctxEmb[j] += v * this.wx[woff + j];
    }
    for (let i = 0; i < BOARD_DIM; i++) {
      const v = board[i];
      if (v === 0) continue;
      const woff = (CTX_RAW + i) * CTX_EMB;
      for (let j = 0; j < CTX_EMB; j++) ctxEmb[j] += v * this.wx[woff + j];
    }
    for (let j = 0; j < CTX_EMB; j++) if (ctxEmb[j] < 0) ctxEmb[j] = 0;

    // ─── Per-candidate scoring ───────────────────────────────────────────
    const logits = new Float32Array(MAX_ACTIONS).fill(INVALID_LOGIT);
    const scorerIn = new Float32Array(SCORER_IN);
    const h1 = new Float32Array(SCORER_HIDDEN);
    const h2 = new Float32Array(SCORER_HIDDEN);
    const h3 = new Float32Array(SCORER_HIDDEN);
    const candEmb = new Float32Array(CAND_EMB);
    for (let m = 0; m < nCands; m++) {
      // cand_emb = ReLU(Wk · cand + bk)
      candEmb.set(this.bk);
      const coff = m * CAND_RAW;
      for (let i = 0; i < CAND_RAW; i++) {
        const v = cands[coff + i];
        if (v === 0) continue;
        const woff = i * CAND_EMB;
        for (let j = 0; j < CAND_EMB; j++) candEmb[j] += v * this.wk[woff + j];
      }
      for (let j = 0; j < CAND_EMB; j++) if (candEmb[j] < 0) candEmb[j] = 0;

      // scorer_in = concat(cand_emb, ctx_emb)
      scorerIn.set(candEmb);
      scorerIn.set(ctxEmb, CAND_EMB);

      // h1 = ReLU(Ws1 · in + bs1)
      h1.set(this.bs1);
      for (let i = 0; i < SCORER_IN; i++) {
        const v = scorerIn[i];
        if (v === 0) continue;
        const woff = i * SCORER_HIDDEN;
        for (let j = 0; j < SCORER_HIDDEN; j++) h1[j] += v * this.ws1[woff + j];
      }
      for (let j = 0; j < SCORER_HIDDEN; j++) if (h1[j] < 0) h1[j] = 0;

      // h2 = ReLU(Ws2 · h1 + bs2)
      h2.set(this.bs2);
      for (let i = 0; i < SCORER_HIDDEN; i++) {
        const v = h1[i];
        if (v === 0) continue;
        const woff = i * SCORER_HIDDEN;
        for (let j = 0; j < SCORER_HIDDEN; j++) h2[j] += v * this.ws2[woff + j];
      }
      for (let j = 0; j < SCORER_HIDDEN; j++) if (h2[j] < 0) h2[j] = 0;

      // h3 = ReLU(Ws3 · h2 + bs3)
      h3.set(this.bs3);
      for (let i = 0; i < SCORER_HIDDEN; i++) {
        const v = h2[i];
        if (v === 0) continue;
        const woff = i * SCORER_HIDDEN;
        for (let j = 0; j < SCORER_HIDDEN; j++) h3[j] += v * this.ws3[woff + j];
      }
      for (let j = 0; j < SCORER_HIDDEN; j++) if (h3[j] < 0) h3[j] = 0;

      // logit = Wo · h3 + bo
      let logit = this.bo[0];
      for (let j = 0; j < SCORER_HIDDEN; j++) {
        const v = h3[j];
        if (v === 0) continue;
        logit += v * this.wo[j];
      }
      const idx = candIdx[m];
      if (idx >= 0 && idx < MAX_ACTIONS) logits[idx] = logit;
    }
    // Mask: anything not valid is -1e9 (candidates always cover the mask,
    // but re-apply defensively, mirroring model.py).
    for (let j = 0; j < MAX_ACTIONS; j++) {
      if (!mask[j]) logits[j] = INVALID_LOGIT;
    }
    const probs = softmax(logits);

    // ─── Value head ──────────────────────────────────────────────────────
    const vh = new Float32Array(VALUE_HIDDEN);
    vh.set(this.bv1);
    for (let i = 0; i < CTX_EMB; i++) {
      const v = ctxEmb[i];
      if (v === 0) continue;
      const woff = i * VALUE_HIDDEN;
      for (let j = 0; j < VALUE_HIDDEN; j++) vh[j] += v * this.wv1[woff + j];
    }
    let value = this.bv2[0];
    for (let j = 0; j < VALUE_HIDDEN; j++) {
      const v = vh[j];
      if (v > 0) value += v * this.wv2[j];
    }

    return { probs, value, logits };
  }

  /** Sample an action index from a probability distribution (inverse-CDF). */
  sampleAction(probs: Float32Array): number {
    const r = Math.random();
    let cum = 0;
    for (let i = 0; i < probs.length; i++) {
      cum += probs[i];
      if (r < cum) return i;
    }
    return probs.length - 1;
  }

  /** Argmax over valid (mask === true) actions only. */
  argmaxAction(probs: Float32Array, mask: boolean[]): number {
    let best = -1;
    let bestProb = -Infinity;
    for (let i = 0; i < probs.length; i++) {
      if (!mask[i]) continue;
      if (probs[i] > bestProb) {
        bestProb = probs[i];
        best = i;
      }
    }
    if (best < 0) throw new Error('InferNetworkV3.argmaxAction: mask has no valid action');
    return best;
  }
}

/** Numerically stable softmax (max-subtracted). */
function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxVal) maxVal = logits[i];
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i] - maxVal);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}
