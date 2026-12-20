/**
 * InferNetwork — forward-only inference for the `ln-resmlp-v1` architecture
 * (docs/rl-architecture.md section 4). Training happens in Python (TorchPolicy);
 * this class only ever runs forward passes, on weights exported to the
 * `monopdeal-ppo-v2` JSON format.
 *
 * Architecture (input 288, MAX_ACTIONS 128, hidden 512):
 *   h1 = ReLU(LayerNorm(Linear(288 -> 512)))          # LN eps = 1e-5, affine
 *   h2 = ReLU(LayerNorm(Linear(512 -> 512)))
 *   h3 = ReLU(LayerNorm(Linear(512 -> 512) + h1))     # residual from h1, pre-LN
 *   logits = Linear(512 -> 128)(h3); logits[~mask] = -1e9
 *   probs  = softmax(logits)                           # NO probability floor
 *   value  = Linear(128 -> 1)(ReLU(Linear(512 -> 128)(h3)))
 */

export const FEATURE_SIZE = 288;
export const MAX_ACTIONS = 128;

const HIDDEN = 512;
const VALUE_HIDDEN = 128;
const LN_EPS = 1e-5;
const INVALID_LOGIT = -1e9;

/** Weight arrays in the section-4 JSON layout (row-major [in, out] matrices). */
export interface InferNetworkWeights {
  w1: ArrayLike<number>; b1: ArrayLike<number>;     // 288*512, 512   (w1[i*512+j] = in i -> hidden j)
  ln1g: ArrayLike<number>; ln1b: ArrayLike<number>; // 512, 512
  w2: ArrayLike<number>; b2: ArrayLike<number>;     // 512*512, 512
  ln2g: ArrayLike<number>; ln2b: ArrayLike<number>; // 512, 512
  w3: ArrayLike<number>; b3: ArrayLike<number>;     // 512*512, 512
  ln3g: ArrayLike<number>; ln3b: ArrayLike<number>; // 512, 512
  wp: ArrayLike<number>; bp: ArrayLike<number>;     // 512*128, 128   (wp[i*128+j])
  wv1: ArrayLike<number>; bv1: ArrayLike<number>;   // 512*128, 128
  wv2: ArrayLike<number>; bv2: ArrayLike<number>;   // 128, 1
}

export interface InferForwardResult {
  probs: Float32Array;  // length MAX_ACTIONS, softmax over valid actions only
  value: number;
  logits: Float32Array; // length MAX_ACTIONS, invalid entries are -1e9
}

function toF32(a: ArrayLike<number>, expected: number, name: string): Float32Array {
  if (a.length !== expected) {
    throw new Error(`InferNetwork: weight '${name}' has length ${a.length}, expected ${expected}`);
  }
  return Float32Array.from(a as ArrayLike<number>);
}

export class InferNetwork {
  private readonly w1: Float32Array; private readonly b1: Float32Array;
  private readonly ln1g: Float32Array; private readonly ln1b: Float32Array;
  private readonly w2: Float32Array; private readonly b2: Float32Array;
  private readonly ln2g: Float32Array; private readonly ln2b: Float32Array;
  private readonly w3: Float32Array; private readonly b3: Float32Array;
  private readonly ln3g: Float32Array; private readonly ln3b: Float32Array;
  private readonly wp: Float32Array; private readonly bp: Float32Array;
  private readonly wv1: Float32Array; private readonly bv1: Float32Array;
  private readonly wv2: Float32Array; private readonly bv2: Float32Array;

  constructor(weights: InferNetworkWeights) {
    this.w1 = toF32(weights.w1, FEATURE_SIZE * HIDDEN, 'w1');
    this.b1 = toF32(weights.b1, HIDDEN, 'b1');
    this.ln1g = toF32(weights.ln1g, HIDDEN, 'ln1g');
    this.ln1b = toF32(weights.ln1b, HIDDEN, 'ln1b');
    this.w2 = toF32(weights.w2, HIDDEN * HIDDEN, 'w2');
    this.b2 = toF32(weights.b2, HIDDEN, 'b2');
    this.ln2g = toF32(weights.ln2g, HIDDEN, 'ln2g');
    this.ln2b = toF32(weights.ln2b, HIDDEN, 'ln2b');
    this.w3 = toF32(weights.w3, HIDDEN * HIDDEN, 'w3');
    this.b3 = toF32(weights.b3, HIDDEN, 'b3');
    this.ln3g = toF32(weights.ln3g, HIDDEN, 'ln3g');
    this.ln3b = toF32(weights.ln3b, HIDDEN, 'ln3b');
    this.wp = toF32(weights.wp, HIDDEN * MAX_ACTIONS, 'wp');
    this.bp = toF32(weights.bp, MAX_ACTIONS, 'bp');
    this.wv1 = toF32(weights.wv1, HIDDEN * VALUE_HIDDEN, 'wv1');
    this.bv1 = toF32(weights.bv1, VALUE_HIDDEN, 'bv1');
    this.wv2 = toF32(weights.wv2, VALUE_HIDDEN, 'wv2');
    this.bv2 = toF32(weights.bv2, 1, 'bv2');
  }

  /**
   * Load from the section-4 weight JSON document (`monopdeal-ppo-v2` format).
   * Accepts the full document (meta fields + `weights` object).
   */
  static fromJSON(json: unknown): InferNetwork {
    const doc = json as Record<string, unknown>;
    if (doc === null || typeof doc !== 'object') {
      throw new Error('InferNetwork.fromJSON: expected a JSON object');
    }
    if (doc.format !== undefined && doc.format !== 'monopdeal-ppo-v2') {
      throw new Error(`InferNetwork.fromJSON: unsupported format '${String(doc.format)}' (expected 'monopdeal-ppo-v2')`);
    }
    if (doc.arch !== undefined && doc.arch !== 'ln-resmlp-v1') {
      throw new Error(`InferNetwork.fromJSON: unsupported arch '${String(doc.arch)}' (expected 'ln-resmlp-v1')`);
    }
    if (doc.featureSize !== undefined && doc.featureSize !== FEATURE_SIZE) {
      throw new Error(`InferNetwork.fromJSON: featureSize ${String(doc.featureSize)} != ${FEATURE_SIZE}`);
    }
    if (doc.maxActions !== undefined && doc.maxActions !== MAX_ACTIONS) {
      throw new Error(`InferNetwork.fromJSON: maxActions ${String(doc.maxActions)} != ${MAX_ACTIONS}`);
    }
    const weights = (doc.weights ?? doc) as Record<string, unknown>;
    return new InferNetwork(weights as unknown as InferNetworkWeights);
  }

  forward(input: Float32Array, mask: boolean[]): InferForwardResult {
    if (input.length !== FEATURE_SIZE) {
      throw new Error(`InferNetwork.forward: input length ${input.length}, expected ${FEATURE_SIZE}`);
    }
    if (mask.length !== MAX_ACTIONS) {
      throw new Error(`InferNetwork.forward: mask length ${mask.length}, expected ${MAX_ACTIONS}`);
    }

    // h1 = ReLU(LN(Linear(input)))
    const h1lin = new Float32Array(HIDDEN);
    h1lin.set(this.b1);
    for (let i = 0; i < FEATURE_SIZE; i++) {
      const inp = input[i];
      if (inp === 0) continue;
      const off = i * HIDDEN;
      for (let j = 0; j < HIDDEN; j++) h1lin[j] += inp * this.w1[off + j];
    }
    const h1 = relu(layerNorm(h1lin, this.ln1g, this.ln1b));

    // h2 = ReLU(LN(Linear(h1)))
    const h2lin = new Float32Array(HIDDEN);
    h2lin.set(this.b2);
    for (let i = 0; i < HIDDEN; i++) {
      const val = h1[i];
      if (val === 0) continue;
      const off = i * HIDDEN;
      for (let j = 0; j < HIDDEN; j++) h2lin[j] += val * this.w2[off + j];
    }
    const h2 = relu(layerNorm(h2lin, this.ln2g, this.ln2b));

    // h3 = ReLU(LN(Linear(h2) + h1))  (residual from h1, pre-LN)
    const h3lin = new Float32Array(HIDDEN);
    for (let j = 0; j < HIDDEN; j++) h3lin[j] = this.b3[j] + h1[j];
    for (let i = 0; i < HIDDEN; i++) {
      const val = h2[i];
      if (val === 0) continue;
      const off = i * HIDDEN;
      for (let j = 0; j < HIDDEN; j++) h3lin[j] += val * this.w3[off + j];
    }
    const h3 = relu(layerNorm(h3lin, this.ln3g, this.ln3b));

    // Policy head: logits = Linear(h3), invalid masked to -1e9
    const logits = new Float32Array(MAX_ACTIONS);
    logits.set(this.bp);
    for (let i = 0; i < HIDDEN; i++) {
      const val = h3[i];
      if (val === 0) continue;
      const off = i * MAX_ACTIONS;
      for (let j = 0; j < MAX_ACTIONS; j++) logits[j] += val * this.wp[off + j];
    }
    for (let j = 0; j < MAX_ACTIONS; j++) {
      if (!mask[j]) logits[j] = INVALID_LOGIT;
    }
    const probs = softmax(logits);

    // Value head: Linear(512->128) -> ReLU -> Linear(128->1)
    const vh1pre = new Float32Array(VALUE_HIDDEN);
    vh1pre.set(this.bv1);
    for (let i = 0; i < HIDDEN; i++) {
      const val = h3[i];
      if (val === 0) continue;
      const off = i * VALUE_HIDDEN;
      for (let j = 0; j < VALUE_HIDDEN; j++) vh1pre[j] += val * this.wv1[off + j];
    }
    let value = this.bv2[0];
    for (let j = 0; j < VALUE_HIDDEN; j++) {
      const v = vh1pre[j];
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
    if (best < 0) throw new Error('InferNetwork.argmaxAction: mask has no valid action');
    return best;
  }
}

// ─── Math helpers ──────────────────────────────────────────────────────────

/** out[j] = gamma[j] * (x[j] - mean) / sqrt(var + eps) + beta[j] (biased var, eps 1e-5). */
function layerNorm(x: Float32Array, gamma: Float32Array, beta: Float32Array): Float32Array {
  const n = x.length;
  let mean = 0;
  for (let j = 0; j < n; j++) mean += x[j];
  mean /= n;
  let variance = 0;
  for (let j = 0; j < n; j++) {
    const d = x[j] - mean;
    variance += d * d;
  }
  variance /= n;
  const invStd = 1 / Math.sqrt(variance + LN_EPS);
  const out = new Float32Array(n);
  for (let j = 0; j < n; j++) {
    out[j] = gamma[j] * (x[j] - mean) * invStd + beta[j];
  }
  return out;
}

function relu(x: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  for (let j = 0; j < x.length; j++) out[j] = x[j] > 0 ? x[j] : 0;
  return out;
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
