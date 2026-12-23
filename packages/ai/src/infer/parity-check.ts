/**
 * Parity check (docs/rl-architecture.md section 4, docs/architecture-v3.md):
 * loads weights exported from the PyTorch policy (TorchPolicy v2 or
 * TorchPolicyV3) into the matching TS network (InferNetwork / InferNetworkV3),
 * runs forward on the same fixed input, and compares against the PyTorch
 * reference outputs.
 *
 * Usage: npx -y tsx packages/ai/src/infer/parity-check.ts <weights.json> <expected.json>
 *
 * expected.json v2: { "input": number[288], "mask": boolean[128],
 *                     "probs": number[128], "value": number }
 * expected.json v3: { "arch": "v3", "ctx": number[97], "cards": number[],
 *                     "nCards": number, "cands": number[], "candIdx": number[],
 *                     "nCands": number, "mask": boolean[128],
 *                     "probs": number[128], "value": number }
 * Prints a JSON result line to stdout; exit code 0 iff max abs diff < 1e-4
 * on both probs and value.
 */

import { readFileSync } from 'node:fs';
import { InferNetwork, FEATURE_SIZE, MAX_ACTIONS } from './InferNetwork.js';
import { InferNetworkV3 } from './InferNetworkV3.js';
import { CTX_RAW, CARD_RAW, CAND_RAW, type V3Obs } from '../features/CandidateEncoder.js';

const TOLERANCE = 1e-4;

function compare(probs: Float32Array, value: number, expected: { probs: number[]; value: number }): void {
  const expectedProbs = expected.probs;
  let maxProbDiff = 0;
  let worstIdx = -1;
  for (let i = 0; i < MAX_ACTIONS; i++) {
    const d = Math.abs(probs[i] - expectedProbs[i]);
    if (d > maxProbDiff) {
      maxProbDiff = d;
      worstIdx = i;
    }
  }
  const valueDiff = Math.abs(value - expected.value);

  const pass = maxProbDiff < TOLERANCE && valueDiff < TOLERANCE;
  console.log(JSON.stringify({
    pass,
    maxProbDiff,
    worstProbIdx: worstIdx,
    valueDiff,
    tsValue: value,
    torchValue: expected.value,
    tolerance: TOLERANCE,
  }));
  process.exit(pass ? 0 : 1);
}

function main(): void {
  const [weightsPath, expectedPath] = process.argv.slice(2);
  if (!weightsPath || !expectedPath) {
    console.error('usage: parity-check.ts <weights.json> <expected.json>');
    process.exit(2);
  }

  const weightsDoc = JSON.parse(readFileSync(weightsPath, 'utf8'));
  const expected = JSON.parse(readFileSync(expectedPath, 'utf8'));

  if (weightsDoc.format === 'monopdeal-ppo-v3' || expected.arch === 'v3') {
    // ─── v3 candidate-centric parity ────────────────────────────────────
    const obs: V3Obs = {
      ctx: Float32Array.from(expected.ctx as number[]),
      cards: Float32Array.from(expected.cards as number[]),
      nCards: expected.nCards as number,
      cands: Float32Array.from(expected.cands as number[]),
      candIdx: Int32Array.from(expected.candIdx as number[]),
      nCands: expected.nCands as number,
      mask: expected.mask as boolean[],
    };
    if (obs.ctx.length !== CTX_RAW) throw new Error(`bad ctx length ${obs.ctx.length}`);
    if (obs.cards.length !== obs.nCards * CARD_RAW) throw new Error('bad cards length');
    if (obs.cands.length !== obs.nCands * CAND_RAW) throw new Error('bad cands length');
    if (obs.candIdx.length !== obs.nCands) throw new Error('bad candIdx length');
    if (obs.mask.length !== MAX_ACTIONS) throw new Error(`bad mask length ${obs.mask.length}`);

    const net = InferNetworkV3.fromJSON(weightsDoc);
    const { probs, value } = net.forward(obs);
    compare(probs, value, expected);
    return;
  }

  // ─── v2 flat parity ────────────────────────────────────────────────────
  const input = Float32Array.from(expected.input as number[]);
  const mask = expected.mask as boolean[];
  if (input.length !== FEATURE_SIZE) throw new Error(`bad input length ${input.length}`);
  if (mask.length !== MAX_ACTIONS) throw new Error(`bad mask length ${mask.length}`);

  const net = InferNetwork.fromJSON(weightsDoc);
  const { probs, value } = net.forward(input, mask);
  compare(probs, value, expected);
}

main();
