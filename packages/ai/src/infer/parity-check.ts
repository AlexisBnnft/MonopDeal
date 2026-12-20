/**
 * Parity check (docs/rl-architecture.md section 4): loads weights exported from
 * the PyTorch TorchPolicy into InferNetwork, runs forward on the same fixed
 * input/mask, and compares against the PyTorch reference outputs.
 *
 * Usage: npx -y tsx packages/ai/src/infer/parity-check.ts <weights.json> <expected.json>
 *
 * expected.json: { "input": number[288], "mask": boolean[128],
 *                  "probs": number[128], "value": number }
 * Prints a JSON result line to stdout; exit code 0 iff max abs diff < 1e-4
 * on both probs and value.
 */

import { readFileSync } from 'node:fs';
import { InferNetwork, FEATURE_SIZE, MAX_ACTIONS } from './InferNetwork.js';

const TOLERANCE = 1e-4;

function main(): void {
  const [weightsPath, expectedPath] = process.argv.slice(2);
  if (!weightsPath || !expectedPath) {
    console.error('usage: parity-check.ts <weights.json> <expected.json>');
    process.exit(2);
  }

  const weightsDoc = JSON.parse(readFileSync(weightsPath, 'utf8'));
  const expected = JSON.parse(readFileSync(expectedPath, 'utf8'));

  const input = Float32Array.from(expected.input as number[]);
  const mask = expected.mask as boolean[];
  if (input.length !== FEATURE_SIZE) throw new Error(`bad input length ${input.length}`);
  if (mask.length !== MAX_ACTIONS) throw new Error(`bad mask length ${mask.length}`);

  const net = InferNetwork.fromJSON(weightsDoc);
  const { probs, value } = net.forward(input, mask);

  const expectedProbs = expected.probs as number[];
  let maxProbDiff = 0;
  let worstIdx = -1;
  for (let i = 0; i < MAX_ACTIONS; i++) {
    const d = Math.abs(probs[i] - expectedProbs[i]);
    if (d > maxProbDiff) {
      maxProbDiff = d;
      worstIdx = i;
    }
  }
  const valueDiff = Math.abs(value - (expected.value as number));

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

main();
