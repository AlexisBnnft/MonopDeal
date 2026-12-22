/**
 * loadPolicy — version-dispatched policy loading and forward for the v2
 * (flat 288-d, `monopdeal-ppo-v2` / ln-resmlp-v1) and v3 (candidate-centric,
 * `monopdeal-ppo-v3` / cand-centric-v1) architectures
 * (docs/rl-architecture.md section 4, docs/architecture-v3.md).
 *
 * Call sites (worker policy seats, arena, eval) load weights through
 * `loadPolicyNet(doc)` and run decisions through `encodeForPolicy` +
 * `forwardPolicy`, which dispatch on the loaded version. The v2 champion
 * stays loadable and evaluable as a baseline next to v3 policies.
 */

import type { AnyCard, GameState } from '@monopoly-deal/shared';
import type { DecisionPoint } from '../../../server/src/game/ai/decisions/types.js';
import { encodeState } from '../features/FeatureEncoder.js';
import { encodeV3, type V3Obs } from '../features/CandidateEncoder.js';
import { InferNetwork, type InferForwardResult } from './InferNetwork.js';
import { InferNetworkV3, type V3ForwardResult } from './InferNetworkV3.js';

export type PolicyNet =
  | { version: 2; net: InferNetwork }
  | { version: 3; net: InferNetworkV3 };

export type PolicyInput =
  | { version: 2; obs: Float32Array; mask: boolean[] }
  | { version: 3; obs: V3Obs };

/** Load a weight JSON document, dispatching on its `format` tag. */
export function loadPolicyNet(doc: unknown): PolicyNet {
  const format = (doc as Record<string, unknown> | null)?.format;
  if (format === 'monopdeal-ppo-v3') {
    return { version: 3, net: InferNetworkV3.fromJSON(doc) };
  }
  // v2 documents carry format 'monopdeal-ppo-v2' (or none for very old
  // layouts — InferNetwork.fromJSON validates what it accepts).
  return { version: 2, net: InferNetwork.fromJSON(doc) };
}

/** Encode the current decision point into the input matching the net version. */
export function encodeForPolicy(
  net: PolicyNet,
  state: GameState, hand: AnyCard[], myId: string,
  dp: DecisionPoint, discardPile?: AnyCard[],
): PolicyInput {
  if (net.version === 3) {
    return { version: 3, obs: encodeV3(state, hand, myId, dp, discardPile) };
  }
  const info = {
    kind: dp.kind,
    activeCardId: dp.activeCardId,
    amountOwed: dp.amountOwed,
    amountPaidSoFar: dp.amountPaidSoFar,
    paramChainDepth: dp.paramChainDepth,
  };
  return {
    version: 2,
    obs: encodeState(state, hand, myId, info, discardPile),
    mask: [...dp.mask],
  };
}

/** Run the forward pass for the input's version. Returns probs over the 128
 *  primitive actions, the value estimate, and the masked logits. */
export function forwardPolicy(net: PolicyNet, input: PolicyInput): InferForwardResult | V3ForwardResult {
  if (net.version === 3 && input.version === 3) {
    return net.net.forward(input.obs);
  }
  if (net.version === 2 && input.version === 2) {
    return net.net.forward(input.obs, input.mask);
  }
  throw new Error(`forwardPolicy: net version ${net.version} != input version ${input.version}`);
}

/** Greedy argmax over valid actions for a policy net + encoded input. */
export function argmaxPolicy(net: PolicyNet, input: PolicyInput): number {
  const mask = input.version === 3 ? input.obs.mask : input.mask;
  const { probs } = forwardPolicy(net, input);
  if (net.version === 3) {
    return (net.net as InferNetworkV3).argmaxAction(probs, mask);
  }
  return (net.net as InferNetwork).argmaxAction(probs, mask);
}
