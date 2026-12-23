import type { PropertyColor } from '@monopoly-deal/shared';

// ─── Global action index layout (spec section 2.1, MAX_ACTIONS = 128) ──────
//
//   0        end-turn
//   1..15    play hand slot i (default mode; params collected via `param`
//            contexts BEFORE the engine is committed)
//   16..30   bank hand slot i as money (opts.asMoney)
//   31       enter rearrange mode (own turn, only if wildcards on my table)
//   32..46   param slots (shared by every param context; 15 slots)
//   47       param cancel (pre-commit param contexts only; pops one level)
//   48..62   payment: pay with payable-pool slot i (15 slots)
//   63       payment: finish
//   64..78   discard hand slot i (15 slots)
//   79       respond: accept / counter a JSN chain with JSN
//   80       respond: reject with JSN / decline a JSN counter
//   81       rearrange: skip (exit rearrange mode)
//   82..96   rearrange: wildcard slot i (wildcards on my table, 15 slots)
//   97..127  reserved

export const MAX_ACTIONS = 128;

export const IDX_END_TURN = 0;
export const IDX_PLAY_SLOT_BASE = 1;   // 1..15
export const IDX_BANK_SLOT_BASE = 16;  // 16..30
export const IDX_ENTER_REARRANGE = 31;
export const IDX_PARAM_SLOT_BASE = 32; // 32..46
export const IDX_PARAM_CANCEL = 47;
export const IDX_PAY_SLOT_BASE = 48;   // 48..62
export const IDX_PAY_FINISH = 63;
export const IDX_DISCARD_SLOT_BASE = 64; // 64..78
export const IDX_RESPOND_ACCEPT = 79;
export const IDX_RESPOND_REJECT = 80;
export const IDX_REARRANGE_SKIP = 81;
export const IDX_REARRANGE_SLOT_BASE = 82; // 82..96

export const MAX_HAND_SLOTS = 15;
export const MAX_PARAM_SLOTS = 15;
export const MAX_POOL_SLOTS = 15;

export type DecisionContextKind =
  | 'turn-action' | 'param' | 'payment' | 'discard' | 'respond' | 'rearrange';

/** Order used for the context one-hot in FeatureEncoder (spec section 3).
 *  The type union has 6 kinds; the one-hot block reserves 8 slots
 *  (slots 6-7 stay zero). */
export const DECISION_KIND_ORDER: DecisionContextKind[] = [
  'turn-action', 'param', 'payment', 'discard', 'respond', 'rearrange',
];

export type ParamKind =
  | 'wildcard-color'
  | 'upgrade-set'
  | 'target-opponent'
  | 'steal-card'
  | 'db-set'
  | 'fd-their-card'
  | 'fd-my-card'
  | 'rent-color'
  | 'rent-target'
  | 'rent-dtr'
  | 'rearrange-color';

/** Semantic descriptor of a candidate, populated by the same enumerators the
 *  driver uses (contexts.ts). Optional: the v2 flat-feature path ignores it.
 *  Consumed by the v3 candidate-centric encoder (docs/architecture-v3.md). */
export interface CandidateSem {
  cardId?: string;           // involved card (play/bank/pay/discard/rearrange slots)
  color?: PropertyColor;     // target color (color params)
  targetPlayerId?: string;   // target opponent
  targetCardId?: string;     // target card (steal-card, fd-their-card)
  offeredCardId?: string;    // offered card (fd-my-card)
  targetSetColor?: PropertyColor; // target set (db-set, upgrade-set)
  dtrCardId?: string;        // stacked DTR (rent-dtr)
  finishDtr?: boolean;       // close the rent-dtr level
}

export interface DecisionCandidate {
  index: number;
  label: string;
  sem?: CandidateSem;
}

export interface DecisionPoint {
  kind: DecisionContextKind;
  paramKind?: ParamKind;         // when kind === 'param'
  candidates: DecisionCandidate[];
  mask: boolean[];               // length MAX_ACTIONS
  // context info for the feature encoder:
  activeCardId?: string;
  amountOwed?: number;
  amountPaidSoFar?: number;
  /** Number of param levels still to resolve (incl. current). Extension of
   *  the spec interface, needed by FeatureEncoder's paramChainDepth scalar. */
  paramChainDepth?: number;
}

/** Info passed to FeatureEncoder.encodeState (spec section 3). */
export interface DecisionInfo {
  kind?: DecisionContextKind;
  activeCardId?: string;
  amountOwed?: number;
  amountPaidSoFar?: number;
  paramChainDepth?: number;
}

/** A resolved param candidate: label + mutation of the assembled opts. */
export interface ParamCandidate {
  label: string;
  color?: PropertyColor;
  targetPlayerId?: string;
  targetCardId?: string;
  offeredCardId?: string;
  targetSetColor?: PropertyColor;
  dtrCardId?: string;            // rent-dtr: stack this DTR (stay in context)
  finishDtr?: boolean;           // rent-dtr slot 32: close the level
}
