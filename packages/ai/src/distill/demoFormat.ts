/**
 * Shared demo-dataset format types for the distill recorders
 * (record.ts, record-dagger.ts). Kept in a separate module because both
 * recorders are CLI entry points that run main() at import time.
 *
 * Formats (docs/architecture-v3.md section 7):
 *   v1 — flat obs.f32 (N*288) / actions.i32 / masks.u8  ('monopdeal-demos-v1')
 *   v3 — ragged candidate-centric ctx/cards/cands + offsets
 *        ('monopdeal-demos-v3')
 */

import type { V3Obs } from '../features/CandidateEncoder.js';

export type DemoFormat = 'v1' | 'v3';

/** One recorded primitive decision. v1: flat obs; v3: ragged
 *  candidate-centric observation. */
export type StepRecord =
  | { format: 'v1'; obs: Float32Array; mask: boolean[]; action: number }
  | { format: 'v3'; enc: V3Obs; action: number };
