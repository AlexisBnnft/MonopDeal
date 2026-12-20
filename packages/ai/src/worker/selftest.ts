/**
 * Acceptance test for the headless stdio worker (docs/rl-architecture.md
 * section 5).
 *
 * Run from the repo root:  npx -y tsx packages/ai/src/worker/selftest.ts
 *
 * Builds the worker via scripts/build-worker.sh, spawns the bundle as a
 * subprocess, and plays two full episodes over the JSON-lines protocol with
 * random-valid actions (picked from the mask with a seeded RNG):
 *   1. 3 players: agent + 2 heuristic opponents (medium, hoarder)
 *   2. 2 players: agent + 1 'policy' opponent driven by a random-weights
 *      v2 JSON generated here (packages/ai/data/best-model.json is the OLD
 *      256/95 format and incompatible with InferNetwork's 288/128).
 *
 * Asserts every packet: obs is 288 finite floats, mask is 128 bools with at
 * least one true (non-done packets), reward is finite, and the episode
 * completes (done with a winner or a clean truncation). Prints episode
 * length and total reward per episode.
 */

import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import * as path from 'node:path';
import * as readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { InferNetwork, FEATURE_SIZE, MAX_ACTIONS } from '../infer/InferNetwork.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../..');
const WORKER_PATH = path.join(ROOT, 'packages/ai/dist/worker.mjs');
const WEIGHTS_PATH = path.join(ROOT, 'packages/ai/dist/selftest-random-weights.json');

const MAX_STEPS = 3000;

// ─── Seeded RNG (mulberry32, same as scripts/decisions-smoke.ts) ────────────
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ─── Random-weights v2 JSON (monopdeal-ppo-v2 / ln-resmlp-v1) ──────────────
function randomWeightsJson(seed: number): string {
  const rng = mulberry32(seed);
  const rand = (n: number, scale: number): number[] =>
    Array.from({ length: n }, () => (rng() * 2 - 1) * scale);
  const ones = (n: number): number[] => new Array(n).fill(1);

  const weights = {
    w1: rand(FEATURE_SIZE * 512, 0.05), b1: rand(512, 0.05),
    ln1g: ones(512), ln1b: rand(512, 0.05),
    w2: rand(512 * 512, 0.02), b2: rand(512, 0.05),
    ln2g: ones(512), ln2b: rand(512, 0.05),
    w3: rand(512 * 512, 0.02), b3: rand(512, 0.05),
    ln3g: ones(512), ln3b: rand(512, 0.05),
    wp: rand(512 * MAX_ACTIONS, 0.05), bp: rand(MAX_ACTIONS, 0.05),
    wv1: rand(512 * 128, 0.05), bv1: rand(128, 0.05),
    wv2: rand(128, 0.05), bv2: rand(1, 0.05),
  };

  // Validate shapes against InferNetwork before writing.
  new InferNetwork(weights);

  return JSON.stringify({
    format: 'monopdeal-ppo-v2',
    arch: 'ln-resmlp-v1',
    algorithm: 'ppo-torch',
    featureSize: FEATURE_SIZE,
    maxActions: MAX_ACTIONS,
    checkpointId: 'selftest-random-weights',
    trainedAt: new Date().toISOString(),
    weights,
  });
}

// ─── Worker subprocess client ──────────────────────────────────────────────
interface WorkerMsg {
  type: string;
  obs?: number[];
  mask?: boolean[];
  reward?: number;
  done?: boolean;
  info?: { context: string; winner: boolean | null; turns: number; truncated: boolean };
  message?: string;
}

class WorkerClient {
  private proc: ChildProcess;
  private rl: readline.Interface;
  private queue: WorkerMsg[] = [];
  private waiters: ((msg: WorkerMsg) => void)[] = [];

  constructor(workerPath: string) {
    this.proc = spawn(process.execPath, [workerPath], {
      stdio: ['pipe', 'pipe', 'inherit'],
    });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on('line', (line) => {
      let msg: WorkerMsg;
      try {
        msg = JSON.parse(line);
      } catch {
        msg = { type: 'error', message: `unparseable worker line: ${line.slice(0, 200)}` };
      }
      const waiter = this.waiters.shift();
      if (waiter) waiter(msg);
      else this.queue.push(msg);
    });
    this.proc.on('exit', (code) => {
      const err = { type: 'error', message: `worker exited early (code ${code})` } as WorkerMsg;
      while (this.waiters.length) this.waiters.shift()!(err);
    });
  }

  send(obj: unknown): Promise<WorkerMsg> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error(`timeout waiting for worker response to ${JSON.stringify(obj)}`)),
        120000);
      timer.unref();
      this.waiters.push((msg) => {
        clearTimeout(timer);
        resolve(msg);
      });
      this.proc.stdin!.write(JSON.stringify(obj) + '\n', (err) => {
        if (err) {
          clearTimeout(timer);
          reject(err);
        }
      });
    });
  }

  async close(): Promise<void> {
    try {
      this.proc.stdin!.write(JSON.stringify({ cmd: 'close' }) + '\n');
    } catch { /* already gone */ }
    this.rl.close();
    this.proc.kill();
  }
}

// ─── Assertions ────────────────────────────────────────────────────────────
function assert(cond: boolean, message: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${message}`);
}

function checkPacket(pkt: WorkerMsg, label: string): void {
  assert(pkt.type === 'obs', `${label}: expected type 'obs', got ${JSON.stringify(pkt).slice(0, 300)}`);
  const obs = pkt.obs!;
  const mask = pkt.mask!;
  assert(Array.isArray(obs) && obs.length === FEATURE_SIZE,
    `${label}: obs length ${obs?.length} != ${FEATURE_SIZE}`);
  for (let i = 0; i < obs.length; i++) {
    assert(typeof obs[i] === 'number' && Number.isFinite(obs[i]),
      `${label}: obs[${i}] is not a finite number (${obs[i]})`);
  }
  assert(Array.isArray(mask) && mask.length === MAX_ACTIONS,
    `${label}: mask length ${mask?.length} != ${MAX_ACTIONS}`);
  for (let i = 0; i < mask.length; i++) {
    assert(typeof mask[i] === 'boolean', `${label}: mask[${i}] is not a boolean`);
  }
  assert(typeof pkt.reward === 'number' && Number.isFinite(pkt.reward),
    `${label}: reward is not finite (${pkt.reward})`);
  assert(typeof pkt.done === 'boolean', `${label}: done is not a boolean`);
  const info = pkt.info!;
  assert(info && typeof info.context === 'string', `${label}: info.context missing`);
  assert(typeof info.turns === 'number', `${label}: info.turns missing`);
  assert(typeof info.truncated === 'boolean', `${label}: info.truncated missing`);
  assert(info.winner === null || typeof info.winner === 'boolean', `${label}: info.winner invalid`);
  if (!pkt.done) {
    assert(mask.some(Boolean), `${label}: non-done packet has an all-false mask`);
  }
}

// ─── Episode driver ────────────────────────────────────────────────────────
interface EpisodeResult {
  steps: number;
  totalReward: number;
  winner: boolean | null;
  truncated: boolean;
  turns: number;
  finalContext: string;
}

async function runEpisode(
  client: WorkerClient,
  resetMsg: unknown,
  seed: number,
  label: string,
): Promise<EpisodeResult> {
  const rng = mulberry32(seed);
  let pkt = await client.send(resetMsg);
  checkPacket(pkt, `${label} reset`);

  let steps = 0;
  let totalReward = pkt.reward!;

  while (!pkt.done) {
    const valid: number[] = [];
    for (let i = 0; i < MAX_ACTIONS; i++) if (pkt.mask![i]) valid.push(i);
    assert(valid.length > 0, `${label}: empty mask at step ${steps}`);
    const action = valid[Math.floor(rng() * valid.length)];

    pkt = await client.send({ cmd: 'step', action });
    checkPacket(pkt, `${label} step ${steps} (action ${action})`);
    totalReward += pkt.reward!;
    steps++;
    assert(steps <= MAX_STEPS, `${label}: episode exceeded ${MAX_STEPS} steps without done`);
  }

  const info = pkt.info!;
  assert(info.winner !== null || info.truncated,
    `${label}: done without winner and without truncation`);

  return {
    steps,
    totalReward,
    winner: info.winner,
    truncated: info.truncated,
    turns: info.turns,
    finalContext: info.context,
  };
}

// ─── Main ──────────────────────────────────────────────────────────────────
async function main(): Promise<void> {
  console.log('── Worker selftest (spec section 5) ──────────────────────');

  console.log('[1/4] Building worker via scripts/build-worker.sh...');
  execFileSync('bash', [path.join(ROOT, 'scripts/build-worker.sh')], {
    cwd: ROOT,
    stdio: 'inherit',
  });

  console.log('[2/4] Generating random-weights v2 JSON for the policy opponent...');
  writeFileSync(WEIGHTS_PATH, randomWeightsJson(20260314));
  console.log(`      wrote ${WEIGHTS_PATH}`);

  const client = new WorkerClient(WORKER_PATH);
  try {
    console.log('[3/4] Episode A: agent vs 2 heuristic opponents (medium, hoarder)...');
    const a = await runEpisode(client, {
      cmd: 'reset',
      seed: 7,
      playerCount: 3,
      opponents: [{ kind: 'medium' }, { kind: 'hoarder' }],
    }, 101, 'A');
    console.log(`      done: steps=${a.steps} turns=${a.turns} winner(agent)=${a.winner} ` +
      `truncated=${a.truncated} totalReward=${a.totalReward.toFixed(3)}`);

    console.log('[4/4] Episode B: agent vs 1 policy opponent (random v2 weights)...');
    const b = await runEpisode(client, {
      cmd: 'reset',
      seed: 99,
      playerCount: 2,
      opponents: [{ kind: 'policy', weightsPath: WEIGHTS_PATH }],
    }, 202, 'B');
    console.log(`      done: steps=${b.steps} turns=${b.turns} winner(agent)=${b.winner} ` +
      `truncated=${b.truncated} totalReward=${b.totalReward.toFixed(3)}`);

    console.log('\nSELFTEST PASSED');
  } finally {
    await client.close();
  }
}

main().catch((err) => {
  console.error('\nSELFTEST FAILED');
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
