// Mock MonopDeal worker — implements the section-5 stdio JSON-lines protocol
// with random observations/masks/rewards. Used by scripts/smoke_test.py when
// the real esbuild bundle (packages/ai/dist/worker.mjs) does not exist yet.
//
// Protocol (one JSON line per command, one JSON line per response):
//   -> {"cmd":"reset","seed":int,"playerCount":int,"opponents":[...]}
//   -> {"cmd":"step","action":int}
//   -> {"cmd":"close"}
//   <- {"type":"obs","obs":[288 floats],"mask":[128 bools],"reward":float,
//       "done":bool,"info":{"context":string,"winner":bool|null,"turns":int,"truncated":bool}}
//   <- {"type":"error","message":string}
//
// Episodes last 30-59 steps; terminal reward is +1 (win) or -1 (loss) with a
// small per-step shaped reward that weakly depends on the action taken, so
// PPO has a real (if trivial) signal to fit during the smoke-test burst.

import readline from 'node:readline';

const FEATURE_SIZE = 288;
const MAX_ACTIONS = 128;

let rngState = 1;
function rand() {
  // mulberry32
  rngState |= 0;
  rngState = (rngState + 0x6d2b79f5) | 0;
  let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

let stepCount = 0;
let episodeLen = 40;

function makeObs() {
  const obs = new Array(FEATURE_SIZE);
  for (let i = 0; i < FEATURE_SIZE; i++) obs[i] = rand() * 2 - 1;
  return obs;
}

function makeMask() {
  const mask = new Array(MAX_ACTIONS).fill(false);
  const n = 1 + Math.floor(rand() * 20);
  for (let k = 0; k < n; k++) mask[Math.floor(rand() * MAX_ACTIONS)] = true;
  if (!mask.some(Boolean)) mask[0] = true;
  return mask;
}

function respond(reward, done, info) {
  process.stdout.write(
    JSON.stringify({
      type: 'obs',
      obs: makeObs(),
      mask: makeMask(),
      reward,
      done,
      info,
    }) + '\n',
  );
}

function respondError(message) {
  process.stdout.write(JSON.stringify({ type: 'error', message }) + '\n');
}

const rl = readline.createInterface({ input: process.stdin });

rl.on('line', (line) => {
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    respondError(`invalid JSON: ${line.slice(0, 120)}`);
    return;
  }

  if (msg.cmd === 'reset') {
    rngState = (msg.seed ?? 1) >>> 0;
    stepCount = 0;
    episodeLen = 30 + Math.floor(rand() * 30);
    respond(0, false, { context: 'mock', winner: null, turns: 0, truncated: false });
  } else if (msg.cmd === 'step') {
    const action = Number.isInteger(msg.action) ? msg.action : -1;
    stepCount++;
    const done = stepCount >= episodeLen;
    // Small shaped reward with a weak action-dependent signal + terminal +/-1.
    let reward = (rand() - 0.5) * 0.04 + (action % 5 === stepCount % 5 ? 0.02 : -0.02);
    const info = { context: 'mock', winner: null, turns: stepCount, truncated: false };
    if (done) {
      const win = rand() < 0.5;
      reward += win ? 1 : -1;
      info.winner = win;
    }
    respond(reward, done, info);
  } else if (msg.cmd === 'close') {
    process.exit(0);
  } else {
    respondError(`unknown cmd: ${JSON.stringify(msg).slice(0, 120)}`);
  }
});
