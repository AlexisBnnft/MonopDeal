/**
 * Headless stdio worker — binary frame protocol (v2) with legacy JSON-lines
 * auto-detection. One subprocess per env; Python (or the selftest) drives it.
 *
 * Binary frames (v2, used by worker_env.py by default):
 *   in : [0x01][u32le jsonLen][json reset config]   reset (JSON payload, rare)
 *        [0x02][i32le action]                        step (hot path, 5 bytes)
 *        [0x03]                                      close
 *   out: [0x01][288 f32le obs][128 u8 mask][f64le reward][u8 flags]
 *        [u32le turns][u16le ctxLen][ctx utf8]       obs (hot path)
 *        [0x02][u32le len][utf8 message]             error
 *   flags: bit0 done, bit1 truncated, bits2-3 winner (0=null, 1=false, 2=true)
 *
 * Binary frames v3 (reset config arch='v3', candidate-centric —
 * docs/architecture-v3.md section 6): same input frames; the obs output frame
 * is variable-length:
 *   out: [0x01][ctx 97 f32le][u32le nCards][cards nCards*53 f32le]
 *        [u32le nCands][cands nCands*143 f32le][candIdx nCands i32le]
 *        [128 u8 mask][f64le reward][u8 flags][u32le turns]
 *        [u16le ctxLen][ctx utf8]
 *
 * Legacy JSON-lines (v1) is auto-detected when the first input byte is '{'
 * (kept for the TS selftest and any old client):
 *   in : {"cmd":"reset","seed":int,"playerCount":int,"opponents":[...]}
 *        {"cmd":"step","action":int}  {"cmd":"close"}
 *   out: {"type":"obs","obs":[...],"mask":[...],"reward":float,"done":bool,
 *         "info":{"context":string,"winner":bool|null,"turns":int,"truncated":bool}}
 *        {"type":"error","message":string}
 *
 * Why binary: the JSON obs frame (~3-5 KB of text per step) cost ~25-30% of
 * per-step time in benchmarks (python json.loads + node JSON.stringify on the
 * hot path). Binary frames are fixed-size and parsed with np.frombuffer.
 *
 * Bundled to packages/ai/dist/worker.mjs by scripts/build-worker.sh.
 */

import { Episode, type ObsPacket, type ResetConfig } from './episode.js';
import { CARD_RAW, CAND_RAW, CTX_RAW } from '../features/CandidateEncoder.js';

let episode: Episode | null = null;

// ─── v2 binary output frames ────────────────────────────────────────────────

const OBS_FLOATS = 288;
const MASK_BYTES = 128;

function sendObsBinary(packet: ObsPacket): void {
  const ctx = Buffer.from(packet.info.context, 'utf8');
  const buf = Buffer.allocUnsafe(1 + OBS_FLOATS * 4 + MASK_BYTES + 8 + 1 + 4 + 2 + ctx.length);
  let o = 0;
  buf[o++] = 0x01;
  for (let i = 0; i < OBS_FLOATS; i++) { buf.writeFloatLE(packet.obs[i], o); o += 4; }
  for (let i = 0; i < MASK_BYTES; i++) { buf[o++] = packet.mask[i] ? 1 : 0; }
  buf.writeDoubleLE(packet.reward, o); o += 8;
  const w = packet.info.winner;
  buf[o++] = (packet.done ? 1 : 0)
    | (packet.info.truncated ? 2 : 0)
    | ((w === null ? 0 : w ? 2 : 1) << 2);
  buf.writeUInt32LE(packet.info.turns >>> 0, o); o += 4;
  buf.writeUInt16LE(ctx.length, o); o += 2;
  ctx.copy(buf, o);
  process.stdout.write(buf);
}

// ─── v3 binary output frames (candidate-centric, variable length) ──────────
// [0x01][ctx CTX_RAW x f32le][u32le nCards][cards nCards*CARD_RAW x f32le]
//        [u32le nCands][cands nCands*CAND_RAW x f32le][candIdx nCands x i32le]
//        [mask 128 x u8][f64le reward][u8 flags][u32le turns]
//        [u16le ctxLen][ctx utf8]

function sendObsBinaryV3(packet: ObsPacket): void {
  const v3 = packet.v3;
  if (!v3) throw new Error('sendObsBinaryV3: packet has no v3 fields');
  const ctx = Buffer.from(packet.info.context, 'utf8');
  const total = 1 + CTX_RAW * 4 + 4 + v3.cards.length * 4 + 4
    + v3.cands.length * 4 + v3.candIdx.length * 4
    + MASK_BYTES + 8 + 1 + 4 + 2 + ctx.length;
  const buf = Buffer.allocUnsafe(total);
  let o = 0;
  buf[o++] = 0x01;
  for (let i = 0; i < CTX_RAW; i++) { buf.writeFloatLE(v3.ctx[i], o); o += 4; }
  buf.writeUInt32LE(v3.nCards >>> 0, o); o += 4;
  for (let i = 0; i < v3.cards.length; i++) { buf.writeFloatLE(v3.cards[i], o); o += 4; }
  buf.writeUInt32LE(v3.nCands >>> 0, o); o += 4;
  for (let i = 0; i < v3.cands.length; i++) { buf.writeFloatLE(v3.cands[i], o); o += 4; }
  for (let i = 0; i < v3.candIdx.length; i++) { buf.writeInt32LE(v3.candIdx[i], o); o += 4; }
  for (let i = 0; i < MASK_BYTES; i++) { buf[o++] = packet.mask[i] ? 1 : 0; }
  buf.writeDoubleLE(packet.reward, o); o += 8;
  const w = packet.info.winner;
  buf[o++] = (packet.done ? 1 : 0)
    | (packet.info.truncated ? 2 : 0)
    | ((w === null ? 0 : w ? 2 : 1) << 2);
  buf.writeUInt32LE(packet.info.turns >>> 0, o); o += 4;
  buf.writeUInt16LE(ctx.length, o); o += 2;
  ctx.copy(buf, o);
  process.stdout.write(buf);
}

function sendErrorBinary(message: string): void {
  const msg = Buffer.from(message, 'utf8');
  const buf = Buffer.allocUnsafe(5 + msg.length);
  buf[0] = 0x02;
  buf.writeUInt32LE(msg.length, 1);
  msg.copy(buf, 5);
  process.stdout.write(buf);
}

// ─── v1 legacy JSON-lines output ────────────────────────────────────────────

function sendJSON(obj: unknown): void {
  process.stdout.write(JSON.stringify(obj) + '\n');
}

// ─── command handling ───────────────────────────────────────────────────────

type Mode = 'undecided' | 'json' | 'binary';
let mode: Mode = 'undecided';

function closeEpisode(): void {
  if (episode) {
    episode.close();
    episode = null;
  }
}

function sendError(message: string): void {
  if (mode === 'binary') sendErrorBinary(message);
  else sendJSON({ type: 'error', message });
}

function sendObs(packet: ObsPacket): void {
  if (mode === 'binary') {
    if (packet.v3) sendObsBinaryV3(packet);
    else sendObsBinary(packet);
  } else sendJSON({ type: 'obs', ...packet });
}

function handleReset(msg: ResetConfig & { seed?: number }): void {
  closeEpisode();
  episode = new Episode(msg);
  sendObs(episode.reset());
}

function handleStep(action: number): void {
  if (!episode) {
    sendError('no active episode — send reset first');
    return;
  }
  sendObs(episode.step(action));
}

function handleClose(): void {
  closeEpisode();
  // Flush any pending stdout writes before exiting.
  process.stdout.write('', () => process.exit(0));
}

function handleBinaryFrame(cmd: number, payload: Buffer): void {
  try {
    switch (cmd) {
      case 0x01: { // reset: [u32le jsonLen][json]
        const jsonLen = payload.readUInt32LE(0);
        const msg = JSON.parse(payload.subarray(4, 4 + jsonLen).toString('utf8')) as ResetConfig;
        handleReset(msg);
        break;
      }
      case 0x02: // step: [i32le action]
        handleStep(payload.readInt32LE(0));
        break;
      case 0x03: // close
        handleClose();
        break;
      default:
        sendError(`unknown cmd byte ${cmd}`);
    }
  } catch (err) {
    sendError(err instanceof Error ? err.message : String(err));
  }
}

function handleLine(line: string): void {
  const trimmed = line.trim();
  if (!trimmed) return;

  let msg: { cmd?: string; action?: number } & ResetConfig;
  try {
    msg = JSON.parse(trimmed);
  } catch {
    sendError('invalid JSON line');
    return;
  }

  try {
    switch (msg.cmd) {
      case 'reset': handleReset(msg); break;
      case 'step': handleStep(msg.action as number); break;
      case 'close': handleClose(); break;
      default: sendError(`unknown cmd '${String(msg.cmd)}'`);
    }
  } catch (err) {
    sendError(err instanceof Error ? err.message : String(err));
  }
}

// ─── input: mode sniffing + frame/line extraction ───────────────────────────

let inBuf = Buffer.alloc(0);

function onData(chunk: Buffer): void {
  inBuf = inBuf.length === 0 ? chunk : Buffer.concat([inBuf, chunk]);

  if (mode === 'undecided') {
    // Sniff the first non-whitespace byte: '{' => legacy JSON-lines.
    let first = -1;
    for (let i = 0; i < inBuf.length; i++) {
      const b = inBuf[i];
      if (b !== 0x20 && b !== 0x09 && b !== 0x0a && b !== 0x0d) { first = i; break; }
    }
    if (first < 0) return; // only whitespace so far — wait for more data
    mode = inBuf[first] === 0x7b ? 'json' : 'binary';
    if (first > 0) inBuf = inBuf.subarray(first);
  }

  if (mode === 'json') {
    let idx: number;
    while ((idx = inBuf.indexOf(0x0a)) >= 0) {
      const line = inBuf.subarray(0, idx).toString('utf8');
      inBuf = inBuf.subarray(idx + 1);
      handleLine(line);
    }
    return;
  }

  // binary mode: extract complete frames
  for (;;) {
    if (inBuf.length < 1) return;
    const cmd = inBuf[0];
    let need: number;
    if (cmd === 0x01) {
      if (inBuf.length < 5) return;
      need = 5 + inBuf.readUInt32LE(1);
    } else if (cmd === 0x02) {
      need = 5;
    } else if (cmd === 0x03) {
      need = 1;
    } else {
      sendError(`unknown cmd byte ${cmd}`);
      inBuf = inBuf.subarray(1);
      continue;
    }
    if (inBuf.length < need) return;
    const payload = inBuf.subarray(1, need);
    inBuf = inBuf.subarray(need);
    handleBinaryFrame(cmd, payload);
  }
}

process.stdin.on('data', onData);
process.stdin.on('end', () => {
  closeEpisode();
  process.exit(0);
});
