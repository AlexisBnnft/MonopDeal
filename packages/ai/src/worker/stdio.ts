/**
 * Headless stdio worker — JSON-lines protocol per docs/rl-architecture.md
 * section 5. One subprocess per env; Python (or the selftest) drives it:
 *
 *   in : {"cmd":"reset","seed":int,"playerCount":int,"opponents":[...]}
 *        {"cmd":"step","action":int}
 *        {"cmd":"close"}
 *   out: {"type":"obs","obs":[288 floats],"mask":[128 bools],"reward":float,
 *         "done":bool,"info":{"context":string,"winner":bool|null,
 *                             "turns":int,"truncated":bool}}
 *        {"type":"error","message":string}
 *
 * Bundled to packages/ai/dist/worker.mjs by scripts/build-worker.sh.
 */

import * as readline from 'node:readline';
import { Episode, type ResetConfig } from './episode.js';

let episode: Episode | null = null;

function send(obj: unknown): void {
  process.stdout.write(JSON.stringify(obj) + '\n');
}

function sendError(message: string): void {
  send({ type: 'error', message });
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
      case 'reset': {
        if (episode) {
          episode.close();
          episode = null;
        }
        episode = new Episode(msg);
        send({ type: 'obs', ...episode.reset() });
        break;
      }
      case 'step': {
        if (!episode) {
          sendError('no active episode — send reset first');
          return;
        }
        send({ type: 'obs', ...episode.step(msg.action as number) });
        break;
      }
      case 'close': {
        if (episode) {
          episode.close();
          episode = null;
        }
        // Flush any pending stdout writes before exiting.
        process.stdout.write('', () => process.exit(0));
        break;
      }
      default:
        sendError(`unknown cmd '${String(msg.cmd)}'`);
    }
  } catch (err) {
    sendError(err instanceof Error ? err.message : String(err));
  }
}

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', handleLine);
rl.on('close', () => {
  if (episode) {
    episode.close();
    episode = null;
  }
  process.exit(0);
});
