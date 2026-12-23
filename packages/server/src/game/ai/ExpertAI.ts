import { readFileSync, existsSync } from 'fs';
import { fileURLToPath } from 'url';
import { resolve, dirname } from 'path';
import type { GameState, AnyCard, PendingAction } from '@monopoly-deal/shared';
import type { AIStrategy, AIAction, AIResponse } from './types.js';
import { MediumAI } from './MediumAI.js';
import { DriverPolicyStrategy } from './DriverPolicyStrategy.js';
import { loadPolicyNet } from '../../../../ai/src/infer/loadPolicy.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
// v3 candidate-centric champion (docs/architecture-v3.md), measured on the
// seeded arena — see packages/ai/data/v3-dagger-stats.json. Committed like
// the legacy best-model.json so live games can load it at runtime.
const CHAMPION_PATH = resolve(__dirname, '../../../../ai/data/v3-champion.json');

function tryLoadChampion(): AIStrategy | null {
  try {
    if (!existsSync(CHAMPION_PATH)) return null;
    const doc = JSON.parse(readFileSync(CHAMPION_PATH, 'utf8'));
    const net = loadPolicyNet(doc);
    console.log(`[ExpertAI] Loaded policy champion v${net.version}: ${doc.checkpointId ?? '?'} (${doc.format ?? 'unknown format'})`);
    return new DriverPolicyStrategy(net);
  } catch (e) {
    console.warn(`[ExpertAI] champion load failed (${e instanceof Error ? e.message : String(e)}) — falling back to MediumAI`);
    return null;
  }
}

/**
 * The strongest AI: the trained policy champion (v3 candidate-centric PPO,
 * 37.4% pooled on the seeded arena — beats HeuristicAI in 2-player).
 * Falls back to MediumAI with a loud log line when the weights are missing.
 */
export class ExpertAI implements AIStrategy {
  private delegate: AIStrategy;

  constructor() {
    this.delegate = tryLoadChampion() ?? new MediumAI();
  }

  chooseAction(state: GameState, hand: AnyCard[], myId: string): AIAction | null {
    return this.delegate.chooseAction(state, hand, myId);
  }

  chooseResponse(state: GameState, hand: AnyCard[], myId: string, pending: PendingAction): AIResponse {
    return this.delegate.chooseResponse(state, hand, myId, pending);
  }

  chooseDiscard(hand: AnyCard[]): string[] {
    return this.delegate.chooseDiscard(hand);
  }
}
