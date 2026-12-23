import type { GameState, AnyCard, PendingAction } from '@monopoly-deal/shared';
import type { AIStrategy, AIAction, AIResponse } from './types.js';
import { HeuristicAI } from './HeuristicAI.js';

/**
 * The 'hard' difficulty slot: the improved HeuristicAI — the campaign's
 * reference bot (card counting, threat-based JSN, harm-aware payments,
 * public-info mode). It remains the bar every trained policy is measured
 * against (see packages/ai/data/v3-dagger-stats.json).
 *
 * The trained PPO champion lives on the 'expert' slot (ExpertAI).
 */
export class HardAI implements AIStrategy {
  private delegate: AIStrategy;

  constructor() {
    this.delegate = new HeuristicAI();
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
