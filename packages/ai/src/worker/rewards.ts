/**
 * RewardTracker — reward shaping for the headless worker (spec section 5),
 * ported from the old `PPOTrainer.playOneGame` (packages/ai/src/rl/PPOTrainer.ts,
 * reference only — do not modify).
 *
 * Shaping (spec section 5 values):
 *   win +1 / lose -1 (terminal)
 *   complete set +0.15           (ONCE per engine set id — see syncSets)
 *   property played +0.02        (property/wildcard card moves hand -> table)
 *   rent collected +0.05         (rent card played; awarded at play time,
 *                                 same timing as playOneGame's rentReward)
 *   action played +0.03          (action card played, not banked, not JSN/DTR)
 *   unused action -0.01 each     (end-turn with actionsRemaining > 1)
 *   JSN block +0.10              (agent rejects a pending action targeting it)
 *   DTR combo +0.08              (rent played together with double_the_rent)
 *   terminal opponent-relative +0.1 * max(0, myFinalSets - bestOppFinalSets)
 *
 * Rewards accumulate between agent decisions; the episode runner calls
 * `consume()` when emitting each observation packet.
 *
 * REWARD-HACKING FIX (completeSet farm): the complete-set bonus is awarded
 * once per engine-assigned set id (`set-N` via GameEngine.setCounter), tracked
 * in `rewardedSetIds`. Count-delta tracking was farmable: rearrange is free
 * (no action cost, no card consumed), so moving a wildcard OUT of a complete
 * set (breaks it, negative delta never rewards but the count drops) and back
 * IN (re-completes, positive delta) re-paid +0.15 every ~4 decisions,
 * infinitely, on a fixed state. The engine preserves the set id across
 * break/re-complete (the set object survives unless emptied), so id tracking
 * pays exactly once per set.
 *
 * Known acceptable trade-off (bounded, not a farm vector): a set whose id was
 * already rewarded is never re-rewarded, even if it legitimately re-completes
 * later — e.g. receiving an already-rewarded complete set back via Deal
 * Breaker (2 DB cards in deck), or re-completing a set an opponent broke with
 * a Sly Deal. Each such event consumes deck-bounded cards.
 *
 * Audit of the other delta-based rewards (all card-consumption-bounded, none
 * repeatable on a fixed state):
 * - propertyPlayed: the card moves hand -> table; table cards never return
 *   to a hand (no engine mechanism), so each card pays at most once.
 * - rentCollected / actionPlayed / dtrCombo: the played card leaves hand for
 *   the discard pile; it can only return via a full draw-pile exhaustion +
 *   discard reshuffle + redraw, and each replay costs an action. Same
 *   boundedness as the old PPOTrainer shaping.
 * - jsnBlock: the engine requires a Just Say No card in hand to refuse
 *   (respond(false) errors without one), so every +0.10 consumes one of the
 *   3 JSN cards; a resolved chain marks the rejecter as responded, so the
 *   same pending action cannot be rejected twice without another JSN card.
 * - unusedAction: a penalty, bounded by turn count.
 * - terminal bonuses: once per episode.
 * - truncation (-1) and per-decision step cost (-0.001): anti stall-farm —
 *   see truncation() below. Without them an episode truncated at the
 *   iteration cap kept all shaping and dodged the -1 loss.
 *
 * Deviations from playOneGame (deliberate, spec section 5 wording):
 * - spec values are used (win +1 / lose -1 / set +0.15 / ...), not the old
 *   DEFAULT_PPO_CONFIG numbers (win 5.0 / lose -2.0 / set 0.3 / ...).
 * - the old per-action opponent-relative set-advantage drip (+0.05/-0.03) is
 *   replaced by the spec's terminal-only opponent-relative bonus.
 * - complete-set rewards are synced after every engine mutation and paid once
 *   per set id (see the REWARD-HACKING FIX note above); a set completed for
 *   the agent by an opponent (e.g. forced-deal swap) also counts the first
 *   time it is observed complete.
 * - the terminal opponent-relative bonus is applied whenever the episode ends
 *   with a winner (playOneGame applied it only on wins; on a loss
 *   myFinalSets < bestOppFinalSets in practice, so max(0, ...) == 0 anyway).
 */

import type { AnyCard, GameState } from '@monopoly-deal/shared';
import {
  IDX_END_TURN, IDX_RESPOND_REJECT,
  type DecisionPoint,
} from '../../../server/src/game/ai/decisions/types.js';

export const REWARD = {
  // Rebalanced so that WINNING dominates shaping. Evidence from v2-v5 runs:
  // eval rew≈1.2 at wr=0.50 meant accumulated shaping ≈ the win bonus, so the
  // policy optimized card-play farming instead of winning — fine vs weak bots,
  // actively harmful vs HeuristicAI (every burst from the champion regressed
  // the bar matchup). Win/lose ×3, shaping ÷3.
  win: 3,
  lose: -3,
  completeSet: 0.05,
  propertyPlayed: 0.005,
  rentCollected: 0.015,
  actionPlayed: 0.01,
  unusedAction: -0.01,
  jsnBlock: 0.03,
  dtrCombo: 0.025,
  terminalSetMargin: 0.03,
  truncated: -3,     // loss-equivalent (see truncation())
  step: -0.001,      // per agent decision — long episodes bleed reward
} as const;

/** Pre-choose snapshot of the agent seat (copies — getState/getHand return
 *  live references into the engine). */
export interface AgentSnapshot {
  handIds: string[];
  handCards: Map<string, AnyCard>;
  completeSets: number;
  actionsRemaining: number;
  /** True when a JSN chain is awaiting the agent's counter (respond context
   *  index 80 then means "decline the counter", not "block the action"). */
  jsnChainAwaitingMe: boolean;
}

function countCompleteSets(state: GameState, playerId: string): number {
  const p = state.players.find(pl => pl.id === playerId);
  if (!p) return 0;
  let n = 0;
  for (const s of p.propertySets) if (s.isComplete) n++;
  return n;
}

export class RewardTracker {
  private acc = 0;
  /** Ids of sets already paid the complete-set bonus. The engine assigns each
   *  PropertySet a stable id (`set-N` via setCounter) that survives
   *  break/re-complete, so a set is paid exactly once per episode. */
  private readonly rewardedSetIds = new Set<string>();

  constructor(private readonly agentId: string) {}

  reset(_state: GameState): void {
    this.acc = 0;
    this.rewardedSetIds.clear();
  }

  add(r: number): void {
    this.acc += r;
  }

  /** Returns the accumulated reward since the last consume and zeroes it. */
  consume(): number {
    const r = this.acc;
    this.acc = 0;
    return r;
  }

  get accumulated(): number {
    return this.acc;
  }

  snapshot(state: GameState, hand: AnyCard[]): AgentSnapshot {
    const pa = state.pendingAction;
    return {
      handIds: hand.map(c => c.id),
      handCards: new Map(hand.map(c => [c.id, c])),
      completeSets: countCompleteSets(state, this.agentId),
      actionsRemaining: state.actionsRemaining,
      jsnChainAwaitingMe: !!pa?.jsnChain && pa.jsnChain.awaitingCounterFrom === this.agentId,
    };
  }

  /**
   * Complete-set shaping after any engine mutation (agent- or opponent-caused).
   * Pays +0.15 the first time each set id is observed complete; a set that
   * breaks and re-completes keeps its id and is never paid again (closes the
   * free-rearrange in/out farm). Multi-set jumps pay per newly-completed set.
   */
  syncSets(state: GameState): void {
    const me = state.players.find(p => p.id === this.agentId);
    if (!me) return;
    for (const s of me.propertySets) {
      if (s.isComplete && !this.rewardedSetIds.has(s.id)) {
        this.rewardedSetIds.add(s.id);
        this.acc += REWARD.completeSet;
      }
    }
  }

  /**
   * Shaping for one agent `DecisionDriver.choose` call. Must be called after
   * the choose, with the pre-choose snapshot, the decision point the action
   * was applied at, and the post-choose state/hand/discard pile.
   */
  rewardAgentChoose(
    before: AgentSnapshot,
    dp: DecisionPoint,
    action: number,
    state: GameState,
    hand: AnyCard[],
    discardIds: Set<string>,
  ): void {
    // Card-movement rewards only apply to play contexts (turn-action / param).
    // Discard-context moves are discards, not plays; respond/payment/rearrange
    // contexts never move hand cards to the table or discard pile as plays.
    if (dp.kind === 'turn-action' || dp.kind === 'param') {
      const me = state.players.find(p => p.id === this.agentId);
      const afterHandIds = new Set(hand.map(c => c.id));
      const afterTableIds = new Set<string>();
      const afterBankIds = new Set<string>();
      if (me) {
        for (const s of me.propertySets) for (const c of s.cards) afterTableIds.add(c.id);
        for (const c of me.bank) afterBankIds.add(c.id);
      }

      for (const id of before.handIds) {
        if (afterHandIds.has(id)) continue;
        const card = before.handCards.get(id);
        if (!card) continue;
        if (afterBankIds.has(id)) continue;              // banked as money — not a play
        if (afterTableIds.has(id)) {                       // played to the table
          if (card.type === 'property' || card.type === 'property_wildcard') {
            this.acc += REWARD.propertyPlayed;
          }
          continue;
        }
        if (discardIds.has(id)) {                         // played from hand
          // NOTE : les loyers (rent) et les combos DTR ne sont PLUS récompensés
          // au play-time. Le bonus est payé à la COLLECTE réelle (voir
          // rentCollection ci-dessous, hooké dans episode.ts à la résolution du
          // pendingAction) — sinon la policy est payée pour jouer un loyer qui
          // n'encaisse rien (ex. loyer tour 1 contre des banques vides).
          if (card.type === 'action' && card.actionType !== 'just_say_no'
            && card.actionType !== 'double_the_rent') {
            this.acc += REWARD.actionPlayed;
          }
        }
      }
    }

    // JSN block: rejecting a pending action that targets the agent.
    // (Declining a JSN-chain counter — jsnChainAwaitingMe — is not a block.)
    if (dp.kind === 'respond' && action === IDX_RESPOND_REJECT && !before.jsnChainAwaitingMe) {
      this.acc += REWARD.jsnBlock;
    }

    // Unused actions: ending the turn early with actions to spare.
    if (dp.kind === 'turn-action' && action === IDX_END_TURN && before.actionsRemaining > 1) {
      this.acc += REWARD.unusedAction * (before.actionsRemaining - 1);
    }
  }

  /**
   * Terminal bonus at episode end: win +1 / lose -1, plus the opponent-relative
   * set margin +0.1 * max(0, myFinalSets - bestOppFinalSets) when there is a
   * winner. Returns the amount added.
   */
  terminal(state: GameState): number {
    const won = state.winnerId === this.agentId;
    let t = won ? REWARD.win : (state.winnerId ? REWARD.lose : 0);
    if (state.winnerId) {
      const mySets = countCompleteSets(state, this.agentId);
      let bestOpp = 0;
      for (const p of state.players) {
        if (p.id === this.agentId) continue;
        let n = 0;
        for (const s of p.propertySets) if (s.isComplete) n++;
        if (n > bestOpp) bestOpp = n;
      }
      t += REWARD.terminalSetMargin * Math.max(0, mySets - bestOpp);
    }
    this.acc += t;
    return t;
  }

  /**
   * Truncation penalty: the episode hit the iteration cap with no winner.
   * REWARD-HACKING FIX (stall farm): finish() used to call terminal() only
   * when a winner existed, so a truncated episode kept all accumulated
   * shaping and dodged the -1 loss — the PPO policy learned to stretch games
   * to the cap (observed: rew=+1.99 on a lost cap-length episode; eval
   * episodes pinned at ~3000 iterations with wr=0.00; the v2 "best" checkpoint
   * measured 4% vs HeuristicAI with 84% truncated games in eval-arena).
   * Charging the loss-equivalent -1, plus the per-decision step cost
   * (REWARD.step, applied by the episode runner), makes stalling strictly
   * worse than losing quickly.
   */
  truncation(): number {
    this.acc += REWARD.truncated;
    return REWARD.truncated;
  }

  /**
   * Rent collection reward — paid on ACTUAL collection, not at play time.
   * Hooké dans episode.ts à la résolution d'un pendingAction de paiement
   * sourcé par l'agent (rent / debt_collector / its_my_birthday).
   *
   * @param collected  valeur gagnée par la banque de l'agent à la résolution
   *                   (delta de bank total, toutes cibles confondues)
   * @param baseAmount montant de base du pending (SANS Double the Rent) ;
   *                   le ratio collected/baseAmount monte jusqu'à 2 quand un
   *                   DTR double le loyer et est entièrement encaissé
   *
   * Le ratio est plafonné à 2 : un overpayment (les cibles paient plus que
   * dû) n'est pas récompensé au-delà — c'est un cadeau, pas du skill.
   * Un loyer qui n'encaisse rien (cibles sans argent) paie 0.
   */
  rentCollection(collected: number, baseAmount: number): number {
    if (collected <= 0 || baseAmount <= 0) return 0;
    const ratio = Math.min(collected / baseAmount, 2);
    const r = REWARD.rentCollected * ratio;
    this.acc += r;
    return r;
  }
}
