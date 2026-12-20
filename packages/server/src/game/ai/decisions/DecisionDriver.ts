import type {
  AnyCard, GameState, PendingAction, Player, PropertyColor, WildcardCard,
} from '@monopoly-deal/shared';
import { GameEngine } from '../../GameEngine.js';
import type { PlayCardOpts } from '../types.js';
import {
  chainCompletable, defaultChainFor, discardCandidates, paramCandidates,
  paramSlotCandidates, payablePool, paymentCandidates, rearrangeCandidates,
  rearrangeColorCandidates, respondCandidates, tableWildcards, turnActionCandidates,
  type TableWildcard,
} from './contexts.js';
import { sortHand } from './sortHand.js';
import {
  IDX_BANK_SLOT_BASE, IDX_DISCARD_SLOT_BASE, IDX_END_TURN, IDX_ENTER_REARRANGE,
  IDX_PARAM_CANCEL, IDX_PARAM_SLOT_BASE, IDX_PAY_FINISH, IDX_PAY_SLOT_BASE,
  IDX_PLAY_SLOT_BASE, IDX_REARRANGE_SKIP, IDX_REARRANGE_SLOT_BASE,
  IDX_RESPOND_ACCEPT, IDX_RESPOND_REJECT, MAX_ACTIONS,
  type DecisionCandidate, type DecisionPoint, type ParamKind,
} from './types.js';

// ─── DecisionDriver (spec section 2, keystone) ─────────────────────────────
// State machine over decision contexts for one player seat. Enumerates
// candidates (each with a global action index), exposes a valid-action mask,
// and applies the chosen candidate to the GameEngine. Does not modify
// GameEngine.
//
// Known limitations (documented in spec section 2.1):
// - hand slots / payment pool slots / param slots cap at 15; cards beyond
//   slot 15 are not selectable.

interface HistoryEntry {
  kind: ParamKind;
  optsBefore: PlayCardOpts;
  /** True if resolving this level advanced the chain (remaining.shift()).
   *  False for rent-dtr stack picks, which keep the level open — cancel
   *  must not re-unshift the kind in that case. */
  completed: boolean;
}

interface PendingPlay {
  cardId: string;
  handSlot: number;
  opts: PlayCardOpts;
  remaining: ParamKind[];   // remaining param kinds; [0] is the current context
  history: HistoryEntry[]; // resolved levels (for cancel/undo)
}

interface PaymentState {
  paRef: PendingAction;
  amountOwed: number;
  selectedIds: string[];
  paidSoFar: number;
}

const PAYMENT_TYPES = ['rent', 'debt_collector', 'its_my_birthday'];

function isPaymentType(pa: PendingAction): boolean {
  return PAYMENT_TYPES.includes(pa.type);
}

function cloneOpts(o: PlayCardOpts): PlayCardOpts {
  return {
    ...o,
    doubleTheRentCardIds: o.doubleTheRentCardIds ? [...o.doubleTheRentCardIds] : undefined,
  };
}

function buildMask(cands: DecisionCandidate[]): boolean[] {
  const mask = new Array<boolean>(MAX_ACTIONS).fill(false);
  for (const c of cands) mask[c.index] = true;
  return mask;
}

export class DecisionDriver {
  private pendingPlay: PendingPlay | null = null;
  private rearrangeMode = false;
  private rearrangePending: { cardId: string } | null = null;
  private payment: PaymentState | null = null;

  constructor(private engine: GameEngine, private playerId: string) {}

  /** Current decision point for this seat, or null if the seat has no decision now. */
  current(): DecisionPoint | null {
    const state = this.engine.getState();
    if (state.phase === 'finished') {
      this.clearTransient();
      return null;
    }
    const me = state.players.find(p => p.id === this.playerId);
    if (!me) return null;
    const hand = this.engine.getHand(this.playerId);
    const pa = state.pendingAction;
    const myTurn = state.players[state.currentPlayerIndex]?.id === this.playerId;

    // 1. JSN chain awaiting me -> respond
    if (pa?.jsnChain && pa.jsnChain.awaitingCounterFrom === this.playerId) {
      return this.buildRespondPoint(hand, pa, true);
    }
    // 2. pendingAction targeting me, unanswered -> respond
    //    (not while a JSN chain is in flight — the engine blocks responses —
    //    and not while this seat is mid-payment on the same pendingAction)
    if (pa && !pa.jsnChain
      && pa.targetPlayerIds.includes(this.playerId)
      && !pa.respondedPlayerIds.includes(this.playerId)
      && !(this.payment && this.payment.paRef === pa)) {
      return this.buildRespondPoint(hand, pa, false);
    }
    // 3. active param chain -> param
    if (this.pendingPlay) {
      if (!myTurn || state.turnPhase !== 'action' || pa) this.pendingPlay = null;
      else return this.buildParamPoint(state, hand);
    }
    if (this.rearrangePending) {
      if (!myTurn || state.turnPhase !== 'action' || pa || !this.rearrangeMode) this.rearrangePending = null;
      else return this.buildRearrangeColorPoint(me);
    }
    // 4. payment in progress -> payment
    if (this.payment) {
      const p = this.payment;
      const stillValid = pa === p.paRef && !pa.jsnChain
        && pa.targetPlayerIds.includes(this.playerId)
        && !pa.respondedPlayerIds.includes(this.playerId)
        && isPaymentType(pa);
      if (!stillValid) this.payment = null;
      else return this.buildPaymentPoint(me, p);
    }
    // 5. my turn, phase 'discard' -> discard
    if (myTurn && state.turnPhase === 'discard') {
      return this.buildDiscardPoint(hand);
    }
    // 6. rearrange mode active -> rearrange
    if (this.rearrangeMode) {
      if (!myTurn || state.turnPhase !== 'action' || pa) {
        this.rearrangeMode = false;
        this.rearrangePending = null;
      } else {
        return this.buildRearrangePoint(me);
      }
    }
    // 7. my turn, phase 'action', actionsRemaining > 0, no pendingAction -> turn-action
    if (myTurn && state.turnPhase === 'action' && state.actionsRemaining > 0 && !pa) {
      return this.buildTurnActionPoint(state, hand);
    }
    return null;
  }

  /** Apply the candidate with this global action index. */
  choose(index: number): { error?: string } {
    const dp = this.current();
    if (!dp) return { error: 'No decision point for this seat' };
    if (index < 0 || index >= MAX_ACTIONS || !dp.mask[index]) {
      return { error: `Invalid action index ${index} for ${dp.kind}${dp.paramKind ? `/${dp.paramKind}` : ''} context` };
    }
    const state = this.engine.getState();
    const hand = this.engine.getHand(this.playerId);
    const me = state.players.find(p => p.id === this.playerId)!;

    switch (dp.kind) {
      case 'turn-action': return this.chooseTurnAction(index, state, hand);
      case 'param': return this.chooseParam(index, state, hand, me, dp);
      case 'payment': return this.choosePayment(index, me);
      case 'discard': return this.chooseDiscard(index, hand);
      case 'respond': return this.chooseRespond(index, state);
      case 'rearrange': return this.chooseRearrange(index, me);
    }
  }

  // ─── Context builders ──────────────────────────────────────────────────

  private buildTurnActionPoint(state: GameState, hand: AnyCard[]): DecisionPoint {
    const candidates = turnActionCandidates(state, hand, this.playerId);
    return { kind: 'turn-action', candidates, mask: buildMask(candidates) };
  }

  private buildParamPoint(state: GameState, hand: AnyCard[]): DecisionPoint {
    const pp = this.pendingPlay!;
    const kind = pp.remaining[0];
    const card = hand.find(c => c.id === pp.cardId);
    let candidates: DecisionCandidate[] = [{ index: IDX_PARAM_CANCEL, label: 'cancel' }];
    if (card) {
      const pc = paramCandidates({
        kind, card, state, hand, myId: this.playerId,
        opts: pp.opts, selectedDtrIds: pp.opts.doubleTheRentCardIds ?? [],
      });
      candidates = [...paramSlotCandidates(pc), ...candidates];
    }
    return {
      kind: 'param',
      paramKind: kind,
      candidates,
      mask: buildMask(candidates),
      activeCardId: pp.cardId,
      paramChainDepth: pp.remaining.length,
    };
  }

  private buildRearrangeColorPoint(me: Player): DecisionPoint {
    const rp = this.rearrangePending!;
    const w = tableWildcards(me).find(x => x.card.id === rp.cardId);
    let candidates: DecisionCandidate[] = [{ index: IDX_PARAM_CANCEL, label: 'cancel' }];
    if (w) {
      const pc = rearrangeColorCandidates(w.card, w.setColor);
      candidates = [...paramSlotCandidates(pc), ...candidates];
    }
    return {
      kind: 'param',
      paramKind: 'rearrange-color',
      candidates,
      mask: buildMask(candidates),
      activeCardId: rp.cardId,
      paramChainDepth: 1,
    };
  }

  private buildPaymentPoint(me: Player, p: PaymentState): DecisionPoint {
    const pool = payablePool(me);
    const candidates = paymentCandidates(pool, new Set(p.selectedIds), p.paidSoFar, p.amountOwed);
    return {
      kind: 'payment',
      candidates,
      mask: buildMask(candidates),
      amountOwed: p.amountOwed,
      amountPaidSoFar: p.paidSoFar,
    };
  }

  private buildDiscardPoint(hand: AnyCard[]): DecisionPoint {
    const candidates = discardCandidates(hand);
    return { kind: 'discard', candidates, mask: buildMask(candidates) };
  }

  private buildRespondPoint(hand: AnyCard[], pa: PendingAction, isJsnCounter: boolean): DecisionPoint {
    const candidates = respondCandidates(hand, isJsnCounter);
    const point: DecisionPoint = { kind: 'respond', candidates, mask: buildMask(candidates) };
    if (!isJsnCounter && isPaymentType(pa)) point.amountOwed = pa.amount ?? 0;
    return point;
  }

  private buildRearrangePoint(me: Player): DecisionPoint {
    const { candidates } = rearrangeCandidates(me);
    return { kind: 'rearrange', candidates, mask: buildMask(candidates) };
  }

  // ─── choose() dispatch ─────────────────────────────────────────────────

  private chooseTurnAction(index: number, state: GameState, hand: AnyCard[]): { error?: string } {
    if (index === IDX_END_TURN) return this.engine.endTurn(this.playerId);

    if (index >= IDX_PLAY_SLOT_BASE && index < IDX_PLAY_SLOT_BASE + 15) {
      const i = index - IDX_PLAY_SLOT_BASE;
      const card = sortHand(hand)[i];
      if (!card) return { error: `No card in hand slot ${i}` };
      const chain = defaultChainFor(card);
      if (!chain) return { error: `${card.name} is not playable in default mode` };
      if (chain.length === 0) {
        // immediate play (money / property / pass_go / its_my_birthday)
        return this.engine.playCard(this.playerId, card.id, {});
      }
      if (!chainCompletable(card, chain, state, hand, this.playerId)) {
        return { error: `No completable param chain for ${card.name}` };
      }
      this.pendingPlay = {
        cardId: card.id, handSlot: i, opts: {},
        remaining: [...chain], history: [],
      };
      return {};
    }

    if (index >= IDX_BANK_SLOT_BASE && index < IDX_BANK_SLOT_BASE + 15) {
      const i = index - IDX_BANK_SLOT_BASE;
      const card = sortHand(hand)[i];
      if (!card) return { error: `No card in hand slot ${i}` };
      return this.engine.playCard(this.playerId, card.id, { asMoney: true });
    }

    if (index === IDX_ENTER_REARRANGE) {
      this.rearrangeMode = true;
      return {};
    }
    return { error: `Unhandled turn-action index ${index}` };
  }

  private chooseParam(index: number, state: GameState, hand: AnyCard[], me: Player, dp: DecisionPoint): { error?: string } {
    // cancel: pop one chain level (pre-commit only — nothing has been
    // applied to the engine yet)
    if (index === IDX_PARAM_CANCEL) {
      if (this.rearrangePending) {
        this.rearrangePending = null;
        return {};
      }
      const pp = this.pendingPlay;
      if (!pp) return { error: 'No param chain to cancel' };
      if (pp.history.length === 0) {
        // popping the last level abandons the play entirely
        this.pendingPlay = null;
        return {};
      }
      const e = pp.history.pop()!;
      pp.opts = e.optsBefore;
      if (e.completed) pp.remaining.unshift(e.kind);
      return {};
    }

    const k = index - IDX_PARAM_SLOT_BASE;

    // rearrange-color: commit straight to the engine, back to rearrange context
    if (dp.paramKind === 'rearrange-color') {
      const rp = this.rearrangePending;
      if (!rp) return { error: 'No rearrange pending' };
      const w = tableWildcards(me).find(x => x.card.id === rp.cardId);
      if (!w) return { error: 'Wildcard no longer on table' };
      const pc = rearrangeColorCandidates(w.card, w.setColor);
      const cand = pc[k];
      if (!cand || !cand.color) return { error: `Invalid rearrange-color candidate ${k}` };
      const result = this.engine.rearrange(this.playerId, rp.cardId, cand.color);
      if (!result.error) this.rearrangePending = null;
      return result;
    }

    const pp = this.pendingPlay;
    if (!pp) return { error: 'No param chain active' };
    const kind = pp.remaining[0];
    const card = hand.find(c => c.id === pp.cardId);
    if (!card) return { error: 'Card no longer in hand' };
    const pc = paramCandidates({
      kind, card, state, hand, myId: this.playerId,
      opts: pp.opts, selectedDtrIds: pp.opts.doubleTheRentCardIds ?? [],
    });
    const cand = pc[k];
    if (!cand) return { error: `Invalid ${kind} candidate ${k}` };

    pp.history.push({ kind, optsBefore: cloneOpts(pp.opts), completed: true });
    if (cand.color) pp.opts.color = cand.color;
    if (cand.targetPlayerId) pp.opts.targetPlayerId = cand.targetPlayerId;
    if (cand.targetCardId) pp.opts.targetCardId = cand.targetCardId;
    if (cand.offeredCardId) pp.opts.offeredCardId = cand.offeredCardId;
    if (cand.targetSetColor) pp.opts.targetSetColor = cand.targetSetColor;
    if (cand.dtrCardId) {
      // stacking a DTR keeps the rent-dtr level open for more stacks
      pp.opts.doubleTheRentCardIds = [...(pp.opts.doubleTheRentCardIds ?? []), cand.dtrCardId];
      pp.history[pp.history.length - 1].completed = false;
      return {};
    }

    pp.remaining.shift();
    if (pp.remaining.length === 0) {
      // chain complete — commit to the engine exactly once
      const result = this.engine.playCard(this.playerId, pp.cardId, pp.opts);
      this.pendingPlay = null;
      return result;
    }
    return {};
  }

  private choosePayment(index: number, me: Player): { error?: string } {
    const p = this.payment;
    if (!p) return { error: 'No payment in progress' };

    if (index >= IDX_PAY_SLOT_BASE && index < IDX_PAY_SLOT_BASE + 15) {
      const i = index - IDX_PAY_SLOT_BASE;
      const pool = payablePool(me);
      const card = pool[i];
      if (!card) return { error: `No payable card in pool slot ${i}` };
      if (p.selectedIds.includes(card.id)) return { error: 'Card already selected' };
      p.selectedIds.push(card.id);
      p.paidSoFar += card.value;
      return {};
    }

    if (index === IDX_PAY_FINISH) {
      let ids = [...p.selectedIds];
      let result = this.engine.respond(this.playerId, true, ids);
      if (result.error) {
        // Minimum-payment enforcement can reject a partial selection when
        // pool cards beyond the 15 selectable slots exist. Retry once with
        // every remaining payable card (overpayment is allowed).
        const all = payablePool(me).map(c => c.id);
        if (all.length > ids.length) {
          result = this.engine.respond(this.playerId, true, all);
          ids = all;
        }
      }
      if (!result.error) this.payment = null;
      return result;
    }
    return { error: `Unhandled payment index ${index}` };
  }

  private chooseDiscard(index: number, hand: AnyCard[]): { error?: string } {
    const i = index - IDX_DISCARD_SLOT_BASE;
    const card = sortHand(hand)[i];
    if (!card) return { error: `No card in hand slot ${i}` };
    return this.engine.discard(this.playerId, [card.id]);
  }

  private chooseRespond(index: number, state: GameState): { error?: string } {
    const pa = state.pendingAction;
    if (!pa) return { error: 'No pending action' };

    if (index === IDX_RESPOND_ACCEPT) {
      // JSN-chain counter: play a Just Say No
      if (pa.jsnChain && pa.jsnChain.awaitingCounterFrom === this.playerId) {
        return this.engine.respond(this.playerId, true);
      }
      // payment-type pendings transition to the payment context; the engine
      // is only called on finish
      if (isPaymentType(pa)) {
        this.payment = {
          paRef: pa,
          amountOwed: pa.amount ?? 0,
          selectedIds: [],
          paidSoFar: 0,
        };
        return {};
      }
      // steal-types resolve immediately
      return this.engine.respond(this.playerId, true);
    }

    if (index === IDX_RESPOND_REJECT) {
      return this.engine.respond(this.playerId, false);
    }
    return { error: `Unhandled respond index ${index}` };
  }

  private chooseRearrange(index: number, me: Player): { error?: string } {
    if (index === IDX_REARRANGE_SKIP) {
      this.rearrangeMode = false;
      this.rearrangePending = null;
      return {};
    }
    const i = index - IDX_REARRANGE_SLOT_BASE;
    const { wildcards } = rearrangeCandidates(me);
    const w: TableWildcard | undefined = wildcards[i];
    if (!w) return { error: `No wildcard in rearrange slot ${i}` };
    this.rearrangePending = { cardId: w.card.id };
    return {};
  }

  private clearTransient(): void {
    this.pendingPlay = null;
    this.rearrangeMode = false;
    this.rearrangePending = null;
    this.payment = null;
  }
}
