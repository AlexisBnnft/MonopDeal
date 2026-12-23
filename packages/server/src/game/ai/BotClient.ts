import { io, type Socket } from 'socket.io-client';
import type {
  GameState, AnyCard, PendingAction, WildcardCard,
  ClientEvents, ServerEvents,
} from '@monopoly-deal/shared';
import type { AIStrategy } from './types.js';

type BotSocket = Socket<ServerEvents, ClientEvents>;

const ACTION_DELAY_MIN = 600;
const ACTION_DELAY_MAX = 1500;

function sleep(ms: number) { return new Promise(r => setTimeout(r, ms)); }

export class BotClient {
  private socket: BotSocket;
  private hand: AnyCard[] = [];
  private gameState: GameState | null = null;
  private playing = false;
  private stateUpdatedWhilePlaying = false;
  /** Set when the server rejects an action while we were playing: the error
   *  arrives during postActionDelay, and no game:state follows, so finishPlaying
   *  must re-trigger the decision loop or the bot freezes forever. */
  private errorWhilePlaying = false;
  private connected = false;
  private fast: boolean;
  private consecutiveErrors = 0;
  private handRetries = 0;

  private randomDelay(): Promise<void> {
    if (this.fast) return Promise.resolve();
    return sleep(ACTION_DELAY_MIN + Math.random() * (ACTION_DELAY_MAX - ACTION_DELAY_MIN));
  }

  /** Socket id once connected — used by the server to send bots the full game state. */
  get socketId(): string | undefined {
    return this.socket.id;
  }

  private postActionDelay(): Promise<void> {
    return this.fast ? Promise.resolve() : sleep(800);
  }

  constructor(
    private name: string,
    serverUrl: string,
    private strategy: AIStrategy,
    fast = false,
  ) {
    this.fast = fast;
    this.socket = io(serverUrl, {
      transports: ['websocket', 'polling'],
      autoConnect: false,
    }) as unknown as BotSocket;

    this.socket.on('connect', () => { this.connected = true; });
    this.socket.on('disconnect', () => { this.connected = false; });
    this.socket.on('game:hand', (hand) => { this.hand = hand; this.handRetries = 0; });
    // Défausse complète (info publique) pour le card counting des stratégies qui le supportent.
    this.socket.on('game:discard-pile', (cards) => {
      const s = this.strategy as unknown as { setDiscardPile?: (cards: AnyCard[]) => void };
      if (typeof s.setDiscardPile === 'function') s.setDiscardPile(cards);
    });
    this.socket.on('game:state', (state) => {
      this.gameState = state;
      this.consecutiveErrors = 0;
      if (this.playing) {
        this.stateUpdatedWhilePlaying = true;
      } else {
        this.onStateUpdate();
      }
    });
    this.socket.on('game:notification', () => {});
    this.socket.on('error', (msg) => {
      this.consecutiveErrors++;
      if (this.consecutiveErrors <= 3) {
        console.log(`  [Bot ${this.name}] error: ${msg}`);
      }
      if (this.playing) {
        // L'erreur arrive pendant postActionDelay et aucun game:state ne suit :
        // on diffère la récupération à finishPlaying, sinon le bot resterait figé.
        this.errorWhilePlaying = true;
        return;
      }
      this.recoverFromError();
    });
  }

  async connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error('Bot connect timeout')), 5000);
      this.socket.once('connect', () => { clearTimeout(timeout); resolve(); });
      this.socket.connect();
    });
  }

  async joinRoom(roomId: string): Promise<void> {
    this.socket.emit('room:join', { playerName: this.name, roomId });
    await sleep(200);
  }

  disconnect(): void {
    this.socket.disconnect();
  }

  getSocketId(): string | undefined {
    return this.socket.id ?? undefined;
  }

  /**
   * Réaction à une action refusée par le serveur : on retente la décision tant
   * que les erreurs restent isolées ; après 3 erreurs consécutives sans état
   * nouveau, on termine le tour pour ne jamais bloquer la partie.
   */
  private recoverFromError(): void {
    if (this.consecutiveErrors < 3) {
      this.onStateUpdate();
    } else if (this.gameState && !this.gameState.pendingAction) {
      const cp = this.gameState.players[this.gameState.currentPlayerIndex];
      if (cp && cp.id === this.socket.id && this.gameState.turnPhase === 'action') {
        this.socket.emit('game:end-turn');
      }
    }
  }

  /**
   * Retente la décision après un court délai (main pas encore reçue/à jour).
   * Garde-fou anti-boucle : au-delà de 5 essais on abandonne, le timer de tour
   * du serveur reprendra la main.
   */
  private retrySoon(): void {
    if (this.handRetries++ >= 5) return;
    setTimeout(() => this.onStateUpdate(), 300);
  }

  private finishPlaying(): void {
    this.playing = false;
    if (this.stateUpdatedWhilePlaying) {
      this.stateUpdatedWhilePlaying = false;
      // Un état frais est arrivé : il prime sur l'erreur éventuelle (qui a
      // déjà réinitialisé le compteur d'erreurs à la réception de l'état).
      this.errorWhilePlaying = false;
      this.onStateUpdate();
    } else if (this.errorWhilePlaying) {
      this.errorWhilePlaying = false;
      this.recoverFromError();
    }
  }

  // Called whenever game state is updated
  private async onStateUpdate(): Promise<void> {
    if (this.playing || !this.gameState) return;
    // Lecture via une locale : tester this.gameState.phase directement narrowerait
    // son type pour tout le reste de la méthode, alors qu'il est remplacé par les
    // events socket entre les await (les checks « finished » plus bas sont vivants).
    const initialPhase = this.gameState.phase;
    if (initialPhase === 'finished') return;

    const myId = this.socket.id;
    if (!myId) return;

    // Handle pending action responses (for any bot that is a target)
    if (this.gameState.pendingAction) {
      const pa = this.gameState.pendingAction;

      // Handle JSN chain counter
      if (pa.jsnChain && pa.jsnChain.awaitingCounterFrom === myId) {
        this.playing = true;
        await this.randomDelay();
        this.socket.emit('game:respond', { accept: false });
        await this.postActionDelay();
        this.finishPlaying();
        return;
      }

      if (pa.targetPlayerIds.includes(myId) && !pa.respondedPlayerIds.includes(myId)) {
        this.playing = true;
        await this.randomDelay();
        const response = this.strategy.chooseResponse(this.gameState, this.hand, myId, pa);
        this.socket.emit('game:respond', {
          accept: response.accept,
          paymentCardIds: response.accept ? response.paymentCardIds : undefined,
        });
        await this.postActionDelay();
        this.finishPlaying();
        return;
      }
    }

    // Check if it's our turn
    const currentPlayer = this.gameState.players[this.gameState.currentPlayerIndex];
    if (!currentPlayer || currentPlayer.id !== myId) return;
    if (this.gameState.pendingAction) return;

    this.playing = true;

    try {
      const phase = this.gameState.turnPhase;

      if (phase === 'draw') {
        await this.randomDelay();
        this.socket.emit('game:draw');
        await this.postActionDelay();
        this.finishPlaying();
        return;
      }

      if (phase === 'discard') {
        await this.randomDelay();
        if (this.hand.length > 7) {
          const discardIds = this.strategy.chooseDiscard(this.hand);
          this.socket.emit('game:discard', { cardIds: discardIds });
        } else {
          // Le serveur attend une défausse mais la main n'est pas encore à jour :
          // sans relance, le bot resterait figé indéfiniment.
          this.finishPlaying();
          this.retrySoon();
          return;
        }
        this.finishPlaying();
        return;
      }

      if (phase === 'action') {
        if (this.gameState.actionsRemaining <= 0) {
          await this.randomDelay();
          this.socket.emit('game:end-turn');
          this.finishPlaying();
          return;
        }

        const me = this.gameState.players.find(p => p.id === myId);
        if (me && this.hand.length === 0 && me.handCount > 0) {
          // Hand not received yet; wait briefly then retry
          this.finishPlaying();
          this.retrySoon();
          return;
        }

        // Réarrangement gratuit des jokers (Fix 10) : les stratégies qui le
        // supportent (chooseRearrange) l'utilisent avant chaque action, comme
        // dans le simulateur (jusqu'à 5 moves, on s'arrête au premier refus).
        if (this.strategy.chooseRearrange) {
          for (let r = 0; r < 5; r++) {
            const st = this.gameState;
            if (!st || st.phase === 'finished' || st.pendingAction) break;
            if (st.players[st.currentPlayerIndex]?.id !== myId) break;
            const moves = this.strategy.chooseRearrange(st, this.hand, myId);
            if (!moves || moves.length === 0) break;
            this.socket.emit('game:rearrange', { cardId: moves[0].cardId, toColor: moves[0].toColor });
            await sleep(this.fast ? 40 : 250); // laisser arriver le nouvel état
          }
          const phaseAfterRearrange = this.gameState?.phase;
          if (phaseAfterRearrange === 'finished') {
            this.finishPlaying();
            return;
          }
        }

        const action = this.strategy.chooseAction(this.gameState, this.hand, myId);
        if (!action || action.type === 'end-turn') {
          await this.randomDelay();
          this.socket.emit('game:end-turn');
          this.finishPlaying();
          return;
        }

        await this.randomDelay();
        this.socket.emit('game:play-card', {
          cardId: action.cardId,
          ...action.opts,
        });
        await this.postActionDelay();
        this.finishPlaying();
        return;
      }
    } catch (err) {
      console.error(`  [Bot ${this.name}] error in play loop:`, err);
    }

    this.finishPlaying();
  }
}
