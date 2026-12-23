// ─── Property Colors ──────────────────────────────────────────────────────────

export type PropertyColor =
  | 'brown' | 'blue' | 'green' | 'light_blue'
  | 'orange' | 'pink' | 'railroad' | 'red'
  | 'yellow' | 'utility';

export const PROPERTY_COLORS: PropertyColor[] = [
  'brown', 'blue', 'green', 'light_blue',
  'orange', 'pink', 'railroad', 'red',
  'yellow', 'utility',
];

// How many properties needed to complete a set
export const SET_SIZE: Record<PropertyColor, number> = {
  brown: 2, blue: 2, green: 3, light_blue: 3,
  orange: 3, pink: 3, railroad: 4, red: 3,
  yellow: 3, utility: 2,
};

// Rent values indexed by number of properties in the set (1-indexed)
export const RENT_VALUES: Record<PropertyColor, number[]> = {
  brown:      [1, 2],
  blue:       [3, 8],
  green:      [2, 4, 7],
  light_blue: [1, 2, 3],
  orange:     [1, 3, 5],
  pink:       [1, 2, 4],
  railroad:   [1, 2, 3, 4],
  red:        [2, 3, 6],
  yellow:     [2, 4, 6],
  utility:    [1, 2],
};

// Display colors for UI
export const COLOR_HEX: Record<PropertyColor, string> = {
  brown:      '#8a4b2a',
  blue:       '#1f4fa3',
  green:      '#1e9b52',
  light_blue: '#a8daf4',
  orange:     '#f58a1f',
  pink:       '#d6398f',
  railroad:   '#222222',
  red:        '#e0242b',
  yellow:     '#fde23b',
  utility:    '#bfe3c0',
};

// French color names (for UI display)
export const COLOR_NAMES: Record<PropertyColor, string> = {
  brown:      'Marron',
  blue:       'Bleu fonce',
  green:      'Vert',
  light_blue: 'Bleu clair',
  orange:     'Orange',
  pink:       'Rose',
  railroad:   'Gare',
  red:        'Rouge',
  yellow:     'Jaune',
  utility:    'Service public',
};

// ─── Card Types ───────────────────────────────────────────────────────────────

export type CardType = 'money' | 'property' | 'action' | 'rent' | 'property_wildcard';

export type ActionType =
  | 'pass_go' | 'deal_breaker' | 'just_say_no'
  | 'sly_deal' | 'forced_deal' | 'debt_collector'
  | 'its_my_birthday' | 'house' | 'hotel'
  | 'double_the_rent';

// English canonical names (internal) -> French display names (UI)
export const DISPLAY_NAMES: Record<string, string> = {
  'Pass Go':           'Passez par la case Depart',
  'Deal Breaker':      'Rupture de transaction',
  'Just Say No':       'Non !',
  'Sly Deal':          'Vol de propriété',
  'Forced Deal':       'Marché forcé',
  'Debt Collector':    'Collecteur de dette',
  "It's My Birthday":  "C'est votre anniversaire !",
  'House':             'Maison',
  'Hotel':             'Hôtel',
  'Double the Rent':   'Loyer Double',
  'Wild Rent':         'Loyer Ciblé',
  'Property Wildcard': 'Joker Propriété',
};

export function displayName(card: AnyCard): string {
  if (card.type === 'money') return `${card.value}M`;
  return DISPLAY_NAMES[card.name] || card.name;
}

export interface CardBase {
  id: string;
  type: CardType;
  name: string;
  description: string;
  value: number; // bank value in M
}

export interface MoneyCard extends CardBase {
  type: 'money';
}

export interface PropertyCard extends CardBase {
  type: 'property';
  color: PropertyColor;
}

export interface WildcardCard extends CardBase {
  type: 'property_wildcard';
  colors: [PropertyColor, PropertyColor] | 'all';
  currentColor: PropertyColor;
}

export interface ActionCard extends CardBase {
  type: 'action';
  actionType: ActionType;
}

export interface RentCard extends CardBase {
  type: 'rent';
  colors: [PropertyColor, PropertyColor] | 'all';
}

export type AnyCard = MoneyCard | PropertyCard | WildcardCard | ActionCard | RentCard;

// ─── Player ───────────────────────────────────────────────────────────────────

export interface PropertySet {
  /** Identifiant stable du set pendant toute la partie (ordre d'affichage client, keys React). */
  id: string;
  color: PropertyColor;
  cards: AnyCard[]; // property + wildcards + orphaned house/hotel
  hasHouse: boolean;
  hasHotel: boolean;
  isComplete: boolean;
}

export interface Player {
  id: string;
  name: string;
  handCount: number;
  /** Contenu de la banque : plein pour le joueur concerné, vide pour les autres (confidentialité, règle 6.1). Utiliser bankTotal/bankCount pour l'affichage adverse. */
  bank: AnyCard[];
  bankTotal: number;
  bankCount: number;
  /** Maisons/Hôtels orphelins posés devant le joueur (règle 8.4). */
  orphans: AnyCard[];
  propertySets: PropertySet[];
  connected: boolean;
}

// ─── Game State ───────────────────────────────────────────────────────────────

export type GamePhase = 'waiting' | 'playing' | 'finished';
export type TurnPhase = 'draw' | 'action' | 'discard' | 'waiting';

export interface JsnChain {
  lastPlayedBy: string;
  awaitingCounterFrom: string;
  actionCancelled: boolean;
}

export interface PendingAction {
  type: 'rent' | 'debt_collector' | 'its_my_birthday' | 'deal_breaker' | 'sly_deal' | 'forced_deal';
  sourcePlayerId: string;
  targetPlayerIds: string[];
  amount?: number;
  baseAmount?: number;
  respondedPlayerIds: string[];
  targetSetColor?: PropertyColor;
  targetCardId?: string;
  offeredCardId?: string;
  requestedCardId?: string;
  jsnChain?: JsnChain;
}

export interface GameState {
  players: Player[];
  currentPlayerIndex: number;
  actionsRemaining: number;
  turnPhase: TurnPhase;
  drawPileCount: number;
  /** Nombre total de cartes dans la défausse (discardPile ne contient que les 3 dernières). */
  discardPileCount: number;
  discardPile: AnyCard[];
  phase: GamePhase;
  winnerId?: string;
  turnNumber: number;
  /** Epoch ms de la deadline du timer en cours (tour ou réponse à une action), null si pas de timer. */
  turnEndsAt: number | null;
  pendingAction: PendingAction | null;
  lastAction?: string;
}

// ─── AI ──────────────────────────────────────────────────────────────────────

export type AIDifficulty = 'easy' | 'medium' | 'hard' | 'expert';

export const BOT_NAMES = ['Alice', 'Bob', 'Charlie', 'Diana'] as const;

// ─── Room ─────────────────────────────────────────────────────────────────────

export interface RoomInfo {
  id: string;
  name: string;
  hostId: string;
  players: { id: string; name: string; connected: boolean; isBot?: boolean }[];
  maxPlayers: number;
  phase: GamePhase;
}

// ─── Socket Events ────────────────────────────────────────────────────────────

export interface ChatMessage {
  id: string;
  playerName: string;
  playerId: string;
  text: string;
  timestamp: number;
}

export interface Emote {
  id: string;
  emoji: string;
  /** Phrase affichée à côté de l'emoji (absente pour les emojis seuls). */
  text?: string;
}

export const EMOTES: Emote[] = [
  ...['😂', '💀', '🔥', '😤', '🤡', '👑', '💰', '😈', '🥲', '🫡', '💩', '🎉'].map((emoji) => ({ id: emoji, emoji })),
  { id: 'merci', emoji: '💸', text: 'Merci pour le loyer' },
  { id: 'voleur', emoji: '🚨', text: 'Au voleur\u00a0!' },
  { id: 'rancune', emoji: '👀', text: "Je m'en souviendrai" },
  { id: 'meme-pas-mal', emoji: '😎', text: 'Même pas mal' },
  { id: 'pitie', emoji: '🙏', text: 'Pitié, pas moi' },
  { id: 'plus-un-rond', emoji: '📉', text: "J'ai plus un rond" },
  { id: 'bien-joue', emoji: '👏', text: 'Bien joué' },
  { id: 'alors', emoji: '⏳', text: 'On joue ou on dort\u00a0?' },
];

/** Délai minimum entre deux emotes d'un même joueur. */
export const EMOTE_COOLDOWN_MS = 1000;

export interface EmoteEvent {
  playerName: string;
  playerId: string;
  emoteId: string;
}

export interface ClientEvents {
  'room:create': (data: { playerName: string; roomName: string }) => void;
  'room:join': (data: { playerName: string; roomId: string }) => void;
  'room:rejoin': (data: { playerName: string; roomId: string; playerToken?: string }) => void;
  'room:leave': () => void;
  'game:start': () => void;
  'game:draw': () => void;
  'game:play-card': (data: {
    cardId: string;
    asMoney?: boolean;
    color?: PropertyColor;
    targetPlayerId?: string;
    targetCardId?: string;
    offeredCardId?: string;
    targetSetColor?: PropertyColor;
    doubleTheRentCardIds?: string[];
  }) => void;
  'game:end-turn': () => void;
  'game:discard': (data: { cardIds: string[] }) => void;
  'game:respond': (data: { accept: boolean; paymentCardIds?: string[] }) => void;
  'game:rearrange': (data: { cardId: string; toColor: PropertyColor }) => void;
  'rooms:list': () => void;
  'chat:message': (data: { text: string }) => void;
  'chat:emote': (data: { emoteId: string }) => void;
  'room:create-ai': (data: {
    playerName: string;
    roomName: string;
    botCount: number;
    difficulty: AIDifficulty;
    fast?: boolean;
  }) => void;
}

export interface ServerEvents {
  'room:created': (room: RoomInfo) => void;
  'room:joined': (room: RoomInfo) => void;
  'room:rejoined': (room: RoomInfo) => void;
  'room:updated': (room: RoomInfo) => void;
  'room:left': () => void;
  /** Token secret de réjoin, envoyé uniquement au socket concerné. */
  'room:token': (data: { roomId: string; playerToken: string }) => void;
  'rooms:list': (rooms: RoomInfo[]) => void;
  'game:state': (state: GameState) => void;
  'game:hand': (hand: AnyCard[]) => void;
  /** Défausse complète (info publique, cartes face visible) — envoyée aux bots pour le card counting. */
  'game:discard-pile': (cards: AnyCard[]) => void;
  'game:notification': (msg: string) => void;
  'error': (message: string) => void;
  'chat:message': (msg: ChatMessage) => void;
  'chat:emote': (emote: EmoteEvent) => void;
}
