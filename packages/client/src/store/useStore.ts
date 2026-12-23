import { create } from 'zustand';
import { PROPERTY_COLORS, type RoomInfo, type GameState, type AnyCard, type ChatMessage, type ReactionEvent } from '@monopoly-deal/shared';

export type HandSort = 'manual' | 'type' | 'color' | 'value';

interface FloatingReaction extends ReactionEvent {
  id: string;
  x: number; // random horizontal position (%)
}

interface Store {
  playerName: string;
  setPlayerName: (name: string) => void;
  connected: boolean;
  setConnected: (v: boolean) => void;

  rooms: RoomInfo[];
  setRooms: (rooms: RoomInfo[]) => void;
  currentRoom: RoomInfo | null;
  setCurrentRoom: (room: RoomInfo | null) => void;

  gameState: GameState | null;
  setGameState: (state: GameState | null) => void;
  hand: AnyCard[];
  /** Local display order of the hand (card ids). Server order is ignored. */
  handOrder: string[];
  /** Sort applied to the hand; kept when new cards arrive. 'manual' = player's own order. */
  handSort: HandSort;
  /** Ids of cards that just entered the hand. */
  freshIds: string[];
  clearFresh: () => void;
  setHand: (hand: AnyCard[]) => void;
  /** Move a card in the hand; switches the hand to manual order. */
  reorderHand: (fromIndex: number, toIndex: number) => void;
  setHandSort: (by: HandSort) => void;

  /** Display order of my property sets (set ids). Server order is ignored. */
  setsOrder: string[];
  /** Move a set in the display order (drag & drop on the board). */
  reorderSets: (fromIndex: number, toIndex: number) => void;

  notifications: { id: number; text: string }[];
  addNotification: (msg: string) => void;

  chatMessages: ChatMessage[];
  addChatMessage: (msg: ChatMessage) => void;
  floatingReactions: FloatingReaction[];
  addFloatingReaction: (reaction: ReactionEvent) => void;
  removeFloatingReaction: (id: string) => void;

  errorMsg: string | null;
  setError: (msg: string | null) => void;
}

const CARD_TYPE_ORDER: Record<string, number> = {
  property: 0, property_wildcard: 1, action: 2, rent: 3, money: 4,
};

function colorKey(c: AnyCard): number {
  if (c.type === 'property') return PROPERTY_COLORS.indexOf(c.color);
  if (c.type === 'property_wildcard') return c.colors === 'all' ? PROPERTY_COLORS.length : PROPERTY_COLORS.indexOf(c.colors[0]);
  return PROPERTY_COLORS.length + 1;
}

/** Stable sort of the hand for the given mode. */
export function sortCards(cards: AnyCard[], by: Exclude<HandSort, 'manual'>): AnyCard[] {
  const typeKey = (c: AnyCard) => CARD_TYPE_ORDER[c.type] ?? 9;
  return [...cards].sort((a, b) => {
    if (by === 'value') return b.value - a.value || typeKey(a) - typeKey(b);
    if (by === 'color') return colorKey(a) - colorKey(b) || typeKey(a) - typeKey(b) || b.value - a.value;
    return typeKey(a) - typeKey(b) || colorKey(a) - colorKey(b) || b.value - a.value;
  });
}

let notifCounter = 0;

export const useStore = create<Store>((set) => ({
  playerName: localStorage.getItem('monopoly-name') || '',
  setPlayerName: (name) => {
    localStorage.setItem('monopoly-name', name);
    set({ playerName: name });
  },
  connected: false,
  setConnected: (v) => set({ connected: v }),

  rooms: [],
  setRooms: (rooms) => set({ rooms }),
  currentRoom: null,
  setCurrentRoom: (room) => set((s) => {
    if (room) {
      localStorage.setItem('monopoly-room', room.id);
    } else {
      localStorage.removeItem('monopoly-room');
    }
    // L'ordre des sets est propre à une partie : on le réinitialise au changement de room.
    const roomChanged = (room?.id ?? null) !== (s.currentRoom?.id ?? null);
    return {
      currentRoom: room,
      chatMessages: [],
      ...(roomChanged ? { setsOrder: [] } : {}),
    };
  }),

  gameState: null,
  setGameState: (state) => set({ gameState: state }),
  hand: [],
  handOrder: [],
  handSort: (localStorage.getItem('monopoly-hand-sort') as HandSort | null) || 'manual',
  freshIds: [],
  clearFresh: () => set({ freshIds: [] }),
  setHand: (hand) => set((s) => {
    const ids = new Set(hand.map(c => c.id));
    const kept = s.handOrder.filter(id => ids.has(id));
    const keptSet = new Set(kept);
    const added = hand.filter(c => !keptSet.has(c.id)).map(c => c.id);
    const order = s.handSort === 'manual' ? [...kept, ...added] : sortCards(hand, s.handSort).map(c => c.id);
    return {
      hand,
      handOrder: order,
      freshIds: added.length > 0 ? added : s.freshIds.filter(id => ids.has(id)),
    };
  }),
  reorderHand: (fromIndex, toIndex) => set((s) => {
    const order = [...s.handOrder];
    const [id] = order.splice(fromIndex, 1);
    if (id === undefined) return {};
    order.splice(toIndex, 0, id);
    localStorage.setItem('monopoly-hand-sort', 'manual');
    return { handOrder: order, handSort: 'manual' };
  }),
  setHandSort: (by) => set((s) => {
    localStorage.setItem('monopoly-hand-sort', by);
    if (by === 'manual') return { handSort: by };
    return { handSort: by, handOrder: sortCards(s.hand, by).map(c => c.id) };
  }),

  setsOrder: [],
  reorderSets: (fromIndex, toIndex) => set((s) => {
    const order = [...s.setsOrder];
    const [id] = order.splice(fromIndex, 1);
    if (id === undefined) return {};
    order.splice(toIndex, 0, id);
    return { setsOrder: order };
  }),

  notifications: [],
  addNotification: (msg) => set((s) => {
    // Dedupe identical consecutive messages
    const last = s.notifications[s.notifications.length - 1];
    if (last && last.text === msg) return {};
    // Stable id per message: list keys must not depend on the array length,
    // otherwise every new notification remounts the whole log.
    return { notifications: [...s.notifications.slice(-29), { id: ++notifCounter, text: msg }] };
  }),

  chatMessages: [],
  addChatMessage: (msg) => set((s) => ({
    chatMessages: [...s.chatMessages.slice(-49), msg],
  })),
  floatingReactions: [],
  addFloatingReaction: (reaction) => set((s) => ({
    floatingReactions: [...s.floatingReactions.slice(-9), {
      ...reaction,
      id: `${Date.now()}-${Math.random()}`,
      x: 15 + Math.random() * 70,
    }],
  })),
  removeFloatingReaction: (id) => set((s) => ({
    floatingReactions: s.floatingReactions.filter(r => r.id !== id),
  })),

  errorMsg: null,
  setError: (msg) => {
    set({ errorMsg: msg });
    if (msg) setTimeout(() => set({ errorMsg: null }), 3000);
  },
}));
