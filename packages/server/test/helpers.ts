/**
 * Test helpers for driving the real GameEngine deterministically.
 *
 * The engine keeps its draw pile / hands / banks / property sets in private
 * fields, but the public getters return live array references and TS `private`
 * is compile-time only, so tests rig state through a narrow `any` bridge.
 * All scenario cards use the `t<N>` id space (deck cards use `card_<N>`).
 */
import { GameEngine } from '../src/game/GameEngine.js';
import {
  SET_SIZE,
  type ActionType,
  type AnyCard,
  type GameState,
  type PropertyColor,
  type PropertySet,
} from '@monopoly-deal/shared';

let cid = 0;
const nextId = () => `t${++cid}`;

export function money(value: number): AnyCard {
  return { id: nextId(), type: 'money', name: `${value}M`, description: '', value };
}

export function prop(color: PropertyColor, value = 1): AnyCard {
  return { id: nextId(), type: 'property', name: `Prop ${color}`, description: '', color, value };
}

export function wild(colors: [PropertyColor, PropertyColor] | 'all', value = 0): AnyCard {
  return {
    id: nextId(), type: 'property_wildcard', name: 'Wildcard', description: '',
    colors, value,
    currentColor: colors === 'all' ? 'brown' : colors[0],
  };
}

export function act(actionType: ActionType, value = 1): AnyCard {
  return { id: nextId(), type: 'action', name: actionType, description: '', actionType, value };
}

export function rentCard(colors: [PropertyColor, PropertyColor] | 'all', value = 1): AnyCard {
  return { id: nextId(), type: 'rent', name: 'Rent', description: '', colors, value };
}

/** Dual-color rent card that is valid for `color`. */
export function rentFor(color: PropertyColor): AnyCard {
  const other: PropertyColor = color === 'utility' ? 'railroad' : 'utility';
  return rentCard([color, other]);
}

export function setOf(
  color: PropertyColor,
  cards: AnyCard[],
  extra: Partial<PropertySet> = {},
): PropertySet {
  const propCount = cards.filter(
    c => c.type === 'property' || c.type === 'property_wildcard',
  ).length;
  return {
    color,
    cards: [...cards],
    hasHouse: false,
    hasHotel: false,
    isComplete: propCount >= SET_SIZE[color],
    ...extra,
  };
}

export interface RiggedGame {
  engine: GameEngine;
  ids: string[];
  /** Replace a player's hand with exactly these cards. */
  setHand(playerId: string, cards: AnyCard[]): void;
  /** Replace a player's bank with exactly these cards. */
  setBank(playerId: string, cards: AnyCard[]): void;
  /** Replace a player's property sets with exactly these sets. */
  setProperties(playerId: string, sets: PropertySet[]): void;
  /** Replace a player's orphan pile (posed houses/hotels, rule 7.14/8.4). */
  setOrphans(playerId: string, cards: AnyCard[]): void;
  /** Replace the draw pile. The LAST element is drawn first (engine pop()s). */
  setDrawPile(cards: AnyCard[]): void;
  /** Replace the discard pile. */
  setDiscardPile(cards: AnyCard[]): void;
  state(): GameState;
  hand(playerId: string): AnyCard[];
  bank(playerId: string): AnyCard[];
  sets(playerId: string): PropertySet[];
  orphans(playerId: string): AnyCard[];
}

export function newGame(playerCount = 2): RiggedGame {
  const ids = Array.from({ length: playerCount }, (_, i) => `p${i + 1}`);
  const engine = new GameEngine(ids.map(id => ({ id, name: id })));
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const e = engine as any;

  return {
    engine,
    ids,
    setHand(playerId, cards) {
      const h = e.hands.get(playerId);
      h.length = 0;
      h.push(...cards);
    },
    setBank(playerId, cards) {
      const b = e.banks.get(playerId);
      b.length = 0;
      b.push(...cards);
    },
    setProperties(playerId, sets) {
      const p = e.properties.get(playerId);
      p.length = 0;
      p.push(...sets);
    },
    setOrphans(playerId, cards) {
      const o = e.orphans.get(playerId);
      o.length = 0;
      o.push(...cards);
    },
    setDrawPile(cards) {
      e.drawPile = [...cards];
    },
    setDiscardPile(cards) {
      e.discardPile = [...cards];
    },
    state() {
      return engine.getState();
    },
    hand(playerId) {
      return engine.getHand(playerId);
    },
    bank(playerId) {
      return e.banks.get(playerId) as AnyCard[];
    },
    sets(playerId) {
      return e.properties.get(playerId) as PropertySet[];
    },
    orphans(playerId) {
      return e.orphans.get(playerId) as AnyCard[];
    },
  };
}
