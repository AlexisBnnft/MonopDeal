import { SET_SIZE, type AnyCard, type PropertyColor, type ActionType, type WildcardCard } from '@monopoly-deal/shared';
import { GameEngine, type GameEngineOpts } from '../GameEngine.js';

let counter = 0;
function cid(prefix: string): string {
  return `test_${prefix}_${++counter}`;
}

export function money(value: number): AnyCard {
  return { id: cid('m'), type: 'money', name: `${value}M`, description: '', value };
}

export function prop(color: PropertyColor, value = 1): AnyCard {
  return { id: cid('p'), type: 'property', name: `Prop ${color}`, color, value, description: '' };
}

export function wildcard(colors: [PropertyColor, PropertyColor] | 'all', value = 0, currentColor?: PropertyColor): AnyCard {
  const card: WildcardCard = {
    id: cid('w'),
    type: 'property_wildcard',
    name: colors === 'all' ? 'Property Wildcard' : 'Wildcard 2 couleurs',
    description: '',
    colors,
    value,
    currentColor: currentColor ?? (colors === 'all' ? 'brown' : colors[0]),
  };
  return card;
}

export function action(actionType: ActionType, value = 1): AnyCard {
  return { id: cid('a'), type: 'action', name: actionType, actionType, value, description: '' };
}

export function rent(colors: [PropertyColor, PropertyColor] | 'all', value = 1): AnyCard {
  return { id: cid('r'), type: 'rent', name: 'Rent', colors, value, description: '' };
}

export interface TestEngine {
  engine: GameEngine;
  /** Accès aux champs privés pour monter des scénarios déterministes. */
  raw: any;
  ids: string[];
}

/**
 * Crée un moteur 3 joueurs (A, B, C) avec un état neutralisé :
 * mains/banques/sets/orphelins vides, piles vidées, tour de A en phase 'draw'.
 * Les deadlines de timers ne sont PAS neutralisées (tests de timers dédiés).
 */
export function makeEngine(opts?: GameEngineOpts): TestEngine {
  const ids = ['A', 'B', 'C'];
  const engine = new GameEngine(ids.map(id => ({ id, name: id })), opts);
  const raw = engine as any;
  for (const id of ids) {
    raw.hands.set(id, []);
    raw.banks.set(id, []);
    raw.properties.set(id, []);
    raw.orphans.set(id, []);
  }
  raw.drawPile = [];
  raw.discardPile = [];
  raw.currentPlayerIndex = 0;
  raw.turnPhase = 'draw';
  raw.actionsRemaining = 0;
  raw.pendingAction = null;
  raw.winnerId = undefined;
  raw.lastAction = undefined;
  return { engine, raw, ids };
}

/** La pioche se dépile par la fin : le dernier élément est tiré en premier. */
export function setDrawPile(raw: any, cards: AnyCard[]): void {
  raw.drawPile = [...cards];
}

export function giveHand(raw: any, playerId: string, cards: AnyCard[]): void {
  raw.hands.set(playerId, [...cards]);
}

export function giveBank(raw: any, playerId: string, cards: AnyCard[]): void {
  raw.banks.set(playerId, [...cards]);
}

export function giveOrphans(raw: any, playerId: string, cards: AnyCard[]): void {
  raw.orphans.set(playerId, [...cards]);
}

export function giveSet(
  raw: any,
  playerId: string,
  color: PropertyColor,
  cards: AnyCard[],
  opts?: { hasHouse?: boolean; hasHotel?: boolean },
): void {
  const propCount = cards.filter(c => c.type === 'property' || c.type === 'property_wildcard').length;
  raw.properties.get(playerId).push({
    id: `test-set-${playerId}-${raw.properties.get(playerId).length}`,
    color,
    cards: [...cards],
    hasHouse: opts?.hasHouse ?? false,
    hasHotel: opts?.hasHotel ?? false,
    isComplete: propCount >= SET_SIZE[color],
  });
}

/** Fait jouer à A : pioche (phase draw -> action, 3 actions). */
export function startTurnA(engine: GameEngine, raw: any): void {
  setDrawPile(raw, [money(1), money(1), money(1), money(1), money(1), money(1)]);
  const res = engine.draw('A');
  if (res.error) throw new Error(`draw failed: ${res.error}`);
}
