import { v4 as uuid } from 'uuid';
import { randomUUID } from 'node:crypto';
import type { RoomInfo, GameState, AnyCard, PropertyColor } from '@monopoly-deal/shared';
import { GameEngine } from '../game/GameEngine.js';

interface RoomPlayer {
  socketId: string;
  name: string;
  connected: boolean;
  /** Token secret de réjoin, associé au joueur (survit au changement de socketId). */
  playerToken: string;
  /** true pour les joueurs bot (IA) — détecté à la jointure via le suffixe « (IA) ». */
  isBot: boolean;
}

interface Room {
  id: string;
  name: string;
  hostId: string;
  players: Map<string, RoomPlayer>;
  maxPlayers: number;
  game: GameEngine | null;
}

export type RejoinResult =
  | { ok: true; room: RoomInfo }
  | { ok: false; reason: 'room_not_found' | 'player_not_found' | 'invalid_token' };

class RoomManager {
  private rooms = new Map<string, Room>();
  private socketToRoom = new Map<string, string>();

  createRoom(socketId: string, playerName: string, roomName: string): { room: RoomInfo; playerToken: string } {
    const roomId = uuid().slice(0, 6).toUpperCase();
    const playerToken = randomUUID();

    const room: Room = {
      id: roomId,
      name: roomName,
      hostId: socketId,
      players: new Map([[socketId, { socketId, name: playerName, connected: true, playerToken, isBot: false }]]),
      maxPlayers: 5,
      game: null,
    };

    this.rooms.set(roomId, room);
    this.socketToRoom.set(socketId, roomId);
    return { room: this.getRoomInfo(roomId)!, playerToken };
  }

  joinRoom(socketId: string, playerName: string, roomId: string): { room: RoomInfo; playerToken: string } | null {
    const room = this.rooms.get(roomId);
    if (!room) return null;
    if (room.players.size >= room.maxPlayers) return null;
    if (room.game) return null; // Can't join mid-game

    const playerToken = randomUUID();
    const isBot = playerName.endsWith('(IA)');
    room.players.set(socketId, { socketId, name: playerName, connected: true, playerToken, isBot });
    this.socketToRoom.set(socketId, roomId);
    return { room: this.getRoomInfo(roomId)!, playerToken };
  }

  rejoinRoom(socketId: string, playerName: string, roomId: string, playerToken?: string): RejoinResult {
    const room = this.rooms.get(roomId);
    if (!room) return { ok: false, reason: 'room_not_found' };

    // Find a disconnected player with the same name AND a matching token
    let oldSocketId: string | null = null;
    let nameMatch = false;
    for (const [id, p] of room.players.entries()) {
      if (p.name === playerName && !p.connected) {
        nameMatch = true;
        if (playerToken && p.playerToken === playerToken) {
          oldSocketId = id;
          break;
        }
      }
    }
    if (!oldSocketId) {
      return { ok: false, reason: nameMatch ? 'invalid_token' : 'player_not_found' };
    }

    // Swap the old socket ID for the new one (the token stays bound to the player)
    const playerData = room.players.get(oldSocketId)!;
    room.players.delete(oldSocketId);
    playerData.socketId = socketId;
    playerData.connected = true;
    room.players.set(socketId, playerData);

    // Update socketToRoom mapping
    this.socketToRoom.delete(oldSocketId);
    this.socketToRoom.set(socketId, roomId);

    // Update host if needed
    if (room.hostId === oldSocketId) {
      room.hostId = socketId;
    }

    // Update the game engine's player ID mapping
    if (room.game) {
      room.game.replacePlayerId(oldSocketId, socketId);
    }

    return { ok: true, room: this.getRoomInfo(roomId)! };
  }

  leaveRoom(socketId: string, voluntary = false): { roomId: string; room: RoomInfo | null } | null {
    const roomId = this.socketToRoom.get(socketId);
    if (!roomId) return null;

    const room = this.rooms.get(roomId);
    if (!room) return null;

    this.socketToRoom.delete(socketId);

    if (room.game) {
      const player = room.players.get(socketId);
      if (player) {
        player.connected = false;
        room.game.setDisconnected(socketId);
      }
    } else {
      room.players.delete(socketId);
    }

    if (room.players.size === 0 || [...room.players.values()].every(p => !p.connected)) {
      this.rooms.delete(roomId);
      return { roomId, room: null };
    }

    // Partie contre l'IA : sur un départ VOLONTAIRE, si plus aucun humain ne
    // reste connecté on supprime la room pour que le serveur nettoie les bots
    // (sinon ils joueraient entre eux indéfiniment). Sur une simple déconnexion
    // on conserve la room pour permettre le rejoin par token (reload page).
    if (voluntary) {
      const players = [...room.players.values()];
      if (players.some(p => p.isBot) && !players.some(p => p.connected && !p.isBot)) {
        this.rooms.delete(roomId);
        return { roomId, room: null };
      }
    }

    if (room.hostId === socketId) {
      const nextHost = [...room.players.entries()].find(([, p]) => p.connected);
      if (nextHost) room.hostId = nextHost[0];
    }

    return { roomId, room: this.getRoomInfo(roomId) };
  }

  getRoomIdForSocket(socketId: string): string | undefined {
    return this.socketToRoom.get(socketId);
  }

  getRoom(roomId: string): Room | undefined {
    return this.rooms.get(roomId);
  }

  getRoomInfo(roomId: string): RoomInfo | null {
    const room = this.rooms.get(roomId);
    if (!room) return null;

    return {
      id: room.id,
      name: room.name,
      hostId: room.hostId,
      players: [...room.players.entries()].map(([id, p]) => ({
        id,
        name: p.name,
        connected: p.connected,
        isBot: p.isBot,
      })),
      maxPlayers: room.maxPlayers,
      phase: room.game
        ? (room.game.getState(room.hostId).phase)
        : 'waiting',
    };
  }

  listRooms(): RoomInfo[] {
    return [...this.rooms.values()].map(r => this.getRoomInfo(r.id)!);
  }

  /** IDs des rooms ayant un jeu en cours (pour la boucle de timers). */
  listGameRoomIds(): string[] {
    return [...this.rooms.values()].filter(r => r.game !== null).map(r => r.id);
  }

  // ─── Game ───────────────────────────────────────────────────────────

  startGame(roomId: string): GameEngine | null {
    const room = this.rooms.get(roomId);
    if (!room || room.players.size < 2) return null;

    const players = [...room.players.entries()].map(([id, p]) => ({ id, name: p.name }));
    // Contre l'IA, le premier joueur est tiré au sort (sinon l'hôte, qui crée
    // la room, commencerait toujours).
    const hasBots = [...room.players.values()].some(p => p.isBot);
    room.game = new GameEngine(players, { randomStart: hasBots });
    return room.game;
  }

  getGame(roomId: string): GameEngine | null {
    return this.rooms.get(roomId)?.game ?? null;
  }
}

export const roomManager = new RoomManager();
