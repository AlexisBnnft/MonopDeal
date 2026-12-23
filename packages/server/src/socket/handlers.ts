import type { Server, Socket } from 'socket.io';
import { EMOTES, EMOTE_COOLDOWN_MS, type ClientEvents, type ServerEvents } from '@monopoly-deal/shared';
import { roomManager } from '../rooms/RoomManager.js';
import { botManager } from '../game/ai/BotManager.js';

type IO = Server<ClientEvents, ServerEvents>;
type TypedSocket = Socket<ClientEvents, ServerEvents>;

// Dernier `lastAction` émis par room, pour ne pas réémettre les notifications en double.
const lastNotifiedAction = new Map<string, string | undefined>();

export function registerHandlers(io: IO, socket: TypedSocket) {
  // ─── Room Events ────────────────────────────────────────────────────

  socket.on('rooms:list', () => {
    socket.emit('rooms:list', roomManager.listRooms());
  });

  socket.on('room:create', ({ playerName, roomName }) => {
    const { room, playerToken } = roomManager.createRoom(socket.id, playerName, roomName);
    socket.join(room.id);
    socket.emit('room:created', room);
    // Token secret envoyé uniquement au socket concerné
    socket.emit('room:token', { roomId: room.id, playerToken });
    broadcastRoomsList(io, socket.id);
  });

  socket.on('room:create-ai', async ({ playerName, roomName, botCount, difficulty, fast }) => {
    const { room, playerToken } = roomManager.createRoom(socket.id, playerName, roomName);
    socket.join(room.id);
    socket.emit('room:created', room);
    // Token secret envoyé uniquement au socket concerné
    socket.emit('room:token', { roomId: room.id, playerToken });

    const addr = (io as any).httpServer?.address?.();
    const port = typeof addr === 'object' && addr ? addr.port : 3003;
    const serverUrl = `http://localhost:${port}`;

    try {
      await botManager.spawnBots(room.id, botCount, difficulty, serverUrl, fast);
      // Wait for bots to fully join, then auto-start
      await new Promise(r => setTimeout(r, 500));

      const updatedRoom = roomManager.getRoomInfo(room.id);
      if (updatedRoom) {
        io.to(room.id).emit('room:updated', updatedRoom);
      }

      const game = roomManager.startGame(room.id);
      if (game) {
        broadcastState(io, room.id);
        const ri = roomManager.getRoomInfo(room.id);
        if (ri) io.to(room.id).emit('room:updated', ri);
      }
    } catch (err) {
      console.error('[room:create-ai] Failed to spawn bots:', err);
      socket.emit('error', 'Failed to create AI game');
    }
    broadcastRoomsList(io, socket.id);
  });

  socket.on('room:join', ({ playerName, roomId }) => {
    const result = roomManager.joinRoom(socket.id, playerName, roomId);
    if (!result) {
      socket.emit('error', 'Cannot join room');
      return;
    }
    const { room, playerToken } = result;
    socket.join(room.id);
    socket.emit('room:joined', room);
    // Token secret envoyé uniquement au socket concerné
    socket.emit('room:token', { roomId: room.id, playerToken });
    io.to(room.id).emit('room:updated', room);
    broadcastRoomsList(io, socket.id);
  });

  socket.on('room:rejoin', ({ playerName, roomId, playerToken }) => {
    const result = roomManager.rejoinRoom(socket.id, playerName, roomId, playerToken);
    if (!result.ok) {
      socket.emit('error', result.reason === 'invalid_token' ? 'Invalid rejoin token' : 'Cannot rejoin room');
      return;
    }
    const room = result.room;
    socket.join(room.id);
    socket.emit('room:rejoined', room);
    io.to(room.id).emit('room:updated', room);
    broadcastRoomsList(io, socket.id);

    // If game is in progress, send them the current state
    const game = roomManager.getGame(roomId);
    if (game) {
      broadcastState(io, roomId);
    }
  });

  socket.on('room:leave', () => handleLeave(io, socket, true));

  // ─── Game Events ────────────────────────────────────────────────────

  socket.on('game:start', () => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const roomData = roomManager.getRoom(roomId);
    if (!roomData || roomData.hostId !== socket.id) {
      socket.emit('error', 'Only the host can start the game');
      return;
    }

    const game = roomManager.startGame(roomId);
    if (!game) {
      socket.emit('error', 'Need at least 2 players to start');
      return;
    }

    broadcastState(io, roomId);
    io.to(roomId).emit('room:updated', roomManager.getRoomInfo(roomId)!);
    broadcastRoomsList(io, socket.id);
  });

  socket.on('game:draw', () => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const game = roomManager.getGame(roomId);
    if (!game) return;

    const result = game.draw(socket.id);
    if (result.error) {
      socket.emit('error', result.error);
      return;
    }
    broadcastState(io, roomId);
  });

  socket.on('game:play-card', (data) => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const game = roomManager.getGame(roomId);
    if (!game) return;

    const result = game.playCard(socket.id, data.cardId, {
      asMoney: data.asMoney,
      color: data.color,
      targetPlayerId: data.targetPlayerId,
      targetCardId: data.targetCardId,
      offeredCardId: data.offeredCardId,
      targetSetColor: data.targetSetColor,
      doubleTheRentCardIds: data.doubleTheRentCardIds,
    });
    if (result.error) {
      socket.emit('error', result.error);
      return;
    }
    broadcastState(io, roomId);
  });

  socket.on('game:rearrange', ({ cardId, toColor }) => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const game = roomManager.getGame(roomId);
    if (!game) return;

    const result = game.rearrange(socket.id, cardId, toColor);
    if (result.error) {
      socket.emit('error', result.error);
      return;
    }
    broadcastState(io, roomId);
  });

  socket.on('game:end-turn', () => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const game = roomManager.getGame(roomId);
    if (!game) return;

    const result = game.endTurn(socket.id);
    if (result.error) {
      socket.emit('error', result.error);
      return;
    }
    broadcastState(io, roomId);
  });

  socket.on('game:discard', ({ cardIds }) => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const game = roomManager.getGame(roomId);
    if (!game) return;

    const result = game.discard(socket.id, cardIds);
    if (result.error) {
      socket.emit('error', result.error);
      return;
    }
    broadcastState(io, roomId);
  });

  socket.on('game:respond', ({ accept, paymentCardIds }) => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const game = roomManager.getGame(roomId);
    if (!game) return;

    const result = game.respond(socket.id, accept, paymentCardIds);
    if (result.error) {
      socket.emit('error', result.error);
      return;
    }
    broadcastState(io, roomId);
  });

  // ─── Chat Events ───────────────────────────────────────────────────

  socket.on('chat:message', ({ text }) => {
    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const roomInfo = roomManager.getRoomInfo(roomId);
    if (!roomInfo) return;
    const player = roomInfo.players.find(p => p.id === socket.id);
    if (!player) return;

    const trimmed = text.trim().slice(0, 200);
    if (!trimmed) return;

    io.to(roomId).emit('chat:message', {
      id: `${Date.now()}-${socket.id}`,
      playerName: player.name,
      playerId: socket.id,
      text: trimmed,
      timestamp: Date.now(),
    });
  });

  let lastEmoteAt = 0;
  socket.on('chat:emote', ({ emoteId }) => {
    if (!EMOTES.some(e => e.id === emoteId)) return;
    const now = Date.now();
    if (now - lastEmoteAt < EMOTE_COOLDOWN_MS) return;

    const roomId = roomManager.getRoomIdForSocket(socket.id);
    if (!roomId) return;
    const player = roomManager.getRoomInfo(roomId)?.players.find(p => p.id === socket.id);
    if (!player) return;

    lastEmoteAt = now;
    io.to(roomId).emit('chat:emote', { playerName: player.name, playerId: socket.id, emoteId });
  });

  // ─── Disconnect ─────────────────────────────────────────────────────

  socket.on('disconnect', () => handleLeave(io, socket, false));
}

function handleLeave(io: IO, socket: TypedSocket, voluntary: boolean) {
  const result = roomManager.leaveRoom(socket.id, voluntary);
  if (!result) return;

  socket.leave(result.roomId);
  socket.emit('room:left');

  if (result.room) {
    io.to(result.roomId).emit('room:updated', result.room);
  } else {
    // Room supprimée : on nettoie le dédoublonnage de notifications et les bots
    lastNotifiedAction.delete(result.roomId);
    botManager.cleanupRoom(result.roomId);
  }

  // Câblage déconnexion : le moteur gère les conséquences (timeout, forfait…)
  const game = roomManager.getGame(result.roomId);
  if (game) {
    game.handlePlayerDisconnect(socket.id);
    // Broadcast systématique : propage le flag connected même sans résolution
    broadcastState(io, result.roomId);
  }

  broadcastRoomsList(io, socket.id);
}

/**
 * Émet 'rooms:list' uniquement aux sockets dans le lobby (aucune room)
 * et au socket demandeur, plus à tous les clients connectés.
 */
function broadcastRoomsList(io: IO, requesterId?: string) {
  const rooms = roomManager.listRooms();
  for (const [id, s] of io.sockets.sockets) {
    if (id === requesterId || !roomManager.getRoomIdForSocket(id)) {
      s.emit('rooms:list', rooms);
    }
  }
}

/**
 * Émet à CHAQUE socket de la room son état personnalisé (confidentialité
 * de la banque) ainsi que sa main, et déduplique les notifications.
 */
export function broadcastState(io: IO, roomId: string) {
  const game = roomManager.getGame(roomId);
  if (!game) return;

  const socketIds = io.sockets.adapter.rooms.get(roomId);
  if (socketIds) {
    // Send hands BEFORE state so that when game:state triggers client-side
    // logic (bot onStateUpdate, RL env decision check), the hand is current.
    for (const socketId of socketIds) {
      const playerSocket = io.sockets.sockets.get(socketId);
      if (!playerSocket) continue;
      playerSocket.emit('game:hand', game.getHand(socketId));
    }
    // Les bots sont des clients de confiance spawnés par le serveur : ils reçoivent
    // l'état complet, comme celui sur lequel les stratégies (dont le modèle PPO) ont été entraînées,
    // plus la défausse complète (info publique) pour leur card counting.
    const botSocketIds = new Set(botManager.getBotSocketIds(roomId));
    for (const socketId of socketIds) {
      const playerSocket = io.sockets.sockets.get(socketId);
      if (!playerSocket) continue;
      const isBot = botSocketIds.has(socketId);
      playerSocket.emit('game:state', isBot ? game.getState() : game.getState(socketId));
      if (isBot) playerSocket.emit('game:discard-pile', game.getFullDiscardPile());
    }
  }

  // Notification : uniquement si lastAction a changé depuis la dernière émission
  const room = roomManager.getRoom(roomId);
  const refViewerId = room?.hostId;
  if (refViewerId) {
    const lastAction = game.getState(refViewerId).lastAction;
    if (lastAction !== lastNotifiedAction.get(roomId)) {
      lastNotifiedAction.set(roomId, lastAction);
      if (lastAction) {
        io.to(roomId).emit('game:notification', lastAction);
      }
    }
  }
}
