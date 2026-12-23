import express from 'express';
import { createServer } from 'http';
import { Server } from 'socket.io';
import cors from 'cors';
import { registerHandlers, broadcastState } from './socket/handlers.js';
import { roomManager } from './rooms/RoomManager.js';
import type { ClientEvents, ServerEvents } from '@monopoly-deal/shared';

const PORT = process.env.PORT ? parseInt(process.env.PORT) : 3003;

const app = express();
app.use(cors());
app.use(express.json());

app.get('/health', (_req, res) => {
  res.json({ status: 'ok', timestamp: Date.now() });
});

const httpServer = createServer(app);

const CORS_ORIGINS = process.env.CORS_ORIGINS
  ? process.env.CORS_ORIGINS.split(',')
  : ['http://localhost:5173', 'http://localhost:3000'];

const io = new Server<ClientEvents, ServerEvents>(httpServer, {
  cors: {
    origin: CORS_ORIGINS,
    methods: ['GET', 'POST'],
  },
});

io.on('connection', (socket) => {
  console.log(`[Socket] Connected: ${socket.id}`);
  registerHandlers(io, socket);

  socket.on('disconnect', () => {
    console.log(`[Socket] Disconnected: ${socket.id}`);
  });
});

// ─── Boucle de timers ──────────────────────────────────────────────────
// Toutes les secondes, on fait avancer les timers de chaque jeu en cours
// et on re-broadcast l'état si le moteur signale un changement.
setInterval(() => {
  const now = Date.now();
  for (const roomId of roomManager.listGameRoomIds()) {
    const game = roomManager.getGame(roomId);
    if (game && game.tick(now)) {
      broadcastState(io, roomId);
    }
  }
}, 1000);

httpServer.listen(PORT, () => {
  console.log(`[Server] Monopoly Deal server running on port ${PORT}`);
});
