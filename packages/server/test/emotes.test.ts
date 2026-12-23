import { createServer, type Server as HttpServer } from 'http';
import type { AddressInfo } from 'net';
import { Server } from 'socket.io';
import { io as connect, type Socket } from 'socket.io-client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { EMOTES, EMOTE_COOLDOWN_MS, type EmoteEvent } from '@monopoly-deal/shared';
import { registerHandlers } from '../src/socket/handlers.js';

const wait = (ms: number) => new Promise(r => setTimeout(r, ms));
const once = <T>(s: Socket, event: string) => new Promise<T>(r => s.once(event, r));

describe('emotes', () => {
  let http: HttpServer;
  let io: Server;
  let alice: Socket;
  let bob: Socket;
  let received: EmoteEvent[];

  beforeEach(async () => {
    http = createServer();
    io = new Server(http);
    io.on('connection', s => registerHandlers(io as never, s as never));
    await new Promise<void>(r => http.listen(0, r));
    const url = `http://localhost:${(http.address() as AddressInfo).port}`;
    [alice, bob] = [connect(url, { forceNew: true }), connect(url, { forceNew: true })];
    await Promise.all([once(alice, 'connect'), once(bob, 'connect')]);
    received = [];
    bob.on('chat:emote', (e: EmoteEvent) => received.push(e));
  });

  afterEach(async () => {
    alice.disconnect();
    bob.disconnect();
    await io.close();
  });

  async function shareRoom() {
    const created = once<{ id: string }>(alice, 'room:created');
    alice.emit('room:create', { playerName: 'Alice', roomName: 'test' });
    const joined = once(bob, 'room:joined');
    bob.emit('room:join', { playerName: 'Bob', roomId: (await created).id });
    await joined;
  }

  it('reaches the other players with the sender attached', async () => {
    await shareRoom();
    alice.emit('chat:emote', { emoteId: 'merci' });
    await wait(80);
    expect(received).toEqual([{ playerName: 'Alice', playerId: alice.id, emoteId: 'merci' }]);
  });

  it('ignores unknown emotes and players outside a room', async () => {
    alice.emit('chat:emote', { emoteId: 'merci' });
    await shareRoom();
    alice.emit('chat:emote', { emoteId: '<b>pwned</b>' });
    await wait(80);
    expect(received).toEqual([]);
  });

  it('rate-limits each player', async () => {
    await shareRoom();
    for (let i = 0; i < 5; i++) alice.emit('chat:emote', { emoteId: 'merci' });
    await wait(80);
    expect(received).toHaveLength(1);
    await wait(EMOTE_COOLDOWN_MS);
    alice.emit('chat:emote', { emoteId: 'voleur' });
    await wait(80);
    expect(received.map(e => e.emoteId)).toEqual(['merci', 'voleur']);
  });

  it('has unique ids', () => {
    expect(new Set(EMOTES.map(e => e.id)).size).toBe(EMOTES.length);
  });
});
