/**
 * Live AI wiring tests (PR: PPO champion on 'expert', HeuristicAI on 'hard').
 *
 * The arena runner drives 'heuristic' seats through the plain AIStrategy
 * interface (chooseAction/chooseResponse/chooseDiscard on state snapshots) —
 * the exact path BotClient uses in live games — so these tests exercise the
 * real live-play wiring: ExpertAI → loadPolicyNet(v3-champion.json) →
 * DriverPolicyStrategy → DecisionDriver, and HardAI → HeuristicAI.
 */

import { describe, expect, it, vi } from 'vitest';
import { ExpertAI } from '../src/game/ai/ExpertAI.js';
import { HardAI } from '../src/game/ai/HardAI.js';
import { HeuristicAI } from '../src/game/ai/HeuristicAI.js';
import { playEpisode, type SeatSpec } from '../../ai/src/arena-runner.js';

describe('live AI wiring', () => {
  it('ExpertAI loads the v3 champion (no MediumAI fallback)', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    new ExpertAI();
    const warnings = warn.mock.calls.flat().join(' ');
    const logs = log.mock.calls.flat().join(' ');
    expect(warnings).not.toContain('falling back to MediumAI');
    expect(logs).toContain('[ExpertAI] Loaded policy champion v3');
    warn.mockRestore();
    log.mockRestore();
  });

  it('HardAI (hard slot) is the improved HeuristicAI', () => {
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    new HardAI();
    // HardAI must NOT load the policy champion — that is ExpertAI's job.
    expect(log.mock.calls.flat().join(' ')).not.toContain('Loaded policy champion');
    log.mockRestore();
    expect(new HardAI()).toBeDefined();
  });

  it('ExpertAI (PPO v3 champion) plays legal full games vs HardAI (HeuristicAI)', () => {
    const seats: SeatSpec[] = [
      { kind: 'heuristic', name: 'ExpertAI-PPOv3', make: () => new ExpertAI() },
      { kind: 'heuristic', name: 'Hard-HeuristicAI', make: () => new HardAI() },
    ];
    let errors = 0;
    let decided = 0;
    const GAMES = 3;
    for (let g = 0; g < GAMES; g++) {
      const r = playEpisode(seats, { seed: 200 + g, maxIterations: 3000 });
      errors += r.errors;
      if (r.winnerSeat !== null) decided++;
    }
    // No engine rejections / defensive fallbacks: every move the live wiring
    // produced was legal for the engine.
    expect(errors).toBe(0);
    // Games complete (a winner) rather than stalling out.
    expect(decided).toBeGreaterThanOrEqual(GAMES - 1);
  }, 180_000);

  it('expert difficulty is part of AIDifficulty and both AIs are constructible', () => {
    const difficulty: import('@monopoly-deal/shared').AIDifficulty = 'expert';
    expect(difficulty).toBe('expert');
    expect(new ExpertAI()).toBeDefined();
    expect(new HeuristicAI()).toBeDefined();
  });
});
