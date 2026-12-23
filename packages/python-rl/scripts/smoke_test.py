#!/usr/bin/env python3
"""Acceptance smoke test for the wave-2 Python training stack (spec sections 5-6).

Run from packages/python-rl:

    .venv/bin/python scripts/smoke_test.py              # auto-detect worker
    .venv/bin/python scripts/smoke_test.py --worker scripts/mock_worker.mjs

Worker selection: --worker PATH wins; otherwise packages/ai/dist/worker.mjs if
it exists (REAL worker); otherwise scripts/mock_worker.mjs (same JSON-lines
protocol, random obs/masks/rewards) with a clear notice that the real-worker
test is PENDING.

Checks:
  1. WorkerEnv mechanics: reset + 20 masked-random steps, obs/mask shapes,
     gym API, persistent subprocess across episode boundaries.
  2. PPO: a 200-timestep learn() burst; all per-update losses finite, value
     loss decrease-or-stable across epochs within each update (fixed batch),
     and per-update total loss within a no-divergence band.
  3. Checkpoint save/load roundtrip (state dicts + step count + forward pass)
     and v2 JSON export->load weights roundtrip (transpose-back check).

Exit code 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PYTHON_RL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PYTHON_RL_DIR))

from monopdeal_rl import (  # noqa: E402
    PPO,
    PPOConfig,
    TorchPolicy,
    WorkerEnv,
    export_weights,
    load_v2_weights,
)

REAL_WORKER = REPO_ROOT / "packages" / "ai" / "dist" / "worker.mjs"
MOCK_WORKER = Path(__file__).resolve().parent / "mock_worker.mjs"

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    status = "ok  " if condition else "FAIL"
    print(f"  [{status}] {label}")
    if not condition:
        FAILURES.append(label)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=str, default=None, help="worker script path (default: auto-detect)")
    args = parser.parse_args()

    if args.worker:
        worker_path, mode = Path(args.worker), "override"
    elif REAL_WORKER.is_file():
        worker_path, mode = REAL_WORKER, "real"
    else:
        worker_path, mode = MOCK_WORKER, "mock"
        print("NOTE: packages/ai/dist/worker.mjs NOT found.")
        print("      Using the MOCK worker (scripts/mock_worker.mjs) to validate")
        print("      worker_env.py + ppo.py mechanics. The REAL-worker test is")
        print("      PENDING until the worker agent lands the esbuild bundle.\n")
    print(f"worker: {worker_path}  (mode={mode})\n")

    reset_opts = {"opponents": [{"kind": "random"}], "playerCount": 2}

    # ─── 1. WorkerEnv mechanics ────────────────────────────────────────────
    print("[1] WorkerEnv: reset + 20 masked-random steps")
    env = WorkerEnv(worker_path=worker_path, player_count=2, opponents=[{"kind": "random"}])
    try:
        obs, info = env.reset(seed=0, options=reset_opts)
        check(isinstance(obs, np.ndarray) and obs.shape == (288,), f"reset obs shape {obs.shape}")
        check(np.isfinite(obs).all(), "reset obs finite")
        mask = env.action_masks()
        check(mask.shape == (128,) and mask.dtype == bool, f"mask shape/dtype {mask.shape}/{mask.dtype}")
        check(bool(mask.any()), "mask has at least one valid action")
        check(
            env.observation_space.shape == (288,) and env.action_space.n == 128,
            "gym spaces Box(288)/Discrete(128)",
        )

        rng = np.random.default_rng(0)
        steps = 0
        episode_ends = 0
        total_reward = 0.0
        while steps < 20:
            valid = np.flatnonzero(env.action_masks())
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (288,) and np.isfinite(obs).all(), "step obs invalid"
            assert math.isfinite(reward), "step reward not finite"
            steps += 1
            total_reward += reward
            if terminated or truncated:
                episode_ends += 1
                # persistent subprocess across episodes: reset and keep going
                obs, info = env.reset(seed=1000 + steps, options=reset_opts)
                assert obs.shape == (288,)
        check(
            True,
            f"20 steps completed ({episode_ends} episode endings, total reward {total_reward:.3f})",
        )
        if episode_ends == 0:
            print("  [info] no episode boundary crossed in 20 steps (PPO burst below crosses some)")
    finally:
        env.close()

    # ─── 2. PPO 200-timestep burst ──────────────────────────────────────────
    print("\n[2] PPO: 200-timestep learn() burst")
    env2 = WorkerEnv(worker_path=worker_path, player_count=2, opponents=[{"kind": "random"}])
    try:
        # Seed the env's RNG once so all auto-generated reset seeds (and thus
        # the whole run) are deterministic.
        env2.reset(seed=123, options=reset_opts)

        config = PPOConfig(rollout_steps_per_env=50, minibatch_size=64, epochs=4, seed=0)
        ppo = PPO([env2], TorchPolicy(), config)

        def reset_fn(_env_idx: int) -> dict:
            return reset_opts

        history = ppo.learn(200, reset_options_fn=reset_fn)
        check(len(history) >= 2, f"{len(history)} rollout+update cycles ran")
        check(ppo.num_steps >= 200, f"num_steps={ppo.num_steps} >= 200")

        print("  per-update stats:")
        print("   update  steps  loss     pi_loss  v_loss  entropy  ep_rew  win_rate  ep_len")
        for i, h in enumerate(history):
            print(
                f"   {i + 1:6d}  {h['num_steps']:5d}  {h['loss']:8.4f}  {h['policy_loss']:7.4f}  "
                f"{h['value_loss']:6.4f}  {h['entropy']:7.4f}  {h['mean_reward']:6.3f}  "
                f"{h['win_rate']:8.2f}  {h['mean_length']:6.1f}"
            )

        for key in ("loss", "policy_loss", "value_loss", "entropy"):
            vals = [h[key] for h in history]
            check(all(math.isfinite(v) for v in vals), f"all per-update {key} values finite")

        # Decrease-or-stable, part 1: within one update() the batch is fixed,
        # so 4 epochs of Adam must reduce (or hold) the value loss on it.
        # This proves the autograd/optimizer wiring actually descends the
        # objective, independent of batch-composition noise across updates.
        for i, h in enumerate(history):
            tol = max(0.01, 0.05 * abs(h["value_loss_first_epoch"]))
            check(
                h["value_loss_last_epoch"] <= h["value_loss_first_epoch"] + tol,
                f"update {i + 1}: value loss decreases across epochs on fixed batch "
                f"({h['value_loss_first_epoch']:.4f} -> {h['value_loss_last_epoch']:.4f}, tol +{tol:.4f})",
            )

        # Decrease-or-stable, part 2: per-update total loss must not diverge.
        # (200 steps of real game data is too few updates for a strict trend:
        # a single terminal +/-1 entering a batch legitimately moves the loss,
        # so we assert a no-explosion band around the first-half mean.)
        losses = [h["loss"] for h in history]
        half = max(1, len(losses) // 2)
        first_half = float(np.mean(losses[:half]))
        second_half = float(np.mean(losses[half:]))
        band = max(0.25, 0.5 * abs(first_half))
        check(
            second_half <= first_half + band,
            f"per-update loss stable (no divergence): first-half {first_half:.4f} -> "
            f"second-half {second_half:.4f} (band +{band:.4f})",
        )
        entropies = [h["entropy"] for h in history]
        check(all(e > 0 for e in entropies), "entropy positive (masked categorical still explores)")

        # ─── 3. checkpoint roundtrip ────────────────────────────────────────
        print("\n[3] checkpoint save/load roundtrip")
        with tempfile.TemporaryDirectory(prefix="monopdeal-smoke-") as tmp:
            ckpt_path = Path(tmp) / "ckpt.pt"
            ppo.save(ckpt_path)
            ppo2 = PPO(
                [env2],
                TorchPolicy(),
                PPOConfig(rollout_steps_per_env=50, minibatch_size=64, epochs=4, seed=0),
            )
            ppo2.load(ckpt_path)
            check(ppo2.num_steps == ppo.num_steps, f"num_steps roundtrip ({ppo2.num_steps})")
            check(
                abs(ppo2.config.lr - ppo.config.lr) < 1e-12,
                f"config roundtrip (lr={ppo2.config.lr})",
            )
            obs_t = torch.zeros(1, 288)
            mask_t = torch.ones(1, 128, dtype=torch.bool)
            with torch.no_grad():
                lp1, v1 = ppo.policy(obs_t, mask_t)
                lp2, v2 = ppo2.policy(obs_t, mask_t)
            check(
                torch.allclose(lp1, lp2) and torch.allclose(v1, v2),
                "forward pass identical after reload",
            )

            # v2 JSON weights roundtrip: export -> load into a fresh policy
            # must reproduce the same forward pass (validates the [in,out]
            # <-> [out,in] transpose in load_v2_weights).
            json_path = Path(tmp) / "weights.json"
            export_weights(ppo.policy, json_path, checkpoint_id="smoke")
            policy3 = TorchPolicy()
            meta = load_v2_weights(policy3, json_path)
            check(meta.get("format") == "monopdeal-ppo-v2", f"v2 JSON metadata roundtrip ({meta})")
            with torch.no_grad():
                lp3, v3 = policy3(obs_t, mask_t)
            check(
                torch.allclose(lp1, lp3, atol=1e-6) and torch.allclose(v1, v3, atol=1e-6),
                "forward pass identical after v2 JSON export->load roundtrip",
            )
    finally:
        env2.close()

    # ─── summary ────────────────────────────────────────────────────────────
    print()
    if FAILURES:
        print(f"SMOKE TEST FAIL ({len(FAILURES)} failing checks, mode={mode}):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print(f"SMOKE TEST PASS (mode={mode} worker: {worker_path})")
    if mode == "mock":
        print("WARNING: real-worker test is PENDING — rerun this script once")
        print("packages/ai/dist/worker.mjs exists.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
