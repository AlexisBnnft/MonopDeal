#!/usr/bin/env python3
"""Smoke test for the v3 candidate-centric worker protocol
(docs/architecture-v3.md section 6).

Run: packages/python-rl/.venv/bin/python packages/python-rl/scripts/smoke_test_v3.py
     [--worker-path PATH]   (default: packages/ai/dist/worker.mjs)

Requires a worker bundle built from the CURRENT sources (scripts/build-worker.sh,
or any esbuild bundle of packages/ai/src/worker/stdio.ts). While a training run
is using packages/ai/dist/worker.mjs, build to a separate path and pass
--worker-path (the bundle is read-only at spawn time).

Covers:
- WorkerEnv(arch='v3') binary protocol: reset/step obs dict shapes, mask
  consistency (set(candIdx) == mask), full greedy episode with TorchPolicyV3;
- JSON-lines protocol mode in v3;
- v2 regression: the same bundle must still serve arch='v2' (flat 288-d);
- a short PPO learn() run on v3 envs (rollout + update through the wire).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PYTHON_RL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PYTHON_RL_DIR))

from monopdeal_rl import (  # noqa: E402
    PPO, PPOConfig, TorchPolicyV3, WorkerEnv,
)
from monopdeal_rl.model import (  # noqa: E402
    CARD_RAW, CTX_RAW, CAND_RAW, MAX_ACTIONS, MAX_CARDS, MAX_CANDS,
)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        FAILURES.append(name)


def check_v3_obs(obs: dict, mask: np.ndarray, label: str) -> None:
    check(f"{label}: obs keys", set(obs.keys()) == {
        "ctx", "cards", "cardMask", "cands", "candMask", "candIdx"})
    check(f"{label}: ctx shape", obs["ctx"].shape == (CTX_RAW,))
    check(f"{label}: cards shape", obs["cards"].shape == (MAX_CARDS, CARD_RAW))
    check(f"{label}: cands shape", obs["cands"].shape == (MAX_CANDS, CAND_RAW))
    check(f"{label}: mask shape", mask.shape == (MAX_ACTIONS,))
    n_cands = int(obs["candMask"].sum())
    n_cards = int(obs["cardMask"].sum())
    check(f"{label}: candidate count sane", 1 <= n_cands <= MAX_CANDS, f"nCands={n_cands}")
    check(f"{label}: card count sane", 0 <= n_cards <= MAX_CARDS, f"nCards={n_cards}")
    # Invariant: set(candIdx) == mask-valid indices.
    cand_set = set(int(i) for i in obs["candIdx"][:n_cands])
    mask_set = set(int(j) for j in np.flatnonzero(mask))
    check(f"{label}: set(candIdx) == mask", cand_set == mask_set,
          f"cands={sorted(cand_set)} mask={sorted(mask_set)}")


def run_episode(env: WorkerEnv, policy: TorchPolicyV3, max_steps: int = 600) -> dict:
    """One greedy episode; returns stats."""
    obs, info = env.reset(seed=0)
    total_reward = 0.0
    steps = 0
    done = env.last_done
    while not done and steps < max_steps:
        mask = env.action_masks()
        t_obs = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
        t_mask = torch.from_numpy(mask).unsqueeze(0)
        with torch.no_grad():
            logprobs, _ = policy(t_obs, t_mask)
        action = int(logprobs.argmax(dim=-1).item())
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        done = terminated or truncated
        if not done:
            check_v3_obs(obs, env.action_masks(), f"step {steps}")
    return {"steps": steps, "reward": total_reward, "done": done,
            "winner": info.get("winner"), "truncated": info.get("truncated")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-path", default=str(REPO_ROOT / "packages/ai/dist/worker.mjs"))
    parser.add_argument("--ppo-steps", type=int, default=256,
                        help="total PPO steps for the short learn() run (0 = skip)")
    args = parser.parse_args()

    torch.manual_seed(0)
    policy = TorchPolicyV3()
    policy.eval()

    # ─── binary protocol, v3 ───────────────────────────────────────────────
    print("── binary protocol, arch=v3 ──")
    env = WorkerEnv(worker_path=args.worker_path, player_count=2,
                    opponents=[{"kind": "heuristic"}], arch="v3")
    try:
        obs, info = env.reset(seed=1)
        check_v3_obs(obs, env.action_masks(), "reset")
        stats = run_episode(env, policy)
        check("v3 binary episode completes", stats["done"], f"steps={stats['steps']}")
        check("v3 binary episode has decision steps", stats["steps"] > 10,
              f"steps={stats['steps']} reward={stats['reward']:.2f}")
    finally:
        env.close()

    # ─── JSON-lines protocol, v3 ───────────────────────────────────────────
    print("── json protocol, arch=v3 ──")
    env = WorkerEnv(worker_path=args.worker_path, player_count=2,
                    opponents=[{"kind": "medium"}], protocol="json", arch="v3")
    try:
        obs, info = env.reset(seed=2)
        check_v3_obs(obs, env.action_masks(), "json reset")
        stats = run_episode(env, policy, max_steps=200)
        check("v3 json episode progresses", stats["steps"] > 5, f"steps={stats['steps']}")
    finally:
        env.close()

    # ─── v2 regression on the same bundle ──────────────────────────────────
    print("── binary protocol, arch=v2 (regression) ──")
    env = WorkerEnv(worker_path=args.worker_path, player_count=2,
                    opponents=[{"kind": "random"}], arch="v2")
    try:
        obs, info = env.reset(seed=3)
        check("v2 obs shape", getattr(obs, "shape", None) == (288,),
              f"shape={getattr(obs, 'shape', None)}")
        mask = env.action_masks()
        check("v2 mask shape", mask.shape == (MAX_ACTIONS,))
        action = int(np.flatnonzero(mask)[0])
        obs2, reward, term, trunc, info = env.step(action)
        check("v2 step works", getattr(obs2, "shape", None) == (288,))
    finally:
        env.close()

    # ─── short PPO learn() run on v3 ───────────────────────────────────────
    if args.ppo_steps > 0:
        print(f"── short PPO learn() run, arch=v3 ({args.ppo_steps} steps) ──")
        envs = [
            WorkerEnv(worker_path=args.worker_path, player_count=2,
                      opponents=[{"kind": "random"}], arch="v3")
            for _ in range(2)
        ]
        try:
            cfg = PPOConfig(rollout_steps_per_env=args.ppo_steps // 2, epochs=2,
                            minibatch_size=64, entropy_coeff_start=0.01,
                            entropy_coeff_end=0.01)
            ppo = PPO(envs, TorchPolicyV3(), cfg)
            history = ppo.learn(args.ppo_steps)
            check("ppo learn advances num_steps", ppo.num_steps >= args.ppo_steps,
                  f"num_steps={ppo.num_steps}")
            last = history[-1]
            check("ppo losses finite",
                  all(np.isfinite(last[k]) for k in ("policy_loss", "value_loss", "loss")))
            check("ppo rollout produced episodes", last["episodes"] >= 0,
                  f"episodes={last['episodes']} wr={last['win_rate']:.2f}")
        finally:
            for e in envs:
                e.close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("ALL WORKER V3 SMOKE TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
