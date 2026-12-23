#!/usr/bin/env python3
"""PPO training CLI for the MonopDeal stdio-worker stack (spec section 6).

Run from packages/python-rl with the venv python:

  # curriculum starting at the random stage, 4 parallel worker envs
  .venv/bin/python scripts/train.py --timesteps 100000 --workers 4 --stage random

  # self-play (league of frozen checkpoints) + export best to best-model.json
  .venv/bin/python scripts/train.py --timesteps 500000 --self-play --export-best

  # resume from a checkpoint
  .venv/bin/python scripts/train.py --timesteps 200000 --resume data/checkpoints/latest.pt

  # fine-tune from a weights-only v2 init (e.g. behavior-cloning pretrain)
  .venv/bin/python scripts/train.py --timesteps 500000 --workers 8 --stage mixed \
      --self-play --init ../ai/data/pretrained-init-aligned.json --export-best ../ai/data/ppo-v2-best.json

Curriculum stages mirror the old TS train.ts opponent mixes (Random -> Easy ->
Medium -> Aggressive/Hoarder mix), with promotion on rolling 2-player-style
win rate vs the stage's promote_on opponent. Self-play passes frozen
checkpoints to workers as {"kind":"policy","weightsPath":...} opponents.
--export-best evaluates the current policy vs heuristic opponents through the
env, keeps the best by win rate, and exports via export_weights.py to the
monopdeal-ppo-v2 JSON format (default packages/ai/data/best-model.json).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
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
    TorchPolicyV3,
    WorkerEnv,
    evaluate_policy,
    export_weights,
    load_weights,
)

DEFAULT_BEST_MODEL = REPO_ROOT / "packages" / "ai" / "data" / "best-model.json"

# Curriculum stages mirroring the old packages/ai/src/train.ts CURRICULUM
# (weights are % mixes over heuristic opponent kinds; promote_on/promote_wr
# gate promotion on rolling win rate vs that opponent).
STAGES: dict[str, dict] = {
    "random": {
        "mix": {"random": 80, "easy": 20},
        "promote_on": "random",
        "promote_wr": 0.75,
    },
    "easy": {
        "mix": {"random": 30, "easy": 50, "medium": 10, "aggressive": 5, "hoarder": 5},
        "promote_on": "easy",
        "promote_wr": 0.55,
    },
    "medium": {
        "mix": {"random": 10, "easy": 20, "medium": 40, "aggressive": 15, "hoarder": 15},
        "promote_on": "medium",
        "promote_wr": 0.30,
    },
    "mixed": {
        "mix": {"random": 5, "easy": 10, "medium": 50, "aggressive": 17, "hoarder": 18},
        "promote_on": "medium",
        "promote_wr": 0.38,
    },
    "final": {
        "mix": {"heuristic": 100},
        "promote_on": None,
        "promote_wr": 1.0,
    },
}
STAGE_ORDER = ["random", "easy", "medium", "mixed", "final"]
PROMOTION_WINDOW = 3  # evals averaged before promoting
LEAGUE_MAX_SIZE = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, required=True, help="total env steps to train")
    p.add_argument("--arch", choices=["v2", "v3"], default="v2",
                   help="policy architecture: v2 (flat 288-d, ln-resmlp-v1) or v3 "
                        "(candidate-centric, cand-centric-v1 — docs/architecture-v3.md; "
                        "requires a worker bundle built with the v3 encoder)")
    p.add_argument("--workers", type=int, default=4, help="parallel WorkerEnv subprocesses")
    p.add_argument("--stage", choices=STAGE_ORDER, default="random", help="curriculum starting stage")
    p.add_argument("--no-promote", action="store_true", help="disable automatic curriculum promotion")
    p.add_argument("--player-count", type=int, default=2, choices=[2, 3, 4])
    p.add_argument("--self-play", action="store_true", help="mix frozen league checkpoints into opponents")
    p.add_argument("--self-play-prob", type=float, default=0.15, help="per-seat probability of a league opponent")
    p.add_argument("--resume", type=str, default=None, help="checkpoint .pt to resume from (model+optimizer+steps)")
    p.add_argument(
        "--init",
        type=str,
        default=None,
        help="weights-only init from a monopdeal-ppo-v2/v3 export JSON (e.g. a BC pretrained "
        "init); starts from those weights with a fresh optimizer. Mutually exclusive with --resume. "
        "The JSON format must match --arch.",
    )
    p.add_argument("--eval-every", type=int, default=4096, help="timesteps between evals")
    p.add_argument("--eval-episodes", type=int, default=20, help="greedy eval episodes per eval")
    p.add_argument(
        "--export-best",
        nargs="?",
        const=str(DEFAULT_BEST_MODEL),
        default=None,
        metavar="PATH",
        help=f"export best-by-win-rate policy to PATH (default {DEFAULT_BEST_MODEL})",
    )
    p.add_argument("--checkpoint-dir", type=str, default=str(PYTHON_RL_DIR / "data" / "checkpoints"))
    p.add_argument("--rollout-steps", type=int, default=512, help="steps per env per PPO update")
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy-start", type=float, default=0.05, help="entropy bonus coeff at step 0")
    p.add_argument("--entropy-end", type=float, default=0.035, help="entropy bonus coeff at final step")
    p.add_argument("--save-eval-checkpoints", action="store_true",
                   help="export every eval checkpoint JSON under <ckpt_dir>/evals/ for later checkpoint shopping")
    p.add_argument("--mix-player-counts", action="store_true",
                   help="sample playerCount in {2,3,4} per training and eval episode (multi-player dynamics)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worker-path", type=str, default=None, help="override worker binary (else MONOPDEAL_WORKER or packages/ai/dist/worker.mjs)")
    return p.parse_args()


def sample_opponents(
    mix: dict[str, int],
    n_seats: int,
    league_paths: list[str],
    self_play_prob: float,
    rng: random.Random,
) -> list[dict]:
    """Sample one opponent spec per non-agent seat from the stage mix (+ league)."""
    kinds = [k for k, w in mix.items() if w > 0]
    weights = [mix[k] for k in kinds]
    opponents = []
    for _ in range(n_seats):
        if league_paths and rng.random() < self_play_prob:
            opponents.append({"kind": "policy", "weightsPath": rng.choice(league_paths)})
        else:
            opponents.append({"kind": rng.choices(kinds, weights=weights, k=1)[0]})
    return opponents


class League:
    """Small league of frozen best checkpoints for self-play opponents."""

    def __init__(self, directory: str | Path, max_size: int = LEAGUE_MAX_SIZE) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_size = max_size
        self.meta_path = self.dir / "league.json"
        self.entries: list[dict] = []
        if self.meta_path.is_file():
            try:
                self.entries = json.loads(self.meta_path.read_text()).get("entries", [])
                # Normalize stored paths to absolute (older runs may have
                # stored CWD-relative paths that workers cannot resolve).
                for entry in self.entries:
                    entry["path"] = str(Path(entry["path"]).expanduser().resolve())
            except (json.JSONDecodeError, OSError):
                self.entries = []

    def paths(self) -> list[str]:
        return [e["path"] for e in self.entries if Path(e["path"]).is_file()]

    def maybe_add(self, weights_path: Path, win_rate: float, step: int) -> None:
        self.entries = [e for e in self.entries if Path(e["path"]).is_file()]
        self.entries.append(
            {
                "path": str(Path(weights_path).expanduser().resolve()),
                "win_rate": win_rate,
                "step": step,
            }
        )
        self.entries.sort(key=lambda e: e["win_rate"], reverse=True)
        while len(self.entries) > self.max_size:
            dropped = self.entries.pop()
            try:
                Path(dropped["path"]).unlink()
            except OSError:
                pass
        self.meta_path.write_text(json.dumps({"entries": self.entries}, indent=2))


def main() -> int:
    args = parse_args()
    if args.resume and args.init:
        print("error: --resume and --init are mutually exclusive", file=sys.stderr)
        return 2
    # Resolve every CLI path to absolute up front: league weightsPath values
    # cross the process boundary to worker subprocesses that run with a
    # different CWD (repo root), so relative paths must never be stored or
    # sent. (WorkerEnv additionally normalizes opponent weightsPath itself.)
    for attr in ("resume", "init", "export_best", "worker_path"):
        value = getattr(args, attr)
        if value:
            setattr(args, attr, str(Path(value).expanduser().resolve()))
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt_dir = Path(args.checkpoint_dir).expanduser().resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    league = League(ckpt_dir / "league") if args.self_play else None

    worker_path = args.worker_path or os.environ.get("MONOPDEAL_WORKER")
    envs = [
        WorkerEnv(worker_path=worker_path, player_count=args.player_count, arch=args.arch)
        for _ in range(max(1, args.workers))
    ]
    eval_env = WorkerEnv(worker_path=worker_path, player_count=args.player_count, arch=args.arch)

    config = PPOConfig(
        lr=args.lr,
        rollout_steps_per_env=args.rollout_steps,
        minibatch_size=args.minibatch_size,
        seed=args.seed,
        entropy_coeff_start=args.entropy_start,
        entropy_coeff_end=args.entropy_end,
    )
    policy = TorchPolicyV3() if args.arch == "v3" else TorchPolicy()
    if args.init:
        meta = load_weights(policy, args.init)
        print(
            f"[init] loaded weights-only init from {args.init} "
            f"(checkpointId={meta.get('checkpointId')!r}, trainedAt={meta.get('trainedAt')!r}); "
            "fresh optimizer, num_steps=0"
        )
    ppo = PPO(envs, policy, config)
    if args.resume:
        ppo.load(args.resume)
        print(f"[resume] loaded {args.resume} (num_steps={ppo.num_steps})")

    state = {
        "stage_idx": STAGE_ORDER.index(args.stage),
        "best_wr": -1.0,
        "wr_history": [],
    }
    state_path = ckpt_dir / "train-state.json"
    if args.resume and state_path.is_file():
        try:
            saved = json.loads(state_path.read_text())
            state["best_wr"] = float(saved.get("best_wr", -1.0))
            state["stage_idx"] = int(saved.get("stage_idx", state["stage_idx"]))
            state["wr_history"] = list(saved.get("wr_history", []))
            print(
                f"[resume] trainer state: best_wr={state['best_wr']:.2f} "
                f"stage={STAGE_ORDER[state['stage_idx']]}"
            )
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    next_eval_step = ppo.num_steps + args.eval_every

    print("=" * 72)
    print("MonopDeal PPO training (PyTorch, stdio worker bridge)")
    print(f"  arch           : {args.arch}")
    print(f"  timesteps      : {args.timesteps} (resuming at {ppo.num_steps})")
    if args.init:
        print(f"  weights init   : {args.init} (weights-only, fresh optimizer)")
    print(f"  workers        : {len(envs)} x rollout_steps={config.rollout_steps_per_env}")
    print(f"  stage          : {STAGE_ORDER[state['stage_idx']]}"
          f"{' (fixed)' if args.no_promote else ' (auto-promote)'}")
    print(f"  player count   : {args.player_count}")
    print(f"  self-play      : {'on (prob ' + str(args.self_play_prob) + ', league ' + str(len(league.paths())) + ')' if league else 'off'}")
    print(f"  lr={config.lr}  epochs={config.epochs}  minibatch={config.minibatch_size}")
    print(f"  entropy coeff: {config.entropy_coeff_start} -> {config.entropy_coeff_end}")
    print(f"  eval every     : {args.eval_every} steps x {args.eval_episodes} episodes")
    print(f"  export best    : {args.export_best or 'off'}")
    print(f"  worker         : {envs[0].worker_path}")
    print("=" * 72)

    def current_mix() -> dict[str, int]:
        return STAGES[STAGE_ORDER[state["stage_idx"]]]["mix"]

    def train_reset_options(env_idx: int) -> dict:
        pc = rng.choice([2, 3, 4]) if args.mix_player_counts else args.player_count
        return {
            "opponents": sample_opponents(
                current_mix(),
                pc - 1,
                league.paths() if league else [],
                args.self_play_prob if league else 0.0,
                rng,
            ),
            "playerCount": pc,
        }

    def do_eval(record: dict) -> None:
        nonlocal next_eval_step
        next_eval_step = ppo.num_steps + args.eval_every
        stage_name = STAGE_ORDER[state["stage_idx"]]
        stage = STAGES[stage_name]

        def eval_reset_options(ep: int) -> dict:
            # Eval vs heuristic opponents only (stable metric, no league).
            # With --mix-player-counts the eval samples 2/3/4 players per
            # episode too, so the internal bar metric covers all formats
            # (matching the arena's 2/3/4-player evaluation set).
            pc = rng.choice([2, 3, 4]) if args.mix_player_counts else args.player_count
            return {
                "opponents": sample_opponents(stage["mix"], pc - 1, [], 0.0, rng),
                "playerCount": pc,
            }

        eval_stats = evaluate_policy(
            ppo.policy, eval_env, args.eval_episodes,
            reset_options_fn=eval_reset_options, seed=args.seed + ppo.num_steps,
        )

        # Per-heuristic-kind win rates (an episode counts toward each kind seated).
        per_kind: dict[str, list[int]] = {}
        for e in eval_stats["details"]:
            for op in e["opponents"] or []:
                kind = op.get("kind")
                if kind == "policy":
                    continue
                w, t = per_kind.get(kind, [0, 0])
                per_kind[kind] = [w + (1 if e["win"] else 0), t + 1]
        wr_vs = {k: w / t for k, (w, t) in per_kind.items() if t > 0}
        wr_str = " ".join(f"vs {k}={v:.2f}" for k, v in sorted(wr_vs.items()))

        print(
            f"[eval @ {ppo.num_steps}] "
            f"rollout: rew={record['mean_reward']:.3f} wr={record['win_rate']:.2f} "
            f"len={record['mean_length']:.1f} eps={record['episodes']} | "
            f"loss={record['loss']:.3f} (pi={record['policy_loss']:.3f} "
            f"v={record['value_loss']:.3f}) ent={record['entropy']:.2f} | "
            f"eval: wr={eval_stats['win_rate']:.2f} rew={eval_stats['mean_reward']:.3f} "
            f"len={eval_stats['mean_length']:.1f} trunc={eval_stats['truncation_rate']:.2f} {wr_str} | "
            f"stage={stage_name} best={state['best_wr']:.2f}"
            + (f" league={len(league.paths())}" if league else "")
        )

        # Curriculum promotion on rolling win rate vs the stage's promote_on kind.
        promote_on = stage["promote_on"]
        if promote_on and not args.no_promote and state["stage_idx"] < len(STAGE_ORDER) - 1:
            state["wr_history"].append(wr_vs.get(promote_on))
            window = [w for w in state["wr_history"][-PROMOTION_WINDOW:] if w is not None]
            if len(window) >= PROMOTION_WINDOW and sum(window) / len(window) >= stage["promote_wr"]:
                state["stage_idx"] += 1
                state["wr_history"].clear()
                print(f"[curriculum] promoted to stage '{STAGE_ORDER[state['stage_idx']]}'")

        # Best export, selected on the BAR matchup (vs HeuristicAI) when that
        # opponent is seated in the eval panel, else on overall win rate.
        # (Overall-wr selection exported checkpoints that were worse on the
        # matchup that matters — e.g. burst 4 exported @49152 with
        # vs-heuristic=0.38 over @40960 with vs-heuristic=0.48.)
        bar_wr = wr_vs.get("heuristic")
        metric = bar_wr if bar_wr is not None else eval_stats["win_rate"]
        metric_name = "bar wr (vs heuristic)" if bar_wr is not None else "win rate"
        if args.export_best and metric > state["best_wr"]:
            state["best_wr"] = metric
            export_weights(
                ppo.policy,
                args.export_best,
                checkpoint_id=f"ppo_step{ppo.num_steps}",
                extra_meta={
                    "winRate": eval_stats["win_rate"],
                    "barWinRate": bar_wr,
                    "stage": stage_name,
                    "numSteps": ppo.num_steps,
                },
            )
            ppo.save(ckpt_dir / "best.pt")
            print(f"[export] new best {metric_name} {state['best_wr']:.2f} -> {args.export_best}")

        # Self-play league: freeze the current policy, keep the best few.
        if league is not None:
            lg_path = league.dir / f"ckpt_step{ppo.num_steps}.json"
            export_weights(ppo.policy, lg_path, checkpoint_id=f"ppo_step{ppo.num_steps}")
            league.maybe_add(lg_path, eval_stats["win_rate"], ppo.num_steps)

        # Optional: persist every eval checkpoint for later checkpoint shopping
        # (bursts run without self-play have no league dir otherwise).
        if args.save_eval_checkpoints:
            ev_dir = ckpt_dir / "evals"
            ev_dir.mkdir(parents=True, exist_ok=True)
            export_weights(ppo.policy, ev_dir / f"ckpt_step{ppo.num_steps}.json",
                           checkpoint_id=f"ppo_step{ppo.num_steps}")

        ppo.save(ckpt_dir / "latest.pt")
        state_path.write_text(
            json.dumps(
                {
                    "best_wr": state["best_wr"],
                    "stage_idx": state["stage_idx"],
                    "wr_history": state["wr_history"],
                }
            )
        )

    def on_rollout(ppo_: PPO, record: dict) -> None:
        if ppo_.num_steps >= next_eval_step or ppo_.num_steps >= args.timesteps:
            do_eval(record)

    try:
        ppo.learn(args.timesteps, reset_options_fn=train_reset_options, on_rollout=on_rollout)
    except KeyboardInterrupt:
        print("\n[interrupt] saving latest checkpoint")
        ppo.save(ckpt_dir / "latest.pt")
    finally:
        for env in envs + [eval_env]:
            env.close()

    print(f"\nDone. steps={ppo.num_steps} best_wr={state['best_wr']:.2f} "
          f"stage={STAGE_ORDER[state['stage_idx']]} checkpoints={ckpt_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
