#!/usr/bin/env python3
"""Regression test: self-play league checkpoint paths across the worker boundary.

Bug (fixed in this wave): league `weightsPath` values were stored/passed
RELATIVE to train.py's CWD (packages/python-rl), but worker subprocesses run
with cwd=repo root — the first league insertion (step 8192) crashed with
"failed to load policy weights ... ENOENT". Fixes:
  1. WorkerEnv normalizes every opponent weightsPath to an absolute path
     (resolved against the Python CWD) before sending it to the worker.
  2. train.py resolves --checkpoint-dir/--export-best/--init/--resume/
     --worker-path to absolute at startup; League stores absolute paths and
     normalizes older relative entries on load.

This script:
  A. Runs the fine-tune launch command PAST the first league insertion
     (eval @ 8192 -> league insert -> post-insertion rollouts seat policy
     opponents -> workers must load league weights mid-run).
  B. Runs a variant with a RELATIVE --checkpoint-dir from a different CWD
     (the original crash scenario).
  C. Verifies every league checkpoint loads — via load_v2_weights AND through
     a real worker reset+steps with a policy opponent using the path exactly
     as stored in league.json, plus a deliberately RELATIVE weightsPath to
     exercise the WorkerEnv normalization.
  D. Reports throughput and the 500k-step extrapolation at 8 workers.

Run from packages/python-rl:  .venv/bin/python scripts/regression_selfplay.py
Exit 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PYTHON_RL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
VENV_PY = PYTHON_RL_DIR / ".venv" / "bin" / "python"
TRAIN_PY = PYTHON_RL_DIR / "scripts" / "train.py"
INIT_JSON = REPO_ROOT / "packages" / "ai" / "data" / "pretrained-init-strong-hard.json"

MAIN_CKPT_DIR = Path("/tmp/ppo-regression-check")
REL_CWD = Path("/tmp/ppo-regression-rel")

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    status = "ok  " if condition else "FAIL"
    print(f"  [{status}] {label}")
    if not condition:
        FAILURES.append(label)


def run_training(cmd: list[str], cwd: Path, label: str) -> tuple[str, float, int]:
    print(f"\n--- {label} ---")
    print(f"$ {' '.join(cmd)}")
    print(f"(cwd={cwd})")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    out = proc.stdout + proc.stderr
    # Print the interesting lines only.
    for line in out.splitlines():
        if any(k in line for k in ("[init]", "[eval", "[export]", "[curriculum]", "[resume]", "Done.", "Error", "error", "Traceback")):
            print(f"  {line}")
    print(f"  (rc={proc.returncode}, {elapsed:.1f}s)")
    return out, elapsed, proc.returncode


def parse_final_steps(out: str) -> int:
    m = re.search(r"Done\. steps=(\d+)", out)
    return int(m.group(1)) if m else -1


def validate_league(ckpt_dir: Path, label: str) -> list[str]:
    """Check league checkpoints load in Python AND through a real worker."""
    print(f"\n--- {label}: league checkpoint validation ---")
    sys.path.insert(0, str(PYTHON_RL_DIR))
    from monopdeal_rl import TorchPolicy, WorkerEnv, load_v2_weights

    league_dir = ckpt_dir / "league"
    meta_path = league_dir / "league.json"
    check(meta_path.is_file(), f"{label}: league.json exists")
    if not meta_path.is_file():
        return []
    entries = json.loads(meta_path.read_text()).get("entries", [])
    check(len(entries) >= 1, f"{label}: {len(entries)} league checkpoint(s) recorded")

    paths = []
    for entry in entries:
        p = Path(entry["path"])
        check(p.is_absolute(), f"{label}: stored weightsPath is absolute: {entry['path']}")
        check(p.is_file(), f"{label}: checkpoint file exists: {p.name}")
        # 1) Python-side load.
        try:
            meta = load_v2_weights(TorchPolicy(), p)
            check(meta.get("format") == "monopdeal-ppo-v2", f"{label}: {p.name} loads via load_v2_weights")
        except Exception as e:
            check(False, f"{label}: {p.name} load_v2_weights failed: {e}")
        paths.append(entry["path"])

    # 2) Worker-side load: reset a real worker with a policy opponent using
    #    the path EXACTLY as stored, then take masked-random steps.
    if paths:
        env = WorkerEnv(player_count=2)
        try:
            rng = np.random.default_rng(0)
            for stored_path in paths:
                obs, info = env.reset(
                    seed=1,
                    options={"opponents": [{"kind": "policy", "weightsPath": stored_path}], "playerCount": 2},
                )
                ok = obs.shape == (288,)
                for _ in range(10):
                    valid = np.flatnonzero(env.action_masks())
                    obs, r, term, trunc, info = env.step(int(rng.choice(valid)))
                    if term or trunc:
                        obs, info = env.reset(
                            seed=2,
                            options={"opponents": [{"kind": "policy", "weightsPath": stored_path}], "playerCount": 2},
                        )
                check(ok, f"{label}: worker loaded policy opponent from stored path {Path(stored_path).name} (+10 steps)")

            # 3) Deliberately RELATIVE weightsPath: WorkerEnv must normalize it.
            rel = os.path.relpath(paths[0], Path.cwd())
            obs, info = env.reset(
                seed=3,
                options={"opponents": [{"kind": "policy", "weightsPath": rel}], "playerCount": 2},
            )
            check(obs.shape == (288,), f"{label}: worker accepts RELATIVE weightsPath (normalized by WorkerEnv): {rel}")
        finally:
            env.close()
    return paths


def main() -> int:
    if not INIT_JSON.is_file():
        print(f"FAIL: init file missing: {INIT_JSON}")
        return 1
    for d in (MAIN_CKPT_DIR, REL_CWD):
        if d.exists():
            shutil.rmtree(d)
    REL_CWD.mkdir(parents=True)

    # ─── A. Main run: the fine-tune launch command, past first league insert ──
    main_cmd = [
        str(VENV_PY), str(TRAIN_PY),
        "--init", str(INIT_JSON),
        "--timesteps", "20000",
        "--workers", "2",
        "--stage", "mixed",
        "--self-play",
        "--eval-every", "8192",
        "--eval-episodes", "5",
        "--checkpoint-dir", str(MAIN_CKPT_DIR),
    ]
    out, elapsed, rc = run_training(main_cmd, cwd=PYTHON_RL_DIR, label="A. main run (absolute checkpoint dir)")
    check(rc == 0, f"A: train.py exited 0 (rc={rc})")
    check("Worker error" not in out and "RuntimeError" not in out, "A: no worker errors / RuntimeError in output")
    check("[init]" in out, "A: weights-only init was loaded")
    steps = parse_final_steps(out)
    check(steps >= 20000, f"A: completed {steps} steps (>= 20000)")
    n_evals = out.count("[eval @")
    check(n_evals >= 2, f"A: {n_evals} evals ran (past the step-8192 league insertion)")
    validate_league(MAIN_CKPT_DIR, "A")

    # ─── B. Relative-checkpoint-dir variant (the original crash scenario) ────
    rel_cmd = [
        str(VENV_PY), str(TRAIN_PY),
        "--init", str(INIT_JSON),
        "--timesteps", "9000",
        "--workers", "1",
        "--stage", "mixed",
        "--self-play",
        "--eval-every", "8192",
        "--eval-episodes", "2",
        "--checkpoint-dir", "ckpts-rel",  # RELATIVE, resolved from REL_CWD
    ]
    out_b, elapsed_b, rc_b = run_training(rel_cmd, cwd=REL_CWD, label="B. relative --checkpoint-dir from foreign CWD")
    check(rc_b == 0, f"B: train.py exited 0 (rc={rc_b})")
    check("Worker error" not in out_b and "RuntimeError" not in out_b, "B: no worker errors / RuntimeError in output")
    check(parse_final_steps(out_b) >= 9000, f"B: completed {parse_final_steps(out_b)} steps (>= 9000)")
    validate_league(REL_CWD / "ckpts-rel", "B")

    # ─── D. Throughput ────────────────────────────────────────────────────────
    print("\n--- D. throughput ---")
    agg = steps / elapsed if elapsed > 0 else 0
    per_worker = agg / 2
    ext_8w = 500_000 / (per_worker * 8) if per_worker > 0 else float("inf")
    print(f"  main run : {steps} steps in {elapsed:.1f}s with 2 workers")
    print(f"  aggregate : {agg:.1f} steps/s ({per_worker:.1f} steps/s/worker)")
    print(f"  crashed run reference: ~8192 steps in ~120s with 8 workers (~68 steps/s aggregate)")
    print(f"  extrapolation: 500k steps at 8 workers ~= {ext_8w / 3600:.2f} h "
          f"(at {per_worker * 8:.0f} steps/s aggregate)")

    print()
    if FAILURES:
        print(f"REGRESSION FAIL ({len(FAILURES)} failing checks):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("REGRESSION PASS: self-play league checkpoints load across the worker boundary")
    print(f"artifacts kept for inspection: {MAIN_CKPT_DIR} and {REL_CWD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
