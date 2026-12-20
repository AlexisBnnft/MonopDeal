#!/usr/bin/env python3
"""End-to-end parity test (docs/rl-architecture.md section 4, acceptance criterion).

1. Builds a seeded random TorchPolicy.
2. Runs a fixed seeded input vector (288) + fixed boolean mask (128) through it.
3. Exports the weights to the monopdeal-ppo-v2 JSON format and dumps
   {input, mask, probs, value} to a temp JSON.
4. Subprocess-runs `npx -y tsx packages/ai/src/infer/parity-check.ts` which loads
   the weights into the TS InferNetwork, runs forward on the same input/mask,
   and compares.

PASS iff max abs diff < 1e-4 on both probs and value. Exits non-zero on mismatch.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PYTHON_RL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
PARITY_CHECK_TS = REPO_ROOT / "packages" / "ai" / "src" / "infer" / "parity-check.ts"

TOLERANCE = 1e-4
WEIGHT_SEED = 1234
INPUT_SEED = 42


def _load_module(name: str, path: Path):
    """Load a module by file path (bypasses the legacy package __init__.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


model_mod = _load_module("monopdeal_rl_model", PYTHON_RL_DIR / "monopdeal_rl" / "model.py")
export_mod = _load_module("monopdeal_rl_export", PYTHON_RL_DIR / "monopdeal_rl" / "export_weights.py")
TorchPolicy = model_mod.TorchPolicy
export_weights = export_mod.export_weights


def main() -> int:
    # Seeded random weights.
    torch.manual_seed(WEIGHT_SEED)
    model = TorchPolicy()
    model.eval()

    # Fixed seeded input vector and boolean mask.
    rng = np.random.default_rng(INPUT_SEED)
    input_vec = rng.standard_normal(model_mod.FEATURE_SIZE).astype(np.float32)
    mask = (rng.random(model_mod.MAX_ACTIONS) < 0.5)
    if not mask.any():
        mask[0] = True

    x = torch.from_numpy(input_vec).unsqueeze(0)  # (1, 288)
    m = torch.from_numpy(mask).unsqueeze(0)       # (1, 128)
    with torch.no_grad():
        logprobs, value = model(x, m)
    probs = logprobs.exp().squeeze(0).numpy()
    value_scalar = float(value.squeeze(0).item())

    with tempfile.TemporaryDirectory(prefix="monopdeal-parity-") as tmp:
        tmp_path = Path(tmp)
        weights_path = tmp_path / "weights.json"
        expected_path = tmp_path / "expected.json"

        export_weights(model, weights_path, checkpoint_id="parity-check")
        with open(expected_path, "w") as f:
            json.dump({
                "input": input_vec.tolist(),
                "mask": [bool(b) for b in mask],
                "probs": probs.tolist(),
                "value": value_scalar,
            }, f)

        proc = subprocess.run(
            ["npx", "-y", "tsx", str(PARITY_CHECK_TS), str(weights_path), str(expected_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )

    if proc.returncode not in (0, 1):
        print("parity-check.ts failed to run:", file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        return 2

    # Last stdout line is the JSON result.
    result = None
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            result = json.loads(line)
            break
    if result is None:
        print("could not parse parity-check.ts output:", file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        return 2

    max_prob_diff = result["maxProbDiff"]
    value_diff = result["valueDiff"]
    print(f"max abs diff probs : {max_prob_diff:.3e} (worst idx {result['worstProbIdx']})")
    print(f"max abs diff value : {value_diff:.3e} (ts={result['tsValue']:.8f} torch={result['torchValue']:.8f})")
    print(f"tolerance          : {TOLERANCE:.1e}")

    if max_prob_diff < TOLERANCE and value_diff < TOLERANCE:
        print("PARITY PASS")
        return 0
    print("PARITY FAIL", file=sys.stderr)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
