"""Export a TorchPolicy state_dict to the `monopdeal-ppo-v2` weight JSON format
(docs/rl-architecture.md section 4).

CRITICAL layout note: torch nn.Linear stores weight as [out, in], while the JSON
format is row-major [in, out] (e.g. w1[i*512+j] = input i -> hidden j). Every
matrix is therefore transposed before flattening.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

# Load model.py by file path so this module works even while the legacy
# monopdeal_rl/__init__.py (which imports the old socket env) is being replaced.
_MODEL_PATH = Path(__file__).resolve().parent / "model.py"
_spec = importlib.util.spec_from_file_location("monopdeal_rl_model", _MODEL_PATH)
_model_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_model_mod)
TorchPolicy = _model_mod.TorchPolicy

FORMAT = "monopdeal-ppo-v2"
ARCH = "ln-resmlp-v1"
ALGORITHM = "ppo-torch"


def _linear_to_json(linear: torch.nn.Linear) -> tuple[list[float], list[float]]:
    """Return (w, b) in JSON layout: w is [in, out] row-major (transposed)."""
    w = linear.weight.detach().to(torch.float32).t().contiguous().view(-1)
    b = linear.bias.detach().to(torch.float32).view(-1)
    return w.tolist(), b.tolist()


def _ln_to_json(ln: torch.nn.LayerNorm) -> tuple[list[float], list[float]]:
    g = ln.weight.detach().to(torch.float32).view(-1)
    b = ln.bias.detach().to(torch.float32).view(-1)
    return g.tolist(), b.tolist()


def export_weights(
    model: TorchPolicy,
    path: str | Path,
    checkpoint_id: str = "",
    trained_at: str | None = None,
    extra_meta: dict | None = None,
) -> dict:
    """Export model weights to the section-4 JSON format. Returns the document."""
    w1, b1 = _linear_to_json(model.fc1)
    ln1g, ln1b = _ln_to_json(model.ln1)
    w2, b2 = _linear_to_json(model.fc2)
    ln2g, ln2b = _ln_to_json(model.ln2)
    w3, b3 = _linear_to_json(model.fc3)
    ln3g, ln3b = _ln_to_json(model.ln3)
    wp, bp = _linear_to_json(model.policy_head)
    wv1, bv1 = _linear_to_json(model.value_fc1)
    wv2, bv2 = _linear_to_json(model.value_fc2)

    doc = {
        "format": FORMAT,
        "arch": ARCH,
        "algorithm": ALGORITHM,
        "featureSize": model.feature_size,
        "maxActions": model.max_actions,
        "checkpointId": checkpoint_id,
        "trainedAt": trained_at or datetime.now(timezone.utc).isoformat(),
        "weights": {
            "w1": w1, "b1": b1, "ln1g": ln1g, "ln1b": ln1b,
            "w2": w2, "b2": b2, "ln2g": ln2g, "ln2b": ln2b,
            "w3": w3, "b3": b3, "ln3g": ln3g, "ln3b": ln3b,
            "wp": wp, "bp": bp,
            "wv1": wv1, "bv1": bv1, "wv2": wv2, "bv2": bv2,
        },
    }
    if extra_meta:
        doc.update(extra_meta)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Path to a TorchPolicy state_dict (.pt/.pth)")
    parser.add_argument("out", help="Output weights JSON path")
    parser.add_argument("--checkpoint-id", default="")
    args = parser.parse_args()

    model = TorchPolicy()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    export_weights(model, args.out, checkpoint_id=args.checkpoint_id)
    print(f"Exported {args.checkpoint} -> {args.out}")


if __name__ == "__main__":
    main()
