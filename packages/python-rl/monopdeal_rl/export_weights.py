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

FORMAT_V3 = "monopdeal-ppo-v3"
ARCH_V3 = "cand-centric-v1"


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
    model: "TorchPolicy | TorchPolicyV3",
    path: str | Path,
    checkpoint_id: str = "",
    trained_at: str | None = None,
    extra_meta: dict | None = None,
) -> dict:
    """Export model weights to the section-4 JSON format. Returns the document.

    Dispatches on the model shape: TorchPolicy -> monopdeal-ppo-v2,
    TorchPolicyV3 -> monopdeal-ppo-v3 (docs/architecture-v3.md section 5).
    Duck-typed (hasattr) rather than isinstance: the training scripts load
    model.py by file path, which can create distinct module instances whose
    classes would fail an isinstance check.
    """
    if hasattr(model, "card_emb") and hasattr(model, "scorer"):
        return export_weights_v3(model, path, checkpoint_id, trained_at, extra_meta)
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


def export_weights_v3(
    model: "TorchPolicyV3",
    path: str | Path,
    checkpoint_id: str = "",
    trained_at: str | None = None,
    extra_meta: dict | None = None,
) -> dict:
    """Export TorchPolicyV3 weights to the monopdeal-ppo-v3 JSON format
    (docs/architecture-v3.md section 5). Same [in, out] row-major convention
    as v2 (matrices transposed from nn.Linear's [out, in])."""
    m = _model_mod
    wc, bc = _linear_to_json(model.card_emb)
    wx, bx = _linear_to_json(model.ctx_emb)
    wk, bk = _linear_to_json(model.cand_emb)
    scorer_linears = [layer for layer in model.scorer if isinstance(layer, torch.nn.Linear)]
    if len(scorer_linears) != 4:
        raise ValueError(f"expected 4 Linear layers in scorer, got {len(scorer_linears)}")
    ws1, bs1 = _linear_to_json(scorer_linears[0])
    ws2, bs2 = _linear_to_json(scorer_linears[1])
    ws3, bs3 = _linear_to_json(scorer_linears[2])
    wo, bo = _linear_to_json(scorer_linears[3])
    wv1, bv1 = _linear_to_json(model.value_fc1)
    wv2, bv2 = _linear_to_json(model.value_fc2)

    doc = {
        "format": FORMAT_V3,
        "arch": ARCH_V3,
        "algorithm": ALGORITHM,
        "cardRaw": m.CARD_RAW,
        "ctxRaw": m.CTX_RAW,
        "candRaw": m.CAND_RAW,
        "maxActions": model.max_actions,
        "maxCards": m.MAX_CARDS,
        "maxCands": m.MAX_CANDS,
        "checkpointId": checkpoint_id,
        "trainedAt": trained_at or datetime.now(timezone.utc).isoformat(),
        "weights": {
            "wc": wc, "bc": bc,
            "wx": wx, "bx": bx,
            "wk": wk, "bk": bk,
            "ws1": ws1, "bs1": bs1,
            "ws2": ws2, "bs2": bs2,
            "ws3": ws3, "bs3": bs3,
            "wo": wo, "bo": bo,
            "wv1": wv1, "bv1": bv1,
            "wv2": wv2, "bv2": bv2,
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

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    # Sniff the architecture from the state_dict keys (v3 has card_emb.*).
    if any(k.startswith("card_emb.") for k in state):
        model = _model_mod.TorchPolicyV3()
    else:
        model = TorchPolicy()
    model.load_state_dict(state)
    model.eval()
    export_weights(model, args.out, checkpoint_id=args.checkpoint_id)
    print(f"Exported {args.checkpoint} -> {args.out}")


if __name__ == "__main__":
    main()
