"""Load a `monopdeal-ppo-v2` weight JSON (docs/rl-architecture.md section 4)
back into a TorchPolicy — the inverse of export_weights.py.

Used for weights-only initialization (e.g. fine-tuning from a behavior-cloning
pretrained init): loads weights only, no optimizer state, so training starts
from these weights with a fresh optimizer.

Layout note (mirror of export_weights.py): the JSON stores every matrix
row-major [in, out] (w1[i*512+j] = input i -> hidden j), while torch nn.Linear
stores weight as [out, in]. Every matrix is therefore reshaped to [in, out]
and transposed back before copying.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from monopdeal_rl.model import TorchPolicy

FORMAT = "monopdeal-ppo-v2"
ARCH = "ln-resmlp-v1"

_LINEAR_KEYS = [
    ("fc1", "w1", "b1"),
    ("fc2", "w2", "b2"),
    ("fc3", "w3", "b3"),
    ("policy_head", "wp", "bp"),
    ("value_fc1", "wv1", "bv1"),
    ("value_fc2", "wv2", "bv2"),
]
_LN_KEYS = [
    ("ln1", "ln1g", "ln1b"),
    ("ln2", "ln2g", "ln2b"),
    ("ln3", "ln3g", "ln3b"),
]


def load_v2_weights(model: TorchPolicy, path: str | Path, strict: bool = True) -> dict:
    """Load v2 JSON weights into `model` (in place). Returns the doc metadata.

    Raises ValueError on format/arch/size mismatch or missing/misshaped keys
    (unless strict=False, which skips validation).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Weights JSON not found: {path}")
    doc = json.loads(path.read_text())

    if strict:
        if doc.get("format") != FORMAT:
            raise ValueError(f"{path}: expected format {FORMAT!r}, got {doc.get('format')!r}")
        if doc.get("arch") != ARCH:
            raise ValueError(f"{path}: expected arch {ARCH!r}, got {doc.get('arch')!r}")
        if doc.get("featureSize") != model.feature_size:
            raise ValueError(
                f"{path}: featureSize {doc.get('featureSize')} != model {model.feature_size}"
            )
        if doc.get("maxActions") != model.max_actions:
            raise ValueError(
                f"{path}: maxActions {doc.get('maxActions')} != model {model.max_actions}"
            )

    weights = doc.get("weights")
    if not isinstance(weights, dict):
        raise ValueError(f"{path}: missing 'weights' object")

    with torch.no_grad():
        for attr, wkey, bkey in _LINEAR_KEYS:
            linear = getattr(model, attr)
            if wkey not in weights or bkey not in weights:
                raise ValueError(f"{path}: missing keys {wkey!r}/{bkey!r} in weights")
            flat = torch.tensor(weights[wkey], dtype=torch.float32)
            expected = linear.in_features * linear.out_features
            if flat.numel() != expected:
                raise ValueError(
                    f"{path}: {wkey} has {flat.numel()} elements, expected {expected} "
                    f"({linear.in_features}x{linear.out_features})"
                )
            # JSON is [in, out] row-major; torch Linear weight is [out, in].
            w = flat.view(linear.in_features, linear.out_features).t().contiguous()
            b = torch.tensor(weights[bkey], dtype=torch.float32)
            if b.numel() != linear.out_features:
                raise ValueError(
                    f"{path}: {bkey} has {b.numel()} elements, expected {linear.out_features}"
                )
            linear.weight.copy_(w)
            linear.bias.copy_(b)

        for attr, gkey, bkey in _LN_KEYS:
            ln = getattr(model, attr)
            if gkey not in weights or bkey not in weights:
                raise ValueError(f"{path}: missing keys {gkey!r}/{bkey!r} in weights")
            g = torch.tensor(weights[gkey], dtype=torch.float32)
            b = torch.tensor(weights[bkey], dtype=torch.float32)
            if g.numel() != ln.normalized_shape[0] or b.numel() != ln.normalized_shape[0]:
                raise ValueError(f"{path}: {gkey}/{bkey} size mismatch for {attr}")
            ln.weight.copy_(g)
            ln.bias.copy_(b)

    return {k: doc.get(k) for k in ("format", "arch", "algorithm", "checkpointId", "trainedAt")}
