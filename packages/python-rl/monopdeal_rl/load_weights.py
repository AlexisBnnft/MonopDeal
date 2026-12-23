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

from monopdeal_rl.model import (
    TorchPolicy, TorchPolicyV3, CARD_RAW, CTX_RAW, CAND_RAW,
)

FORMAT = "monopdeal-ppo-v2"
ARCH = "ln-resmlp-v1"
FORMAT_V3 = "monopdeal-ppo-v3"
ARCH_V3 = "cand-centric-v1"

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


# ─── v3 candidate-centric weights (monopdeal-ppo-v3) ────────────────────────

_V3_LINEAR_KEYS = [
    ("card_emb", "wc", "bc"),
    ("ctx_emb", "wx", "bx"),
    ("cand_emb", "wk", "bk"),
    ("value_fc1", "wv1", "bv1"),
    ("value_fc2", "wv2", "bv2"),
]
# Scorer Sequential: Linear layers at indices 0, 2, 4, 6.
_V3_SCORER_KEYS = [
    (0, "ws1", "bs1"),
    (2, "ws2", "bs2"),
    (4, "ws3", "bs3"),
    (6, "wo", "bo"),
]


def _copy_linear_json(linear: torch.nn.Linear, flat, bias, path: Path, wkey: str, bkey: str) -> None:
    """Copy one JSON [in, out] row-major matrix + bias into an nn.Linear."""
    w = torch.tensor(flat, dtype=torch.float32)
    expected = linear.in_features * linear.out_features
    if w.numel() != expected:
        raise ValueError(
            f"{path}: {wkey} has {w.numel()} elements, expected {expected} "
            f"({linear.in_features}x{linear.out_features})"
        )
    b = torch.tensor(bias, dtype=torch.float32)
    if b.numel() != linear.out_features:
        raise ValueError(
            f"{path}: {bkey} has {b.numel()} elements, expected {linear.out_features}"
        )
    # JSON is [in, out] row-major; torch Linear weight is [out, in].
    linear.weight.copy_(w.view(linear.in_features, linear.out_features).t().contiguous())
    linear.bias.copy_(b)


def load_v3_weights(model: TorchPolicyV3, path: str | Path, strict: bool = True) -> dict:
    """Load v3 JSON weights into `model` (in place). Returns the doc metadata.

    Raises ValueError on format/arch/dimension mismatch or missing/misshaped
    keys (unless strict=False, which skips validation).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Weights JSON not found: {path}")
    doc = json.loads(path.read_text())

    if strict:
        if doc.get("format") != FORMAT_V3:
            raise ValueError(f"{path}: expected format {FORMAT_V3!r}, got {doc.get('format')!r}")
        if doc.get("arch") != ARCH_V3:
            raise ValueError(f"{path}: expected arch {ARCH_V3!r}, got {doc.get('arch')!r}")
        for key, expected in (
            ("cardRaw", CARD_RAW),
            ("ctxRaw", CTX_RAW),
            ("candRaw", CAND_RAW),
            ("maxActions", model.max_actions),
        ):
            if doc.get(key) != expected:
                raise ValueError(f"{path}: {key} {doc.get(key)} != model {expected}")

    weights = doc.get("weights")
    if not isinstance(weights, dict):
        raise ValueError(f"{path}: missing 'weights' object")

    with torch.no_grad():
        for attr, wkey, bkey in _V3_LINEAR_KEYS:
            linear = getattr(model, attr)
            if wkey not in weights or bkey not in weights:
                raise ValueError(f"{path}: missing keys {wkey!r}/{bkey!r} in weights")
            _copy_linear_json(linear, weights[wkey], weights[bkey], path, wkey, bkey)
        for idx, wkey, bkey in _V3_SCORER_KEYS:
            linear = model.scorer[idx]
            if not isinstance(linear, torch.nn.Linear):
                raise ValueError(f"{path}: scorer[{idx}] is not a Linear layer")
            if wkey not in weights or bkey not in weights:
                raise ValueError(f"{path}: missing keys {wkey!r}/{bkey!r} in weights")
            _copy_linear_json(linear, weights[wkey], weights[bkey], path, wkey, bkey)

    return {k: doc.get(k) for k in ("format", "arch", "algorithm", "checkpointId", "trainedAt")}


def load_weights(model: TorchPolicy | TorchPolicyV3, path: str | Path, strict: bool = True) -> dict:
    """Load a weight JSON into `model`, dispatching on the document's `format`
    tag (v2 -> load_v2_weights, v3 -> load_v3_weights). The model shape must
    match the document format. Duck-typed (hasattr) rather than isinstance:
    scripts loading model.py by file path can hold distinct module instances
    whose classes would fail an isinstance check."""
    path = Path(path)
    doc = json.loads(path.read_text())
    fmt = doc.get("format")
    is_v3_model = hasattr(model, "card_emb") and hasattr(model, "scorer")
    if fmt == FORMAT_V3:
        if not is_v3_model:
            raise ValueError(f"{path}: v3 weights require a TorchPolicyV3 model")
        return load_v3_weights(model, path, strict)
    if is_v3_model:
        raise ValueError(f"{path}: v2 weights require a TorchPolicy model")
    return load_v2_weights(model, path, strict)
