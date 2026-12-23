"""Loader for the binary behavior-cloning dataset written by
packages/ai/src/distill/record.ts (format `monopdeal-demos-v1`).

Files in the dataset directory:
  obs.f32     little-endian float32, N*288  (encodeState observations)
  actions.i32 little-endian int32,  N       (global action indices 0..127)
  masks.u8    uint8,             N*128      (1 = valid action)
  meta.json   {count, teachers, games, skipped, ...}

Usage:
    from monopdeal_rl.distill_data import load_dataset
    train, val, meta = load_dataset("packages/ai/data/demos", val_fraction=0.1)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from monopdeal_rl.model import (
        CARD_RAW, CTX_RAW, CAND_RAW, MAX_ACTIONS, MAX_CARDS, MAX_CANDS,
    )
except ImportError:
    # Loaded by file path (scripts/pretrain.py loads modules this way, without
    # the package on sys.path) — load model.py directly, same pattern as
    # export_weights.py.
    import importlib.util

    _MODEL_PATH = Path(__file__).resolve().parent / "model.py"
    _spec = importlib.util.spec_from_file_location("monopdeal_rl_model", _MODEL_PATH)
    _model_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_model_mod)
    CARD_RAW = _model_mod.CARD_RAW
    CTX_RAW = _model_mod.CTX_RAW
    CAND_RAW = _model_mod.CAND_RAW
    MAX_ACTIONS = _model_mod.MAX_ACTIONS
    MAX_CARDS = _model_mod.MAX_CARDS
    MAX_CANDS = _model_mod.MAX_CANDS

FEATURE_SIZE = 288


@dataclass
class DemoDataset:
    """A split of the demonstration dataset (numpy arrays, ready for torch)."""

    obs: np.ndarray      # (N, 288) float32
    actions: np.ndarray  # (N,) int64
    masks: np.ndarray    # (N, 128) bool
    meta: dict

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def chance_accuracy(self) -> float:
        """Expected accuracy of uniform sampling over each row's valid actions."""
        if len(self) == 0:
            return 0.0
        valid = self.masks.sum(axis=1)
        return float(np.mean(1.0 / np.maximum(valid, 1)))


def load_dataset(
    data_dir: str | Path,
    val_fraction: float = 0.1,
    shuffle: bool = True,
    seed: int = 0,
) -> tuple[DemoDataset, DemoDataset, dict]:
    """Load the binary dataset and split it into (train, val, meta).

    Raises on any inconsistency between meta.json and the binary files, or if
    a recorded action is outside its recorded mask (data corruption).
    """
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    n = int(meta["count"])
    if n <= 0:
        raise ValueError(f"{data_dir}: meta.json count is {n}, nothing to load")

    obs = np.fromfile(data_dir / "obs.f32", dtype="<f4")
    actions = np.fromfile(data_dir / "actions.i32", dtype="<i4")
    masks = np.fromfile(data_dir / "masks.u8", dtype=np.uint8)

    if obs.size != n * FEATURE_SIZE:
        raise ValueError(f"obs.f32 has {obs.size} floats, expected {n * FEATURE_SIZE}")
    if actions.size != n:
        raise ValueError(f"actions.i32 has {actions.size} entries, expected {n}")
    if masks.size != n * MAX_ACTIONS:
        raise ValueError(f"masks.u8 has {masks.size} bytes, expected {n * MAX_ACTIONS}")

    obs = obs.reshape(n, FEATURE_SIZE).astype(np.float32, copy=False)
    actions = actions.astype(np.int64, copy=False)
    masks = masks.reshape(n, MAX_ACTIONS).astype(bool)

    if actions.min() < 0 or actions.max() >= MAX_ACTIONS:
        raise ValueError("actions.i32 contains out-of-range action indices")
    rows = np.arange(n)
    if not bool(masks[rows, actions].all()):
        bad = int((~masks[rows, actions]).sum())
        raise ValueError(f"{bad} recorded actions are outside their recorded mask")

    if shuffle:
        perm = np.random.default_rng(seed).permutation(n)
        obs, actions, masks = obs[perm], actions[perm], masks[perm]

    n_val = int(round(n * val_fraction)) if val_fraction > 0 else 0
    n_val = min(max(n_val, 0), n - 1) if n > 1 else 0

    def split(sl: slice) -> DemoDataset:
        return DemoDataset(
            obs=np.ascontiguousarray(obs[sl]),
            actions=np.ascontiguousarray(actions[sl]),
            masks=np.ascontiguousarray(masks[sl]),
            meta=meta,
        )

    val = split(slice(0, n_val))
    train = split(slice(n_val, n))
    return train, val, meta


# ─── v3 candidate-centric ragged dataset (monopdeal-demos-v3) ───────────────
# Files (docs/architecture-v3.md section 7), written by record.ts /
# record-dagger.ts --format v3:
#   ctx.f32        f32le, N*CTX_RAW
#   cards.f32      f32le, totalCards*CARD_RAW   card-off.i32  i32le, N+1
#   cands.f32      f32le, totalCands*CAND_RAW   cand-off.i32  i32le, N+1
#   cand-idx.i32   i32le, totalCands (primitive index per candidate)
#   actions.i32    i32le, N
#   meta.json      {format: 'monopdeal-demos-v3', count, cardRaw, ctxRaw, candRaw, ...}


@dataclass
class DemoDatasetV3:
    """A split of the v3 ragged demonstration dataset, padded to fixed shapes
    (same layout as WorkerEnv arch='v3' observations)."""

    obs: dict[str, np.ndarray]  # ctx (N,CTX_RAW), cards (N,MAX_CARDS,CARD_RAW),
                                # cardMask (N,MAX_CARDS), cands (N,MAX_CANDS,CAND_RAW),
                                # candMask (N,MAX_CANDS), candIdx (N,MAX_CANDS)
    actions: np.ndarray         # (N,) int64
    masks: np.ndarray           # (N, MAX_ACTIONS) bool, derived from candIdx
    meta: dict

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def chance_accuracy(self) -> float:
        """Expected accuracy of uniform sampling over each row's candidates."""
        if len(self) == 0:
            return 0.0
        counts = self.obs["candMask"].sum(axis=1)
        return float(np.mean(1.0 / np.maximum(counts, 1)))


def load_dataset_v3(
    data_dir: str | Path,
    val_fraction: float = 0.1,
    shuffle: bool = True,
    seed: int = 0,
) -> tuple[DemoDatasetV3, DemoDatasetV3, dict]:
    """Load the v3 ragged binary dataset and split it into (train, val, meta).

    Raises on any inconsistency between meta.json and the binary files, or if
    a recorded action is not among the row's candidates (data corruption).
    """
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    if meta.get("format") != "monopdeal-demos-v3":
        raise ValueError(f"{data_dir}: expected format 'monopdeal-demos-v3', got {meta.get('format')!r}")
    n = int(meta["count"])
    if n <= 0:
        raise ValueError(f"{data_dir}: meta.json count is {n}, nothing to load")
    if int(meta.get("cardRaw", CARD_RAW)) != CARD_RAW or int(meta.get("ctxRaw", CTX_RAW)) != CTX_RAW \
            or int(meta.get("candRaw", CAND_RAW)) != CAND_RAW:
        raise ValueError(f"{data_dir}: dimension mismatch vs this build "
                         f"(meta cardRaw/ctxRaw/candRaw = {meta.get('cardRaw')}/{meta.get('ctxRaw')}/{meta.get('candRaw')}, "
                         f"expected {CARD_RAW}/{CTX_RAW}/{CAND_RAW})")

    ctx = np.fromfile(data_dir / "ctx.f32", dtype="<f4")
    cards_flat = np.fromfile(data_dir / "cards.f32", dtype="<f4")
    card_off = np.fromfile(data_dir / "card-off.i32", dtype="<i4")
    cands_flat = np.fromfile(data_dir / "cands.f32", dtype="<f4")
    cand_off = np.fromfile(data_dir / "cand-off.i32", dtype="<i4")
    cand_idx_flat = np.fromfile(data_dir / "cand-idx.i32", dtype="<i4")
    actions = np.fromfile(data_dir / "actions.i32", dtype="<i4")

    if ctx.size != n * CTX_RAW:
        raise ValueError(f"ctx.f32 has {ctx.size} floats, expected {n * CTX_RAW}")
    if card_off.size != n + 1 or card_off[0] != 0:
        raise ValueError(f"card-off.i32 has {card_off.size} entries, expected {n + 1} starting at 0")
    if cand_off.size != n + 1 or cand_off[0] != 0:
        raise ValueError(f"cand-off.i32 has {cand_off.size} entries, expected {n + 1} starting at 0")
    total_cards = int(card_off[-1])
    total_cands = int(cand_off[-1])
    if cards_flat.size != total_cards * CARD_RAW:
        raise ValueError(f"cards.f32 has {cards_flat.size} floats, expected {total_cards * CARD_RAW}")
    if cands_flat.size != total_cands * CAND_RAW:
        raise ValueError(f"cands.f32 has {cands_flat.size} floats, expected {total_cands * CAND_RAW}")
    if cand_idx_flat.size != total_cands:
        raise ValueError(f"cand-idx.i32 has {cand_idx_flat.size} entries, expected {total_cands}")
    if actions.size != n:
        raise ValueError(f"actions.i32 has {actions.size} entries, expected {n}")
    if total_cards > n * MAX_CARDS or total_cands > n * MAX_CANDS:
        raise ValueError("ragged totals exceed per-row caps")
    card_counts = np.diff(card_off)
    cand_counts = np.diff(cand_off)
    if card_counts.max(initial=0) > MAX_CARDS or cand_counts.max(initial=0) > MAX_CANDS:
        raise ValueError("a row exceeds MAX_CARDS/MAX_CANDS")

    ctx = ctx.reshape(n, CTX_RAW).astype(np.float32, copy=False)
    actions = actions.astype(np.int64, copy=False)
    if actions.min() < 0 or actions.max() >= MAX_ACTIONS:
        raise ValueError("actions.i32 contains out-of-range action indices")
    if cand_idx_flat.min(initial=0) < 0 or cand_idx_flat.max(initial=0) >= MAX_ACTIONS:
        raise ValueError("cand-idx.i32 contains out-of-range action indices")

    # Pad the ragged matrices into fixed shapes.
    cards = np.zeros((n, MAX_CARDS, CARD_RAW), dtype=np.float32)
    card_mask = np.zeros((n, MAX_CARDS), dtype=bool)
    cands = np.zeros((n, MAX_CANDS, CAND_RAW), dtype=np.float32)
    cand_mask = np.zeros((n, MAX_CANDS), dtype=bool)
    cand_idx = np.zeros((n, MAX_CANDS), dtype=np.int64)
    cards_flat = cards_flat.reshape(total_cards, CARD_RAW)
    cands_flat = cands_flat.reshape(total_cands, CAND_RAW)
    for i in range(n):
        cs, ce = int(card_off[i]), int(card_off[i + 1])
        k = ce - cs
        if k:
            cards[i, :k] = cards_flat[cs:ce]
            card_mask[i, :k] = True
        ks, ke = int(cand_off[i]), int(cand_off[i + 1])
        m = ke - ks
        if m:
            cands[i, :m] = cands_flat[ks:ke]
            cand_mask[i, :m] = True
            cand_idx[i, :m] = cand_idx_flat[ks:ke]

    # Mask derived from candIdx (invariant: set(candIdx) == valid actions).
    masks = np.zeros((n, MAX_ACTIONS), dtype=bool)
    rows = np.repeat(np.arange(n), cand_counts)
    masks[rows, cand_idx_flat] = True
    if not bool(masks[np.arange(n), actions].all()):
        bad = int((~masks[np.arange(n), actions]).sum())
        raise ValueError(f"{bad} recorded actions are not among their row's candidates")

    obs = {
        "ctx": ctx,
        "cards": cards,
        "cardMask": card_mask,
        "cands": cands,
        "candMask": cand_mask,
        "candIdx": cand_idx,
    }

    if shuffle:
        perm = np.random.default_rng(seed).permutation(n)
        obs = {k: v[perm] for k, v in obs.items()}
        actions = actions[perm]
        masks = masks[perm]

    n_val = int(round(n * val_fraction)) if val_fraction > 0 else 0
    n_val = min(max(n_val, 0), n - 1) if n > 1 else 0

    def split(sl: slice) -> DemoDatasetV3:
        return DemoDatasetV3(
            obs={k: np.ascontiguousarray(v[sl]) for k, v in obs.items()},
            actions=np.ascontiguousarray(actions[sl]),
            masks=np.ascontiguousarray(masks[sl]),
            meta=meta,
        )

    val = split(slice(0, n_val))
    train = split(slice(n_val, n))
    return train, val, meta
