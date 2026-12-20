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

FEATURE_SIZE = 288
MAX_ACTIONS = 128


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
