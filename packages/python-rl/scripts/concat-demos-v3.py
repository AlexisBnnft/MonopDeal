#!/usr/bin/env python3
"""Concatenate monopdeal-demos-v3 (ragged) datasets into one.

Unlike the v1 format (fixed-size rows, plain `cat` — see scripts/dagger-cycle.sh),
the v3 ragged files carry per-row offsets (card-off.i32 / cand-off.i32) that must
be re-based when datasets are merged. This utility reads several dataset
directories and writes one merged dataset with correct cumulative offsets.

Usage:
    packages/python-rl/.venv/bin/python packages/python-rl/scripts/concat-demos-v3.py \
        OUT_DIR IN_DIR [IN_DIR ...]

Example (DAgger round 1):
    ... concat-demos-v3.py packages/ai/data/demos-v3-combined-r1 \
        packages/ai/data/demos-v3 packages/ai/data/demos-v3-dagger-r1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from monopdeal_rl.model import CARD_RAW, CTX_RAW, CAND_RAW, MAX_ACTIONS  # noqa: E402

FILES = ("ctx.f32", "cards.f32", "card-off.i32", "cands.f32", "cand-off.i32",
         "cand-idx.i32", "actions.i32")


def load_part(directory: Path) -> dict:
    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("format") != "monopdeal-demos-v3":
        raise ValueError(f"{directory}: not a monopdeal-demos-v3 dataset ({meta.get('format')!r})")
    n = int(meta["count"])
    part = {"meta": meta, "n": n}
    part["ctx"] = np.fromfile(directory / "ctx.f32", dtype="<f4")
    part["cards"] = np.fromfile(directory / "cards.f32", dtype="<f4")
    part["card_off"] = np.fromfile(directory / "card-off.i32", dtype="<i4")
    part["cands"] = np.fromfile(directory / "cands.f32", dtype="<f4")
    part["cand_off"] = np.fromfile(directory / "cand-off.i32", dtype="<i4")
    part["cand_idx"] = np.fromfile(directory / "cand-idx.i32", dtype="<i4")
    part["actions"] = np.fromfile(directory / "actions.i32", dtype="<i4")
    # Validate internal consistency before merging.
    if part["ctx"].size != n * CTX_RAW:
        raise ValueError(f"{directory}: ctx.f32 size mismatch")
    if part["card_off"].size != n + 1 or part["card_off"][0] != 0:
        raise ValueError(f"{directory}: card-off.i32 malformed")
    if part["cand_off"].size != n + 1 or part["cand_off"][0] != 0:
        raise ValueError(f"{directory}: cand-off.i32 malformed")
    if part["cards"].size != int(part["card_off"][-1]) * CARD_RAW:
        raise ValueError(f"{directory}: cards.f32 size mismatch vs offsets")
    if part["cands"].size != int(part["cand_off"][-1]) * CAND_RAW:
        raise ValueError(f"{directory}: cands.f32 size mismatch vs offsets")
    if part["cand_idx"].size != int(part["cand_off"][-1]):
        raise ValueError(f"{directory}: cand-idx.i32 size mismatch vs offsets")
    if part["actions"].size != n:
        raise ValueError(f"{directory}: actions.i32 size mismatch")
    return part


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    out_dir = Path(argv[1])
    in_dirs = [Path(a) for a in argv[2:]]
    parts = [load_part(d) for d in in_dirs]

    total_n = sum(p["n"] for p in parts)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Concatenate payloads; re-base offsets cumulatively.
    ctx_all = np.concatenate([p["ctx"] for p in parts])
    cards_all = np.concatenate([p["cards"] for p in parts])
    cands_all = np.concatenate([p["cands"] for p in parts])
    cand_idx_all = np.concatenate([p["cand_idx"] for p in parts])
    actions_all = np.concatenate([p["actions"] for p in parts])

    card_off_all = np.zeros(total_n + 1, dtype="<i4")
    cand_off_all = np.zeros(total_n + 1, dtype="<i4")
    row = 0
    card_base = 0
    cand_base = 0
    for p in parts:
        n = p["n"]
        # Offsets within this part, shifted by the running bases; drop the
        # leading 0 (it duplicates the previous part's final offset).
        card_off_all[row + 1: row + n + 1] = p["card_off"][1:] + card_base
        cand_off_all[row + 1: row + n + 1] = p["cand_off"][1:] + cand_base
        row += n
        card_base += int(p["card_off"][-1])
        cand_base += int(p["cand_off"][-1])

    ctx_all.astype("<f4").tofile(out_dir / "ctx.f32")
    cards_all.astype("<f4").tofile(out_dir / "cards.f32")
    card_off_all.tofile(out_dir / "card-off.i32")
    cands_all.astype("<f4").tofile(out_dir / "cands.f32")
    cand_off_all.tofile(out_dir / "cand-off.i32")
    cand_idx_all.astype("<i4").tofile(out_dir / "cand-idx.i32")
    actions_all.astype("<i4").tofile(out_dir / "actions.i32")

    metas = [p["meta"] for p in parts]
    merged = {
        "format": "monopdeal-demos-v3",
        "createdAt": metas[0].get("createdAt"),
        "command": f"concat-demos-v3.py {' '.join(str(d) for d in in_dirs)}",
        "count": total_n,
        "cardRaw": CARD_RAW,
        "ctxRaw": CTX_RAW,
        "candRaw": CAND_RAW,
        "maxActions": MAX_ACTIONS,
        "files": metas[0].get("files", {}),
        "games": sum(int(m.get("games", 0)) for m in metas),
        "playerCounts": {
            k: sum(int(m.get("playerCounts", {}).get(k, 0)) for m in metas)
            for k in ("2", "3", "4")
        },
        "teachers": {
            k: sum(int(m.get("teachers", {}).get(k, m.get("labeled", 0) if k == "heuristic" else 0)) for m in metas)
            for k in {kk for m in metas for kk in m.get("teachers", {})} | {"heuristic"}
        },
        "sources": [str(d) for d in in_dirs],
        "daggerLabeled": sum(int(m.get("labeled", 0)) for m in metas),
    }
    (out_dir / "meta.json").write_text(json.dumps(merged, indent=2))
    print(f"merged {len(parts)} datasets -> {out_dir}")
    print(f"  count={total_n} games={merged['games']} daggerLabeled={merged['daggerLabeled']}")
    print(f"  cards={card_base} cands={cand_base}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
