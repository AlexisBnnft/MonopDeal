#!/usr/bin/env python3
"""Tests for the v3 candidate-centric stack (docs/architecture-v3.md).

Run: packages/python-rl/.venv/bin/python packages/python-rl/scripts/test_v3.py

Covers (no worker subprocess needed — the stdio v3 protocol is exercised
end-to-end by smoke_test.py once the worker bundle is rebuilt):
- TorchPolicyV3 forward: shapes, masked softmax, candidate scatter;
- export_weights_v3 -> load_v3_weights roundtrip (identical outputs);
- load_weights format dispatch and model/format mismatch errors;
- load_dataset_v3 on a synthetic monopdeal-demos-v3 dataset (padding,
  mask derivation from candIdx, action validation, chance accuracy);
- pretrain.py --arch v3 end-to-end on the synthetic dataset (subprocess);
- PPO.update on a synthetic v3 batch (obs dict abstraction).
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PYTHON_RL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PYTHON_RL_DIR))

from monopdeal_rl import (  # noqa: E402
    TorchPolicy, TorchPolicyV3, PPO, PPOConfig,
    export_weights, load_weights, load_v3_weights,
    load_dataset_v3,
)
from monopdeal_rl.model import (  # noqa: E402
    CARD_RAW, CTX_RAW, CAND_RAW, MAX_ACTIONS, MAX_CARDS, MAX_CANDS,
)
from monopdeal_rl.ppo import _stack_obs, _index_obs, _obs_batch_size  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        FAILURES.append(name)


def make_obs(b: int, n_cards: int, n_cands: int, cand_idx: list[int], seed: int = 0) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = {
        "ctx": rng.standard_normal((b, CTX_RAW)).astype(np.float32),
        "cards": np.zeros((b, MAX_CARDS, CARD_RAW), dtype=np.float32),
        "cardMask": np.zeros((b, MAX_CARDS), dtype=bool),
        "cands": np.zeros((b, MAX_CANDS, CAND_RAW), dtype=np.float32),
        "candMask": np.zeros((b, MAX_CANDS), dtype=bool),
        "candIdx": np.zeros((b, MAX_CANDS), dtype=np.int64),
    }
    obs["cards"][:, :n_cards] = rng.standard_normal((b, n_cards, CARD_RAW)).astype(np.float32)
    obs["cardMask"][:, :n_cards] = True
    obs["cands"][:, :n_cands] = rng.standard_normal((b, n_cands, CAND_RAW)).astype(np.float32)
    obs["candMask"][:, :n_cands] = True
    obs["candIdx"][:, :n_cands] = np.asarray(cand_idx, dtype=np.int64)
    mask = np.zeros((b, MAX_ACTIONS), dtype=bool)
    mask[:, cand_idx] = True
    return obs, mask


def to_tensors(obs: dict, mask: np.ndarray) -> tuple[dict, torch.Tensor]:
    t_obs = {k: torch.from_numpy(v) for k, v in obs.items()}
    return t_obs, torch.from_numpy(mask)


def test_forward() -> None:
    torch.manual_seed(0)
    model = TorchPolicyV3()
    model.eval()
    obs, mask = make_obs(3, 6, 4, [0, 5, 32, 79], seed=1)
    t_obs, t_mask = to_tensors(obs, mask)
    with torch.no_grad():
        logprobs, value = model(t_obs, t_mask)
    check("forward logprobs shape", tuple(logprobs.shape) == (3, MAX_ACTIONS))
    check("forward value shape", tuple(value.shape) == (3,))
    probs = logprobs.exp()
    for i in range(3):
        check(f"row {i} probs sum to 1 over valid",
              abs(float(probs[i][t_mask[i]].sum()) - 1.0) < 1e-5)
        check(f"row {i} probs zero on invalid",
              float(probs[i][~t_mask[i]].max()) == 0.0)

    # Scatter: permuting candidate order must not change the output.
    obs2, mask2 = make_obs(3, 6, 4, [0, 5, 32, 79], seed=1)
    perm = [2, 0, 3, 1]
    obs2["cands"][:, :4] = obs2["cands"][:, perm]
    obs2["candIdx"][:, :4] = obs2["candIdx"][:, perm]
    t_obs2, t_mask2 = to_tensors(obs2, mask2)
    with torch.no_grad():
        logprobs2, value2 = model(t_obs2, t_mask2)
    check("candidate order permutation invariance",
          float((logprobs - logprobs2).abs().max()) < 1e-5
          and float((value - value2).abs().max()) < 1e-5)

    # Padding invariance: extra padded cards/candidates change nothing.
    obs3, mask3 = make_obs(3, 6, 4, [0, 5, 32, 79], seed=1)
    obs3["cards"][:, 6:10] = 99.0  # padded region must be ignored via cardMask
    obs3["cands"][:, 4:9] = 99.0
    obs3["candIdx"][:, 4:9] = 0
    t_obs3, t_mask3 = to_tensors(obs3, mask3)
    with torch.no_grad():
        logprobs3, value3 = model(t_obs3, t_mask3)
    check("padding invariance",
          float((logprobs - logprobs3).abs().max()) < 1e-5
          and float((value - value3).abs().max()) < 1e-5)


def test_export_load_roundtrip() -> None:
    torch.manual_seed(123)
    model = TorchPolicyV3()
    model.eval()
    obs, mask = make_obs(2, 5, 3, [1, 48, 63], seed=2)
    t_obs, t_mask = to_tensors(obs, mask)
    with torch.no_grad():
        ref_logprobs, ref_value = model(t_obs, t_mask)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.json"
        doc = export_weights(model, path, checkpoint_id="test-v3")
        check("export format tag", doc["format"] == "monopdeal-ppo-v3")
        check("export arch tag", doc["arch"] == "cand-centric-v1")
        check("export dims", doc["cardRaw"] == CARD_RAW and doc["ctxRaw"] == CTX_RAW
              and doc["candRaw"] == CAND_RAW and doc["maxActions"] == MAX_ACTIONS)

        fresh = TorchPolicyV3()
        meta = load_v3_weights(fresh, path)
        check("load meta format", meta["format"] == "monopdeal-ppo-v3")
        fresh.eval()
        with torch.no_grad():
            new_logprobs, new_value = fresh(t_obs, t_mask)
        check("roundtrip logprobs identical",
              float((ref_logprobs - new_logprobs).abs().max()) < 1e-6)
        check("roundtrip value identical",
              float((ref_value - new_value).abs().max()) < 1e-6)

        # Dispatch: v3 doc into v2 model must fail, v2 doc into v3 model must fail.
        try:
            load_weights(TorchPolicy(), path)
            check("v3 doc into v2 model rejected", False)
        except ValueError:
            check("v3 doc into v2 model rejected", True)
        try:
            load_weights(fresh, path)  # ok: v3 into v3
            check("v3 doc into v3 model accepted", True)
        except ValueError:
            check("v3 doc into v3 model accepted", False)

        # A v2 doc into a v3 model must fail.
        v2_model = TorchPolicy()
        v2_path = Path(tmp) / "w2.json"
        export_weights(v2_model, v2_path)
        try:
            load_weights(TorchPolicyV3(), v2_path)
            check("v2 doc into v3 model rejected", False)
        except ValueError:
            check("v2 doc into v3 model rejected", True)


def write_synthetic_v3_dataset(directory: Path, n: int = 64, seed: int = 5) -> None:
    """Write a minimal monopdeal-demos-v3 dataset (binary files + meta.json)."""
    rng = np.random.default_rng(seed)
    ctx_rows = []
    cards_rows = []
    cands_rows = []
    cand_idx_rows = []
    actions = []
    card_off = [0]
    cand_off = [0]
    for i in range(n):
        n_cards = int(rng.integers(1, 8))
        n_cands = int(rng.integers(1, 6))
        ctx_rows.append(rng.standard_normal(CTX_RAW).astype(np.float32))
        cards_rows.append(rng.standard_normal(n_cards * CARD_RAW).astype(np.float32))
        cands_rows.append(rng.standard_normal(n_cands * CAND_RAW).astype(np.float32))
        idx = rng.choice(MAX_ACTIONS, size=n_cands, replace=False).astype(np.int32)
        cand_idx_rows.append(idx)
        actions.append(int(idx[rng.integers(0, n_cands)]))
        card_off.append(card_off[-1] + n_cards)
        cand_off.append(cand_off[-1] + n_cands)

    directory.mkdir(parents=True, exist_ok=True)
    np.asarray(ctx_rows, dtype="<f4").tofile(directory / "ctx.f32")
    np.concatenate(cards_rows).astype("<f4").tofile(directory / "cards.f32")
    np.asarray(card_off, dtype="<i4").tofile(directory / "card-off.i32")
    np.concatenate(cands_rows).astype("<f4").tofile(directory / "cands.f32")
    np.asarray(cand_off, dtype="<i4").tofile(directory / "cand-off.i32")
    np.concatenate(cand_idx_rows).astype("<i4").tofile(directory / "cand-idx.i32")
    np.asarray(actions, dtype="<i4").tofile(directory / "actions.i32")
    meta = {
        "format": "monopdeal-demos-v3",
        "count": n,
        "cardRaw": CARD_RAW,
        "ctxRaw": CTX_RAW,
        "candRaw": CAND_RAW,
        "maxActions": MAX_ACTIONS,
        "games": 4,
        "teachers": {"heuristic": n},
    }
    (directory / "meta.json").write_text(json.dumps(meta))


def test_distill_data_v3() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "demos"
        write_synthetic_v3_dataset(data_dir, n=64)
        train, val, meta = load_dataset_v3(data_dir, val_fraction=0.25, seed=0)
        check("v3 dataset split sizes", len(train) == 48 and len(val) == 16,
              f"train={len(train)} val={len(val)}")
        check("v3 dataset meta format", meta["format"] == "monopdeal-demos-v3")
        obs = train.obs
        check("v3 ctx shape", obs["ctx"].shape == (48, CTX_RAW))
        check("v3 cards shape", obs["cards"].shape == (48, MAX_CARDS, CARD_RAW))
        check("v3 cands shape", obs["cands"].shape == (48, MAX_CANDS, CAND_RAW))
        check("v3 masks shape", train.masks.shape == (48, MAX_ACTIONS))
        # Mask derived from candIdx: every action must be inside its mask.
        rows = np.arange(len(train))
        check("v3 actions inside derived masks",
              bool(train.masks[rows, train.actions].all()))
        # candMask counts match mask counts per row.
        check("v3 candMask == mask count",
              bool((obs["candMask"].sum(axis=1) == train.masks.sum(axis=1)).all()))
        check("v3 chance accuracy in (0,1]",
              0.0 < train.chance_accuracy() <= 1.0)

        # Corruption detection: an action outside the row's candidates.
        bad_dir = Path(tmp) / "bad"
        write_synthetic_v3_dataset(bad_dir, n=8)
        actions = np.fromfile(bad_dir / "actions.i32", dtype="<i4")
        actions[0] = (actions[0] + 1) % MAX_ACTIONS
        # Ensure the corrupted action is really outside row 0's candidates.
        cand_idx = np.fromfile(bad_dir / "cand-idx.i32", dtype="<i4")
        cand_off = np.fromfile(bad_dir / "cand-off.i32", dtype="<i4")
        row0 = set(int(x) for x in cand_idx[cand_off[0]:cand_off[1]])
        if actions[0] in row0:
            actions[0] = (actions[0] + 7) % MAX_ACTIONS
            while actions[0] in row0:
                actions[0] = (actions[0] + 1) % MAX_ACTIONS
        actions.astype("<i4").tofile(bad_dir / "actions.i32")
        try:
            load_dataset_v3(bad_dir)
            check("v3 loader rejects action outside candidates", False)
        except ValueError:
            check("v3 loader rejects action outside candidates", True)


def test_pretrain_v3_subprocess() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "demos"
        out_path = Path(tmp) / "init.json"
        write_synthetic_v3_dataset(data_dir, n=64)
        proc = subprocess.run(
            [
                str(PYTHON_RL_DIR / ".venv" / "bin" / "python"),
                str(PYTHON_RL_DIR / "scripts" / "pretrain.py"),
                "--data", str(data_dir),
                "--arch", "v3",
                "--epochs", "1",
                "--batch-size", "16",
                "--out", str(out_path),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        check("pretrain v3 exits 0", proc.returncode == 0,
              (proc.stdout + proc.stderr).strip().splitlines()[-1] if (proc.stdout or proc.stderr) else "")
        if proc.returncode == 0 and out_path.is_file():
            doc = json.loads(out_path.read_text())
            check("pretrain v3 exports v3 format", doc.get("format") == "monopdeal-ppo-v3")
            check("pretrain v3 extra meta arch", doc.get("bcArch") == "v3")
            # The exported init must load into a fresh TorchPolicyV3.
            try:
                load_weights(TorchPolicyV3(), out_path)
                check("pretrain v3 init loads", True)
            except Exception as e:
                check("pretrain v3 init loads", False, str(e))
        else:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])


def test_ppo_update_v3() -> None:
    torch.manual_seed(0)
    policy = TorchPolicyV3()
    ppo = PPO(envs=[object()], policy=policy, config=PPOConfig(epochs=2, minibatch_size=8))

    n = 16
    obs_list = []
    mask_list = []
    for i in range(n):
        obs, mask = make_obs(1, 4, 3, [0, 16, 48], seed=100 + i)
        obs_list.append({k: v[0] for k, v in obs.items()})
        mask_list.append(mask[0])
    batch_obs = _stack_obs(obs_list, ppo.device)
    check("_stack_obs dict batch size", _obs_batch_size(batch_obs) == n)
    mb = _index_obs(batch_obs, torch.arange(4))
    check("_index_obs dict minibatch", _obs_batch_size(mb) == 4)

    actions = torch.randint(0, MAX_ACTIONS, (n,))
    # Keep actions inside each row's mask (rows all share [0,16,48]).
    actions = torch.tensor([0, 16, 48] * (n // 3) + [0] * (n % 3))
    masks = torch.from_numpy(np.stack(mask_list))
    with torch.no_grad():
        logprobs, values = policy(batch_obs, masks)
        old_logprobs = logprobs.gather(1, actions.unsqueeze(1)).squeeze(1)
    batch = {
        "obs": batch_obs,
        "masks": masks,
        "actions": actions,
        "old_logprobs": old_logprobs,
        "advantages": torch.randn(n),
        "returns": torch.randn(n),
    }
    before = [p.detach().clone() for p in policy.parameters()]
    stats = ppo.update(batch, entropy_coeff=0.01)
    after = list(policy.parameters())
    changed = any(float((b - a).abs().max()) > 0 for b, a in zip(before, after))
    check("ppo update v3 finite losses",
          all(np.isfinite(stats[k]) for k in ("policy_loss", "value_loss", "loss")))
    check("ppo update v3 changes params", changed)
    check("ppo update v3 minibatch count", stats["minibatch_updates"] == 4)


def main() -> int:
    test_forward()
    test_export_load_roundtrip()
    test_distill_data_v3()
    test_pretrain_v3_subprocess()
    test_ppo_update_v3()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("ALL V3 PYTHON TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
