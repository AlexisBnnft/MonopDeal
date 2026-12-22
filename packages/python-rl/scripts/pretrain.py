#!/usr/bin/env python3
"""Supervised pretraining (behavior cloning) of TorchPolicy on recorded teacher
demonstrations, producing a warm-start init for PPO fine-tuning.

Reads the binary dataset written by packages/ai/src/distill/record.ts
(obs.f32 / actions.i32 / masks.u8 / meta.json), trains the `ln-resmlp-v1`
policy head with cross-entropy on masked logits (Adam, lr 3e-4 by default),
reports train/val accuracy against the chance level (uniform over each
decision's valid actions), and exports the weights in the `monopdeal-ppo-v2`
JSON format via monopdeal_rl/export_weights.py so the result loads directly
into packages/ai/src/infer/InferNetwork.ts.

The value head has no supervision signal in the demonstration dataset and is
left at its random init — PPO fine-tuning trains it.

CLI:
    packages/python-rl/.venv/bin/python packages/python-rl/scripts/pretrain.py \
        --data packages/ai/data/demos --epochs 3 \
        --out packages/ai/data/pretrained-init.json

Modules are loaded by file path (not via the monopdeal_rl package __init__)
so this script keeps working while the rest of the package is being rebuilt.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
RL_DIR = SCRIPT_DIR.parent                      # packages/python-rl
REPO_ROOT = RL_DIR.parent.parent                # MonopDeal repo root


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # required for @dataclass processing during exec
    spec.loader.exec_module(mod)
    return mod


_model_mod = _load_module("monopdeal_rl_model", RL_DIR / "monopdeal_rl" / "model.py")
_export_mod = _load_module("monopdeal_rl_export_weights", RL_DIR / "monopdeal_rl" / "export_weights.py")
_data_mod = _load_module("monopdeal_rl_distill_data", RL_DIR / "monopdeal_rl" / "distill_data.py")

TorchPolicy = _model_mod.TorchPolicy
TorchPolicyV3 = _model_mod.TorchPolicyV3
export_weights = _export_mod.export_weights
load_dataset = _data_mod.load_dataset
load_dataset_v3 = _data_mod.load_dataset_v3


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(REPO_ROOT / "packages/ai/data/demos"),
                   help="dataset directory written by record.ts")
    p.add_argument("--arch", choices=["v2", "v3"], default="v2",
                   help="policy architecture: v2 (flat 288-d) or v3 (candidate-centric, "
                        "requires a monopdeal-demos-v3 dataset recorded with --format v3)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--out", default=str(REPO_ROOT / "packages/ai/data/pretrained-init.json"),
                   help="output weights JSON (monopdeal-ppo-v2 or -v3 format depending on --arch)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-id", default="bc-pretrain",
                   help="checkpointId written into the exported JSON")
    return p.parse_args(argv)


def _batch_tensors(ds, idx, arch: str):
    """Slice a dataset split into model-ready tensors for one minibatch."""
    a = torch.from_numpy(ds.actions[idx])
    m = torch.from_numpy(ds.masks[idx])
    if arch == "v3":
        obs = {k: torch.from_numpy(v[idx]) for k, v in ds.obs.items()}
        return obs, m, a
    x = torch.from_numpy(ds.obs[idx])
    return x, m, a


@torch.no_grad()
def evaluate(model: torch.nn.Module, ds, batch_size: int, arch: str) -> tuple[float, float]:
    """Return (mean NLL loss, top-1 accuracy) over the dataset."""
    if len(ds) == 0:
        return float("nan"), float("nan")
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for start in range(0, len(ds), batch_size):
        idx = np.arange(start, min(start + batch_size, len(ds)))
        x, m, a = _batch_tensors(ds, idx, arch)
        logprobs, _ = model(x, m)
        loss = -logprobs.gather(1, a.unsqueeze(1)).mean()
        pred = logprobs.argmax(dim=1)
        total_loss += float(loss) * len(a)
        total_correct += int((pred == a).sum())
        total += len(a)
    return total_loss / total, total_correct / total


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print(f"[pretrain] loading dataset from {args.data} (arch {args.arch})")
    if args.arch == "v3":
        train, val, meta = load_dataset_v3(args.data, val_fraction=args.val_fraction, seed=args.seed)
    else:
        train, val, meta = load_dataset(args.data, val_fraction=args.val_fraction, seed=args.seed)
    print(f"[pretrain] N={meta['count']} decisions | train={len(train)} val={len(val)} | "
          f"games={meta.get('games')} teachers={meta.get('teachers')} "
          f"skipRate={meta.get('skipRate', 0):.4f}")
    print(f"[pretrain] chance accuracy: train~{train.chance_accuracy() * 100:.2f}% "
          f"val~{val.chance_accuracy() * 100:.2f}%")

    model = TorchPolicyV3() if args.arch == "v3" else TorchPolicy()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(train))
        epoch_loss, epoch_correct, epoch_n = 0.0, 0, 0
        for start in range(0, len(train), args.batch_size):
            idx = perm[start:start + args.batch_size]
            x, m, a = _batch_tensors(train, idx, args.arch)

            logprobs, _ = model(x, m)
            # Cross-entropy on masked logits: logprobs are log_softmax over
            # valid actions only (invalid logits are -1e9). For v3 the
            # scattered 128-d log-softmax is mathematically the softmax over
            # the row's candidates.
            loss = -logprobs.gather(1, a.unsqueeze(1)).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                pred = logprobs.argmax(dim=1)
            epoch_loss += float(loss.detach()) * len(idx)
            epoch_correct += int((pred == a).sum())
            epoch_n += len(idx)

        train_loss, train_acc = evaluate(model, train, args.batch_size, args.arch)
        val_loss, val_acc = evaluate(model, val, args.batch_size, args.arch)
        print(f"[pretrain] epoch {epoch}/{args.epochs} | "
              f"batch-loss {epoch_loss / max(epoch_n, 1):.4f} batch-acc {epoch_correct / max(epoch_n, 1) * 100:.2f}% | "
              f"train loss {train_loss:.4f} acc {train_acc * 100:.2f}% | "
              f"val loss {val_loss:.4f} acc {val_acc * 100:.2f}% "
              f"(chance {val.chance_accuracy() * 100:.2f}%) | {time.time() - t0:.1f}s")

    _, final_val_acc = evaluate(model, val, args.batch_size, args.arch)
    _, final_train_acc = evaluate(model, train, args.batch_size, args.arch)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_weights(
        model,
        out,
        checkpoint_id=args.checkpoint_id,
        extra_meta={
            "initFrom": "behavior-cloning",
            "bcArch": args.arch,
            "bcDataset": str(Path(args.data).resolve()),
            "bcDecisions": int(meta["count"]),
            "bcGames": int(meta.get("games", 0)),
            "bcTeachers": meta.get("teachers", {}),
            "bcEpochs": args.epochs,
            "bcFinalTrainAcc": final_train_acc,
            "bcFinalValAcc": final_val_acc,
            "bcValChanceAcc": val.chance_accuracy(),
            "note": "Supervised BC warm-start; value head untrained (PPO fine-tunes it).",
        },
    )
    print(f"[pretrain] exported -> {out}")
    print(f"[pretrain] final: train acc {final_train_acc * 100:.2f}% | "
          f"val acc {final_val_acc * 100:.2f}% vs chance {val.chance_accuracy() * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
