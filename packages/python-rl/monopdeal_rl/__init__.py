"""MonopDeal RL training stack — docs/rl-architecture.md sections 5-6.

Python (PyTorch PPO) <-> Node worker subprocess (stdio JSON-lines) <->
GameEngine / DecisionDriver / FeatureEncoder (single source of truth in TS).
"""

from monopdeal_rl.model import (
    FEATURE_SIZE, MAX_ACTIONS, TorchPolicy, TorchPolicyV3,
    CARD_RAW, CTX_RAW, CAND_RAW, MAX_CARDS, MAX_CANDS,
)
from monopdeal_rl.worker_env import WorkerEnv
from monopdeal_rl.ppo import PPO, PPOConfig, evaluate_policy
from monopdeal_rl.export_weights import export_weights, export_weights_v3
from monopdeal_rl.load_weights import load_v2_weights, load_v3_weights, load_weights
from monopdeal_rl.distill_data import load_dataset, load_dataset_v3

__all__ = [
    "TorchPolicy",
    "TorchPolicyV3",
    "FEATURE_SIZE",
    "MAX_ACTIONS",
    "CARD_RAW",
    "CTX_RAW",
    "CAND_RAW",
    "MAX_CARDS",
    "MAX_CANDS",
    "WorkerEnv",
    "PPO",
    "PPOConfig",
    "evaluate_policy",
    "export_weights",
    "export_weights_v3",
    "load_v2_weights",
    "load_v3_weights",
    "load_weights",
    "load_dataset",
    "load_dataset_v3",
]
