"""MonopDeal RL training stack — docs/rl-architecture.md sections 5-6.

Python (PyTorch PPO) <-> Node worker subprocess (stdio JSON-lines) <->
GameEngine / DecisionDriver / FeatureEncoder (single source of truth in TS).
"""

from monopdeal_rl.model import FEATURE_SIZE, MAX_ACTIONS, TorchPolicy
from monopdeal_rl.worker_env import WorkerEnv
from monopdeal_rl.ppo import PPO, PPOConfig, evaluate_policy
from monopdeal_rl.export_weights import export_weights
from monopdeal_rl.load_weights import load_v2_weights

__all__ = [
    "TorchPolicy",
    "FEATURE_SIZE",
    "MAX_ACTIONS",
    "WorkerEnv",
    "PPO",
    "PPOConfig",
    "evaluate_policy",
    "export_weights",
    "load_v2_weights",
]
