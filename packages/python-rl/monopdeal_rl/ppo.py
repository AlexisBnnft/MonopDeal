"""Hand-rolled PPO with PyTorch autograd (NO SB3) — spec section 6.

Rollout collection from one or more WorkerEnv instances (parallel threads),
GAE (gamma 1.0 episodic, lambda 0.95), advantage normalization, 4 minibatch epochs,
clipped surrogate (eps 0.2), value coeff 0.5, entropy coeff schedule
0.05 -> 0.035 over training, grad norm clip 0.5, Adam lr 3e-4 (configurable).
Masked categorical sampling via env.action_masks(). Policy is TorchPolicy
from model.py (section 4 architecture, shared with export_weights.py).

Hand-rolled rather than SB3 so the architecture matches section 4 exactly.
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from monopdeal_rl.model import TorchPolicy, TorchPolicyV3

# env_index -> options dict for env.reset() (e.g. freshly sampled opponents).
ResetOptionsFn = Callable[[int], dict | None]


# ─── Observation abstraction (v2 flat array / v3 candidate-centric dict) ────
# v2 obs: np.ndarray (FEATURE_SIZE,). v3 obs: dict of fixed-shape padded
# arrays (docs/architecture-v3.md section 6). The helpers below let the PPO
# rollout/update code stay architecture-agnostic; the policy forward itself
# dispatches on the model class (TorchPolicy vs TorchPolicyV3).

def _obs_to_batch(obs, device) -> Any:
    """One env observation -> batched tensors (batch dim 0 inserted)."""
    if isinstance(obs, dict):
        return {
            k: torch.as_tensor(np.asarray(v), device=device).unsqueeze(0)
            for k, v in obs.items()
        }
    return torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)


def _stack_obs(obs_list: list, device) -> Any:
    """List of per-step observations -> batched tensors."""
    first = obs_list[0]
    if isinstance(first, dict):
        return {
            k: torch.from_numpy(np.stack([o[k] for o in obs_list])).to(device)
            for k in first
        }
    return torch.from_numpy(np.stack(obs_list)).to(device)


def _index_obs(batch, idx) -> Any:
    if isinstance(batch, dict):
        return {k: v[idx] for k, v in batch.items()}
    return batch[idx]


def _obs_batch_size(batch) -> int:
    if isinstance(batch, dict):
        return int(next(iter(batch.values())).shape[0])
    return int(batch.shape[0])


@dataclass
class PPOConfig:
    # gamma=1.0 (undiscounted episodic return). With gamma=0.99, terminal
    # losses in long episodes are discounted away (0.99^3000 ~ 1e-13), so
    # stalling to the iteration cap costs ~0 in discounted return while losing
    # immediately costs -3: the policy rationally learns to stall forever.
    # This explained every stall-divergence of the campaign (v1 farm, scale
    # runs, scale-4 at trunc=0.78). Episodic task -> gamma must be 1.0.
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coeff: float = 0.5
    entropy_coeff_start: float = 0.05
    entropy_coeff_end: float = 0.035
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 256
    rollout_steps_per_env: int = 512
    seed: int = 0


def _summarize_episodes(episode_stats: list[dict]) -> dict:
    if not episode_stats:
        return {"episodes": 0, "mean_reward": 0.0, "win_rate": 0.0, "mean_length": 0.0}
    wins = sum(1 for e in episode_stats if e["win"])
    return {
        "episodes": len(episode_stats),
        "mean_reward": float(np.mean([e["reward"] for e in episode_stats])),
        "win_rate": wins / len(episode_stats),
        "mean_length": float(np.mean([e["length"] for e in episode_stats])),
    }


class PPO:
    def __init__(
        self,
        envs,
        policy: TorchPolicy | TorchPolicyV3 | None = None,
        config: PPOConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.envs = list(envs) if isinstance(envs, (list, tuple)) else [envs]
        if not self.envs:
            raise ValueError("PPO needs at least one env")
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        torch.manual_seed(self.config.seed)
        self.policy = (policy or TorchPolicy()).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.config.lr)
        self.num_steps = 0  # total env steps collected (persisted in checkpoints)
        self.total_timesteps = 0  # set by learn(); drives the entropy schedule
        self._needs_reset = [True] * len(self.envs)
        self._cur_obs: list[Any] = [None] * len(self.envs)
        # Episode reward/length accumulators persist across rollout boundaries
        # so episodes spanning multiple collect_rollout() calls are counted whole.
        self._cur_ep_reward = [0.0] * len(self.envs)
        self._cur_ep_len = [0] * len(self.envs)

    # ─── rollout collection ────────────────────────────────────────────────

    @torch.no_grad()
    def _value_of(self, obs: Any, mask: np.ndarray) -> float:
        obs_t = _obs_to_batch(obs, self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        _, value = self.policy(obs_t, mask_t)
        return float(value.squeeze(0).item())

    def _reset_env(self, env_idx: int, reset_options_fn: ResetOptionsFn | None, episode_stats: list[dict]) -> None:
        """Reset env; absorb rare done-on-reset responses as zero-length episodes."""
        env = self.envs[env_idx]
        for _ in range(10):
            options = reset_options_fn(env_idx) if reset_options_fn is not None else None
            obs, info = env.reset(seed=None, options=options)
            if not env.last_done:
                self._cur_obs[env_idx] = obs
                self._needs_reset[env_idx] = False
                self._cur_ep_reward[env_idx] = 0.0
                self._cur_ep_len[env_idx] = 0
                return
            episode_stats.append({"reward": 0.0, "length": 0, "win": bool(info.get("winner"))})
        raise RuntimeError(f"env {env_idx}: worker returned done on reset 10x in a row")

    def _collect_one_env(self, env_idx: int, T: int, reset_options_fn: ResetOptionsFn | None) -> dict:
        """Collect T steps from one env. Runs in a worker thread so the worker
        subprocesses compute in parallel: python blocks on pipe reads during
        env.step(), which releases the GIL. Returns per-env arrays + stats."""
        with torch.no_grad():
            cfg = self.config
            env = self.envs[env_idx]
            episode_stats: list[dict] = []
            if self._needs_reset[env_idx]:
                self._reset_env(env_idx, reset_options_fn, episode_stats)

            obs_buf: list[Any] = []
            mask_buf: list[np.ndarray] = []
            act_buf: list[int] = []
            logp_buf: list[float] = []
            val_buf: list[float] = []
            rew_buf: list[float] = []
            done_buf: list[bool] = []

            for _ in range(T):
                obs = self._cur_obs[env_idx]
                assert obs is not None
                mask = env.action_masks()
                obs_t = _obs_to_batch(obs, self.device)
                mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
                logprobs, value = self.policy(obs_t, mask_t)
                dist = Categorical(logits=logprobs)  # masked categorical sampling
                action = dist.sample()
                logprob = dist.log_prob(action)

                next_obs, reward, terminated, truncated, info = env.step(int(action.item()))
                done = terminated or truncated

                obs_buf.append(obs)
                mask_buf.append(mask)
                act_buf.append(int(action.item()))
                logp_buf.append(float(logprob.item()))
                val_buf.append(float(value.squeeze(0).item()))
                rew_buf.append(float(reward))
                done_buf.append(done)
                self._cur_obs[env_idx] = next_obs
                self._cur_ep_reward[env_idx] += float(reward)
                self._cur_ep_len[env_idx] += 1

                if done:
                    episode_stats.append(
                        {
                            "reward": self._cur_ep_reward[env_idx],
                            "length": self._cur_ep_len[env_idx],
                            "win": bool(info.get("winner")),
                        }
                    )
                    self._needs_reset[env_idx] = True
                    self._reset_env(env_idx, reset_options_fn, episode_stats)

            # Bootstrap value for GAE: 0 if the segment ended on a terminal
            # step, else V(last observation) under the current mask.
            if done_buf and done_buf[-1]:
                next_value = 0.0
            else:
                last_obs = self._cur_obs[env_idx]
                assert last_obs is not None
                next_value = self._value_of(last_obs, env.action_masks())

            adv = np.zeros(T, dtype=np.float32)
            lastgaelam = 0.0
            for t in reversed(range(T)):
                nextnonterminal = 1.0 - float(done_buf[t])
                nextvalues = next_value if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * nextvalues * nextnonterminal - val_buf[t]
                lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                adv[t] = lastgaelam
            ret = adv + np.asarray(val_buf, dtype=np.float32)

            return {
                "obs_list": obs_buf,
                "masks": np.asarray(mask_buf, dtype=bool),
                "actions": np.asarray(act_buf, dtype=np.int64),
                "logps": np.asarray(logp_buf, dtype=np.float32),
                "adv": adv,
                "ret": ret,
                "episode_stats": episode_stats,
            }

    @torch.no_grad()
    def collect_rollout(self, reset_options_fn: ResetOptionsFn | None = None) -> tuple[dict, dict]:
        """Collect rollout_steps_per_env steps from each env IN PARALLEL
        (one thread per env; the worker subprocesses compute concurrently
        while python blocks on pipe reads, which releases the GIL).

        Returns (batch_of_tensors, rollout_stats).
        """
        T = self.config.rollout_steps_per_env
        n_envs = len(self.envs)
        if n_envs > 1:
            with ThreadPoolExecutor(max_workers=n_envs) as pool:
                results = list(pool.map(lambda i: self._collect_one_env(i, T, reset_options_fn), range(n_envs)))
        else:
            results = [self._collect_one_env(0, T, reset_options_fn)]

        episode_stats = [e for r in results for e in r["episode_stats"]]
        all_obs = [o for r in results for o in r["obs_list"]]
        mask_all = [r["masks"] for r in results]
        act_all = [r["actions"] for r in results]
        logp_all = [r["logps"] for r in results]
        adv_all = [r["adv"] for r in results]
        ret_all = [r["ret"] for r in results]

        batch = {
            "obs": _stack_obs(all_obs, self.device),
            "masks": torch.from_numpy(np.concatenate(mask_all)).to(self.device),
            "actions": torch.from_numpy(np.concatenate(act_all)).to(self.device),
            "old_logprobs": torch.from_numpy(np.concatenate(logp_all)).to(self.device),
            "advantages": torch.from_numpy(np.concatenate(adv_all)).to(self.device),
            "returns": torch.from_numpy(np.concatenate(ret_all)).to(self.device),
        }
        return batch, _summarize_episodes(episode_stats)

    # ─── update ────────────────────────────────────────────────────────────

    def update(self, batch: dict, entropy_coeff: float) -> dict:
        cfg = self.config
        obs, masks = batch["obs"], batch["masks"]
        actions, old_logprobs = batch["actions"], batch["old_logprobs"]
        returns = batch["returns"]
        adv = batch["advantages"]
        n = _obs_batch_size(obs)

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # advantage normalization

        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "loss": 0.0}
        count = 0
        epoch_value_losses: list[float] = []
        epoch_losses: list[float] = []
        self.policy.train()
        for _ in range(cfg.epochs):
            idx = torch.randperm(n, device=self.device)
            epoch_vl = 0.0
            epoch_loss = 0.0
            epoch_count = 0
            for start in range(0, n, cfg.minibatch_size):
                mb = idx[start : start + cfg.minibatch_size]
                logprobs, values = self.policy(_index_obs(obs, mb), masks[mb])
                dist = Categorical(logits=logprobs)
                new_logprobs = dist.log_prob(actions[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logprobs - old_logprobs[mb])
                surr1 = ratio * adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, returns[mb])
                loss = policy_loss + cfg.value_coeff * value_loss - entropy_coeff * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                totals["policy_loss"] += float(policy_loss.item())
                totals["value_loss"] += float(value_loss.item())
                totals["entropy"] += float(entropy.item())
                totals["loss"] += float(loss.item())
                count += 1
                epoch_vl += float(value_loss.item())
                epoch_loss += float(loss.item())
                epoch_count += 1
            epoch_value_losses.append(epoch_vl / max(1, epoch_count))
            epoch_losses.append(epoch_loss / max(1, epoch_count))

        stats = {k: v / max(1, count) for k, v in totals.items()}
        stats["minibatch_updates"] = count
        # Per-epoch means on the same fixed batch: the optimizer must reduce
        # the objective across epochs (used by the smoke test).
        stats["value_loss_first_epoch"] = epoch_value_losses[0]
        stats["value_loss_last_epoch"] = epoch_value_losses[-1]
        stats["loss_first_epoch"] = epoch_losses[0]
        stats["loss_last_epoch"] = epoch_losses[-1]
        return stats

    # ─── training loop ─────────────────────────────────────────────────────

    def learn(
        self,
        total_timesteps: int,
        reset_options_fn: ResetOptionsFn | None = None,
        on_rollout: Callable[["PPO", dict], None] | None = None,
    ) -> list[dict]:
        """Run collect+update cycles until num_steps >= total_timesteps.

        Entropy coeff anneals linearly from entropy_coeff_start to
        entropy_coeff_end over the course of training. Returns per-rollout
        stat records.
        """
        self.total_timesteps = total_timesteps
        cfg = self.config
        history: list[dict] = []
        while self.num_steps < total_timesteps:
            progress = min(1.0, self.num_steps / max(1, total_timesteps))
            ent_coeff = cfg.entropy_coeff_start + (
                cfg.entropy_coeff_end - cfg.entropy_coeff_start
            ) * progress
            batch, roll_stats = self.collect_rollout(reset_options_fn)
            upd_stats = self.update(batch, ent_coeff)
            self.num_steps += _obs_batch_size(batch["obs"])
            record = {
                **roll_stats,
                **upd_stats,
                "num_steps": self.num_steps,
                "entropy_coeff": ent_coeff,
            }
            history.append(record)
            if on_rollout is not None:
                on_rollout(self, record)
        return history

    # ─── checkpoints ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save torch state_dict + optimizer state + config + step count."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": dataclasses.asdict(self.config),
                "num_steps": self.num_steps,
                "total_timesteps": self.total_timesteps,
            },
            path,
        )

    def load(self, path: str | Path) -> "PPO":
        """Load a checkpoint saved by save() (in place). Returns self."""
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
        except Exception:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.num_steps = int(ckpt.get("num_steps", 0))
        self.total_timesteps = int(ckpt.get("total_timesteps", 0))
        for key, value in (ckpt.get("config") or {}).items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.lr
        return self


@torch.no_grad()
def evaluate_policy(
    policy: TorchPolicy | TorchPolicyV3,
    env,
    n_episodes: int,
    reset_options_fn: ResetOptionsFn | None = None,
    seed: int | None = 0,
) -> dict:
    """Greedy (argmax over masked logprobs) evaluation episodes through an env.

    Returns aggregate stats plus per-episode details (reward, length, win,
    opponents) for per-opponent win-rate breakdowns.
    """
    device = next(policy.parameters()).device
    was_training = policy.training
    policy.eval()
    episodes: list[dict] = []
    for ep in range(n_episodes):
        options = reset_options_fn(ep) if reset_options_fn is not None else None
        obs, info = env.reset(seed=None if seed is None else seed + ep, options=options)
        guard = 0
        while env.last_done and guard < 10:  # done-on-reset: count and retry
            episodes.append(
                {
                    "reward": 0.0,
                    "length": 0,
                    "win": bool(info.get("winner")),
                    "truncated": bool(info.get("truncated")),
                    "opponents": (options or {}).get("opponents"),
                }
            )
            obs, info = env.reset(seed=None if seed is None else seed + ep, options=options)
            guard += 1
        total_reward = 0.0
        length = 0
        done = False
        while not done:
            mask = env.action_masks()
            obs_t = _obs_to_batch(obs, device)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
            logprobs, _ = policy(obs_t, mask_t)
            action = int(logprobs.argmax(dim=-1).item())
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            length += 1
            done = terminated or truncated
        episodes.append(
            {
                "reward": total_reward,
                "length": length,
                "win": bool(info.get("winner")),
                "truncated": bool(truncated),
                "opponents": (options or {}).get("opponents"),
            }
        )
    if was_training:
        policy.train()
    wins = sum(1 for e in episodes if e["win"])
    return {
        "episodes": len(episodes),
        "win_rate": wins / max(1, len(episodes)),
        "mean_reward": float(np.mean([e["reward"] for e in episodes])),
        "mean_length": float(np.mean([e["length"] for e in episodes])),
        "truncation_rate": float(np.mean([e["truncated"] for e in episodes])),
        "details": episodes,
    }
