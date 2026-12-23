"""WorkerEnv — gymnasium env over the Node worker stdio JSON-lines bridge.

Spec: docs/rl-architecture.md section 5. One subprocess per env, persistent
across episodes. Python never re-implements game logic: the worker owns the
GameEngine, DecisionDriver, FeatureEncoder and reward shaping; this class only
speaks the worker stdio protocol: binary frames by default (v2, see
packages/ai/src/worker/stdio.ts), legacy JSON-lines via protocol="json".

Python -> Node (one JSON line per command):
    {"cmd":"reset","seed":int,"playerCount":int,"opponents":[{"kind":"random"|"easy"|"medium"|"aggressive"|"hoarder"},
                                                              {"kind":"policy","weightsPath":"/abs/path.json"}]}
    {"cmd":"step","action":int}
    {"cmd":"close"}

Node -> Python (one JSON line per command):
    {"type":"obs","obs":[288 floats],"mask":[128 bools],"reward":float,
     "done":bool,"info":{"context":string,"winner":bool|null,"turns":int,"truncated":bool}}
    {"type":"error","message":string}

The worker binary path resolves in this order:
  1. the `worker_path` constructor argument,
  2. the MONOPDEAL_WORKER environment variable,
  3. <repo root>/packages/ai/dist/worker.mjs (the esbuild bundle).
A clear FileNotFoundError is raised if the resolved binary is missing.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from monopdeal_rl.model import (
    CARD_RAW, CTX_RAW, CAND_RAW, MAX_CARDS, MAX_CANDS,
)

FEATURE_SIZE = 288
MAX_ACTIONS = 128

_DEFAULT_WORKER_REL = Path("packages") / "ai" / "dist" / "worker.mjs"


def find_repo_root() -> Path:
    """Repo root from this file: <root>/packages/python-rl/monopdeal_rl/worker_env.py."""
    return Path(__file__).resolve().parents[3]


class WorkerEnv(gym.Env):
    """Gym env driving one persistent Node worker subprocess.

    Agent seat is player 0. `action_masks()` returns the valid-action mask for
    the current decision point (masked categorical sampling in PPO).
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        worker_path: str | Path | None = None,
        *,
        repo_root: str | Path | None = None,
        player_count: int = 2,
        opponents: list[dict] | None = None,
        protocol: str = "binary",
        arch: str = "v2",
    ) -> None:
        super().__init__()
        self.repo_root = Path(repo_root) if repo_root is not None else find_repo_root()

        if worker_path is None:
            worker_path = os.environ.get("MONOPDEAL_WORKER")
        # Resolve to an absolute path here: the subprocess runs with
        # cwd=repo_root, so a relative path would otherwise resolve against
        # the repo root instead of the caller's working directory.
        self.worker_path = (
            Path(worker_path).expanduser().resolve()
            if worker_path
            else (self.repo_root / _DEFAULT_WORKER_REL).resolve()
        )
        if not self.worker_path.is_file():
            raise FileNotFoundError(
                f"Worker binary not found: {self.worker_path}\n"
                "Expected the esbuild bundle at packages/ai/dist/worker.mjs "
                "(docs/rl-architecture.md section 5). Build it, or point the "
                "MONOPDEAL_WORKER env var / worker_path argument at any script "
                "speaking the same JSON-lines protocol."
            )

        if not 2 <= int(player_count) <= 4:
            raise ValueError(f"player_count must be 2..4, got {player_count}")
        self.player_count = int(player_count)
        if protocol not in ("binary", "json"):
            raise ValueError(f"protocol must be 'binary' or 'json', got {protocol!r}")
        self.protocol = protocol
        if arch not in ("v2", "v3"):
            raise ValueError(f"arch must be 'v2' or 'v3', got {arch!r}")
        self.arch = arch
        self.opponents = self._normalize_opponents(
            list(opponents)
            if opponents is not None
            else [{"kind": "random"} for _ in range(self.player_count - 1)]
        )
        self._validate_opponents(self.opponents, self.player_count)

        if self.arch == "v3":
            # Candidate-centric observation (docs/architecture-v3.md section 6):
            # fixed-shape padded dict; the ragged wire format is padded here.
            self.observation_space = spaces.Dict({
                "ctx": spaces.Box(low=-np.inf, high=np.inf, shape=(CTX_RAW,), dtype=np.float32),
                "cards": spaces.Box(low=-np.inf, high=np.inf, shape=(MAX_CARDS, CARD_RAW), dtype=np.float32),
                "cardMask": spaces.Box(low=0, high=1, shape=(MAX_CARDS,), dtype=np.bool_),
                "cands": spaces.Box(low=-np.inf, high=np.inf, shape=(MAX_CANDS, CAND_RAW), dtype=np.float32),
                "candMask": spaces.Box(low=0, high=1, shape=(MAX_CANDS,), dtype=np.bool_),
                "candIdx": spaces.Box(low=0, high=MAX_ACTIONS - 1, shape=(MAX_CANDS,), dtype=np.int64),
            })
        else:
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(FEATURE_SIZE,), dtype=np.float32
            )
        self.action_space = spaces.Discrete(MAX_ACTIONS)

        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file: tempfile._TemporaryFileWrapper | Any = None
        self._last_obs: Any = (
            self._zero_obs_v3() if self.arch == "v3"
            else np.zeros(FEATURE_SIZE, dtype=np.float32)
        )
        self._last_mask = np.zeros(MAX_ACTIONS, dtype=bool)
        self._last_done = False
        self._last_info: dict = {}

    def _zero_obs_v3(self) -> dict[str, np.ndarray]:
        return {
            "ctx": np.zeros(CTX_RAW, dtype=np.float32),
            "cards": np.zeros((MAX_CARDS, CARD_RAW), dtype=np.float32),
            "cardMask": np.zeros(MAX_CARDS, dtype=bool),
            "cands": np.zeros((MAX_CANDS, CAND_RAW), dtype=np.float32),
            "candMask": np.zeros(MAX_CANDS, dtype=bool),
            "candIdx": np.zeros(MAX_CANDS, dtype=np.int64),
        }

    # ─── subprocess management ────────────────────────────────────────────

    @staticmethod
    def _normalize_opponents(opponents: list[dict]) -> list[dict]:
        """Return a copy with every path crossing the process boundary absolute.

        The worker subprocess runs with cwd=repo_root, so a relative
        weightsPath would resolve against the repo root instead of the
        caller's CWD. Resolve against the Python process CWD (where the
        caller specified the path) before sending.
        """
        normalized = []
        for spec in opponents:
            spec = dict(spec)
            if spec.get("kind") == "policy" and spec.get("weightsPath"):
                spec["weightsPath"] = str(
                    Path(spec["weightsPath"]).expanduser().resolve()
                )
            normalized.append(spec)
        return normalized

    @staticmethod
    def _validate_opponents(opponents: list[dict], player_count: int) -> None:
        if len(opponents) != player_count - 1:
            raise ValueError(
                f"expected {player_count - 1} opponent specs for "
                f"playerCount={player_count}, got {len(opponents)}: {opponents}"
            )
        for spec in opponents:
            kind = spec.get("kind")
            if kind == "policy":
                if not spec.get("weightsPath"):
                    raise ValueError(f"policy opponent missing weightsPath: {spec}")
            elif kind not in ("random", "easy", "medium", "aggressive", "hoarder", "heuristic"):
                raise ValueError(f"unknown opponent kind {kind!r} in {spec}")

    def _ensure_started(self) -> None:
        if self._proc is not None:
            return
        self._stderr_file = tempfile.TemporaryFile(mode="w+t")
        try:
            self._proc = subprocess.Popen(
                ["node", str(self.worker_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                cwd=str(self.repo_root),
                bufsize=0,
            )
        except FileNotFoundError as e:
            self._proc = None
            raise RuntimeError(
                f"Failed to spawn 'node' to run worker {self.worker_path}: {e}"
            ) from e

    def _read_stderr(self) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.seek(0)
            return self._stderr_file.read()
        except Exception:
            return ""

    def _send(self, msg: dict) -> None:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except BrokenPipeError as e:
            raise RuntimeError(
                f"Worker process died while sending {msg.get('cmd')!r}."
                f" stderr:\n{self._read_stderr()}"
            ) from e

    def _recv(self) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            rc = self._proc.poll()
            raise RuntimeError(
                f"Worker closed stdout unexpectedly (exit code {rc})."
                f" stderr:\n{self._read_stderr()}"
            )
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid JSON line from worker: {line[:300]!r}") from e
        if msg.get("type") == "error":
            raise RuntimeError(f"Worker error: {msg.get('message', msg)}")
        if msg.get("type") != "obs":
            raise RuntimeError(f"Unexpected worker message: {msg}")
        return msg

    # ─── binary protocol (v2, default) ──────────────────────────────────────
    # Frame layout mirrors packages/ai/src/worker/stdio.ts. The hot path
    # (step -> obs) is fixed-size binary parsed with np.frombuffer instead of
    # json.loads on ~3-5 KB of text per step (~25-30% of per-step time in
    # benchmarks).

    _CMD_RESET = 0x01
    _CMD_STEP = 0x02
    _CMD_CLOSE = 0x03
    _RESP_OBS = 0x01
    _RESP_ERROR = 0x02
    _OBS_BYTES = FEATURE_SIZE * 4            # 1152
    _MASK_BYTES = MAX_ACTIONS                 # 128
    _FIXED_AFTER_TYPE = _OBS_BYTES + _MASK_BYTES + 8 + 1 + 4 + 2  # 1295

    def _readexactly(self, n: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                raise RuntimeError(
                    f"Worker closed stdout unexpectedly (exit code {self._proc.poll()})."
                    f" stderr:\n{self._read_stderr()}"
                )
            buf.extend(chunk)
        return bytes(buf)

    def _send_frame(self, cmd: int, payload: bytes = b"") -> None:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(bytes([cmd]) + payload)
            self._proc.stdin.flush()
        except BrokenPipeError as e:
            raise RuntimeError(
                f"Worker process died while sending frame cmd={cmd}."
                f" stderr:\n{self._read_stderr()}"
            ) from e

    def _recv_frame(self) -> dict:
        rtype = self._readexactly(1)[0]
        if rtype == self._RESP_ERROR:
            (ln,) = struct.unpack("<I", self._readexactly(4))
            msg = self._readexactly(ln).decode("utf-8", "replace")
            raise RuntimeError(f"Worker error: {msg}")
        if rtype != self._RESP_OBS:
            raise RuntimeError(f"Unexpected worker frame type {rtype}")
        if self.arch == "v3":
            return self._recv_frame_v3()
        fixed = self._readexactly(self._FIXED_AFTER_TYPE)
        obs = np.frombuffer(fixed[0:self._OBS_BYTES], dtype="<f4").astype(np.float32)
        mask = np.frombuffer(
            fixed[self._OBS_BYTES:self._OBS_BYTES + self._MASK_BYTES], dtype=np.uint8
        ).astype(bool)
        roff = self._OBS_BYTES + self._MASK_BYTES
        (reward,) = struct.unpack("<d", fixed[roff:roff + 8])
        flags = fixed[roff + 8]
        (turns,) = struct.unpack("<I", fixed[roff + 9:roff + 13])
        (ctx_len,) = struct.unpack("<H", fixed[roff + 13:roff + 15])
        context = self._readexactly(ctx_len).decode("utf-8", "replace") if ctx_len else ""
        done = bool(flags & 1)
        truncated = bool(flags & 2)
        wcode = (flags >> 2) & 3
        winner = None if wcode == 0 else (wcode == 2)
        return {
            "type": "obs",
            "obs": obs,
            "mask": mask,
            "reward": reward,
            "done": done,
            "info": {
                "context": context,
                "winner": winner,
                "turns": turns,
                "truncated": truncated,
            },
        }

    def _recv_frame_v3(self) -> dict:
        """Parse a v3 variable-length obs frame (docs/architecture-v3.md
        section 6). Layout mirrors packages/ai/src/worker/stdio.ts
        sendObsBinaryV3."""
        ctx = np.frombuffer(self._readexactly(CTX_RAW * 4), dtype="<f4").astype(np.float32)
        (n_cards,) = struct.unpack("<I", self._readexactly(4))
        if n_cards > MAX_CARDS:
            raise RuntimeError(f"Worker sent nCards={n_cards} > MAX_CARDS={MAX_CARDS}")
        cards = np.frombuffer(
            self._readexactly(n_cards * CARD_RAW * 4), dtype="<f4"
        ).astype(np.float32).reshape(n_cards, CARD_RAW)
        (n_cands,) = struct.unpack("<I", self._readexactly(4))
        if n_cands > MAX_CANDS:
            raise RuntimeError(f"Worker sent nCands={n_cands} > MAX_CANDS={MAX_CANDS}")
        cands = np.frombuffer(
            self._readexactly(n_cands * CAND_RAW * 4), dtype="<f4"
        ).astype(np.float32).reshape(n_cands, CAND_RAW)
        cand_idx = np.frombuffer(
            self._readexactly(n_cands * 4), dtype="<i4"
        ).astype(np.int64)
        mask = np.frombuffer(self._readexactly(MAX_ACTIONS), dtype=np.uint8).astype(bool)
        (reward,) = struct.unpack("<d", self._readexactly(8))
        flags = self._readexactly(1)[0]
        (turns,) = struct.unpack("<I", self._readexactly(4))
        (ctx_len,) = struct.unpack("<H", self._readexactly(2))
        context = self._readexactly(ctx_len).decode("utf-8", "replace") if ctx_len else ""
        done = bool(flags & 1)
        truncated = bool(flags & 2)
        wcode = (flags >> 2) & 3
        winner = None if wcode == 0 else (wcode == 2)

        # Pad the ragged wire data into the fixed-shape observation dict.
        obs = self._zero_obs_v3()
        obs["ctx"] = ctx
        if n_cards:
            obs["cards"][:n_cards] = cards
            obs["cardMask"][:n_cards] = True
        if n_cands:
            obs["cands"][:n_cands] = cands
            obs["candMask"][:n_cands] = True
            obs["candIdx"][:n_cands] = cand_idx
        return {
            "type": "obs",
            "obs": obs,
            "mask": mask,
            "reward": reward,
            "done": done,
            "info": {
                "context": context,
                "winner": winner,
                "turns": turns,
                "truncated": truncated,
            },
        }

    def _apply(self, msg: dict) -> float:
        """Store an obs message as the current state; returns its reward."""
        if self.arch == "v3":
            # Binary mode delivers an already-padded obs dict; JSON-lines
            # mode delivers the ragged 'v3' payload — pad it here.
            if isinstance(msg.get("obs"), dict):
                obs = {k: np.asarray(v) for k, v in msg["obs"].items()}
            else:
                v3 = msg.get("v3")
                if not isinstance(v3, dict):
                    raise RuntimeError(f"Bad v3 obs from worker: {msg.get('obs')!r}")
                obs = self._zero_obs_v3()
                obs["ctx"] = np.asarray(v3.get("ctx"), dtype=np.float32)
                n_cards = int(v3.get("nCards", 0))
                n_cands = int(v3.get("nCands", 0))
                if n_cards:
                    obs["cards"][:n_cards] = np.asarray(v3.get("cards"), dtype=np.float32).reshape(n_cards, CARD_RAW)
                    obs["cardMask"][:n_cards] = True
                if n_cands:
                    obs["cands"][:n_cands] = np.asarray(v3.get("cands"), dtype=np.float32).reshape(n_cands, CAND_RAW)
                    obs["candMask"][:n_cands] = True
                    obs["candIdx"][:n_cands] = np.asarray(v3.get("candIdx"), dtype=np.int64)
            for key, shape in (
                ("ctx", (CTX_RAW,)),
                ("cards", (MAX_CARDS, CARD_RAW)),
                ("cardMask", (MAX_CARDS,)),
                ("cands", (MAX_CANDS, CAND_RAW)),
                ("candMask", (MAX_CANDS,)),
                ("candIdx", (MAX_CANDS,)),
            ):
                arr = np.asarray(obs.get(key))
                if arr.shape != shape:
                    raise RuntimeError(f"Bad v3 obs field {key!r} shape from worker: {arr.shape}")
            mask = np.asarray(msg.get("mask"), dtype=bool)
            if mask.shape != (MAX_ACTIONS,):
                raise RuntimeError(f"Bad mask shape from worker: {mask.shape}")
            self._last_obs = obs
        else:
            obs = np.asarray(msg.get("obs"), dtype=np.float32)
            mask = np.asarray(msg.get("mask"), dtype=bool)
            if obs.shape != (FEATURE_SIZE,):
                raise RuntimeError(f"Bad obs shape from worker: {obs.shape}")
            if mask.shape != (MAX_ACTIONS,):
                raise RuntimeError(f"Bad mask shape from worker: {mask.shape}")
            self._last_obs = obs
        self._last_mask = mask
        self._last_done = bool(msg.get("done", False))
        self._last_info = dict(msg.get("info") or {})
        return float(msg.get("reward", 0.0))

    def _copy_obs(self) -> Any:
        if isinstance(self._last_obs, dict):
            return {k: v.copy() for k, v in self._last_obs.items()}
        return self._last_obs.copy()

    # ─── gym API ───────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[Any, dict]:
        super().reset(seed=seed)
        options = options or {}
        player_count = int(options.get("playerCount", options.get("player_count", self.player_count)))
        opponents = self._normalize_opponents(list(options.get("opponents", self.opponents)))
        self._validate_opponents(opponents, player_count)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))
        if self.protocol == "json":
            self._send(
                {
                    "cmd": "reset",
                    "seed": int(seed),
                    "playerCount": player_count,
                    "opponents": opponents,
                    "arch": self.arch,
                }
            )
            reward = self._apply(self._recv())
        else:
            payload = json.dumps(
                {
                    "seed": int(seed),
                    "playerCount": player_count,
                    "opponents": opponents,
                    "arch": self.arch,
                }
            ).encode("utf-8")
            self._send_frame(self._CMD_RESET, struct.pack("<I", len(payload)) + payload)
            reward = self._apply(self._recv_frame())
        info = dict(self._last_info)
        info["reset_reward"] = reward
        return self._copy_obs(), info

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        if self._last_done:
            raise RuntimeError("Episode is done; call reset() before step().")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} outside {self.action_space}")
        if self.protocol == "json":
            self._send({"cmd": "step", "action": action})
            reward = self._apply(self._recv())
        else:
            self._send_frame(self._CMD_STEP, struct.pack("<i", action))
            reward = self._apply(self._recv_frame())
        truncated = bool(self._last_info.get("truncated", False))
        terminated = self._last_done and not truncated
        return self._copy_obs(), reward, terminated, truncated, dict(self._last_info)

    def action_masks(self) -> np.ndarray:
        """Valid-action mask (bool, length 128) for the current decision point."""
        return self._last_mask.copy()

    @property
    def last_done(self) -> bool:
        """True if the last reset/step response ended the episode."""
        return self._last_done

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                try:
                    if self.protocol == "json":
                        self._send({"cmd": "close"})
                    else:
                        self._send_frame(self._CMD_CLOSE)
                    self._proc.wait(timeout=5)
                except Exception:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except Exception:
                        self._proc.kill()
        finally:
            self._proc = None
            if self._stderr_file is not None:
                self._stderr_file.close()
                self._stderr_file = None

    def __enter__(self) -> "WorkerEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
