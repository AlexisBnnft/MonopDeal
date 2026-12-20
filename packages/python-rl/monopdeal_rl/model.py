"""TorchPolicy — PyTorch implementation of the `ln-resmlp-v1` architecture.

Must match docs/rl-architecture.md section 4 EXACTLY (this is the training-side
twin of packages/ai/src/infer/InferNetwork.ts; parity is enforced by
scripts/check_parity.py):

    h1 = ReLU(LayerNorm(Linear(288 -> 512)))          # LN eps = 1e-5, affine
    h2 = ReLU(LayerNorm(Linear(512 -> 512)))
    h3 = ReLU(LayerNorm(Linear(512 -> 512) + h1))     # residual from h1, pre-LN
    logits = Linear(512 -> 128)(h3); logits[~mask] = -1e9
    logprobs = log_softmax(logits)
    value = Linear(128 -> 1)(ReLU(Linear(512 -> 128)(h3)))

No probability floor at inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_SIZE = 288
MAX_ACTIONS = 128
HIDDEN_SIZE = 512
VALUE_HIDDEN_SIZE = 128
LN_EPS = 1e-5
INVALID_LOGIT = -1e9


class TorchPolicy(nn.Module):
    def __init__(self, feature_size: int = FEATURE_SIZE, max_actions: int = MAX_ACTIONS):
        super().__init__()
        self.feature_size = feature_size
        self.max_actions = max_actions

        # Shared backbone
        self.fc1 = nn.Linear(feature_size, HIDDEN_SIZE)
        self.ln1 = nn.LayerNorm(HIDDEN_SIZE, eps=LN_EPS, elementwise_affine=True)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.ln2 = nn.LayerNorm(HIDDEN_SIZE, eps=LN_EPS, elementwise_affine=True)
        self.fc3 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.ln3 = nn.LayerNorm(HIDDEN_SIZE, eps=LN_EPS, elementwise_affine=True)

        # Policy head
        self.policy_head = nn.Linear(HIDDEN_SIZE, max_actions)

        # Value head (2-layer MLP)
        self.value_fc1 = nn.Linear(HIDDEN_SIZE, VALUE_HIDDEN_SIZE)
        self.value_fc2 = nn.Linear(VALUE_HIDDEN_SIZE, 1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (..., feature_size) float tensor; mask: (..., max_actions) bool tensor.

        Returns (logprobs, value): logprobs is (..., max_actions) log-softmax over
        valid actions only (invalid logits are -1e9), value is (...).
        """
        h1 = F.relu(self.ln1(self.fc1(x)))
        h2 = F.relu(self.ln2(self.fc2(h1)))
        h3 = F.relu(self.ln3(self.fc3(h2) + h1))  # residual from h1, pre-LN

        logits = self.policy_head(h3)
        logits = logits.masked_fill(~mask, INVALID_LOGIT)
        logprobs = F.log_softmax(logits, dim=-1)

        value = self.value_fc2(F.relu(self.value_fc1(h3))).squeeze(-1)
        return logprobs, value
