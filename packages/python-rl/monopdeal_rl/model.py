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

# ─── v3 candidate-centric dimensions (docs/architecture-v3.md) ──────────────
# Must match packages/ai/src/features/CandidateEncoder.ts exactly.
CARD_RAW = 53
CARD_EMB = 32
CTX_RAW = 97
CTX_EMB = 64
BOARD_DIM = 64            # meanpool(32) + maxpool(32)
CTX_IN = CTX_RAW + BOARD_DIM  # 161
CAND_RAW = 143
CAND_EMB = 48
SCORER_IN = CAND_EMB + CTX_EMB  # 112
SCORER_HIDDEN = 256
V3_VALUE_HIDDEN = 128
MAX_CARDS = 128
MAX_CANDS = 40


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


class TorchPolicyV3(nn.Module):
    """PyTorch implementation of the v3 « candidate-centric » architecture
    (docs/architecture-v3.md). Training-side twin of
    packages/ai/src/infer/InferNetworkV3.ts; parity is enforced by
    scripts/check_parity.py --arch v3.

    forward(obs, mask) where obs is a dict of batched tensors:
      ctx      (B, CTX_RAW)          float32
      cards    (B, MAX_CARDS, CARD_RAW)  float32 (zero-padded)
      cardMask (B, MAX_CARDS)        bool
      cands    (B, MAX_CANDS, CAND_RAW)  float32 (zero-padded)
      candMask (B, MAX_CANDS)        bool
      candIdx  (B, MAX_CANDS)        int64 (primitive action index per candidate)
    mask: (B, MAX_ACTIONS) bool — valid primitive actions (== set(candIdx)).

    Returns (logprobs, value): logprobs (B, MAX_ACTIONS) log-softmax over valid
    actions only, value (B,).
    """

    def __init__(self, max_actions: int = MAX_ACTIONS):
        super().__init__()
        self.max_actions = max_actions

        self.card_emb = nn.Linear(CARD_RAW, CARD_EMB)
        self.ctx_emb = nn.Linear(CTX_IN, CTX_EMB)
        self.cand_emb = nn.Linear(CAND_RAW, CAND_EMB)
        self.scorer = nn.Sequential(
            nn.Linear(SCORER_IN, SCORER_HIDDEN), nn.ReLU(),
            nn.Linear(SCORER_HIDDEN, SCORER_HIDDEN), nn.ReLU(),
            nn.Linear(SCORER_HIDDEN, SCORER_HIDDEN), nn.ReLU(),
            nn.Linear(SCORER_HIDDEN, 1),
        )
        self.value_fc1 = nn.Linear(CTX_EMB, V3_VALUE_HIDDEN)
        self.value_fc2 = nn.Linear(V3_VALUE_HIDDEN, 1)

    def forward(
        self, obs: dict[str, torch.Tensor], mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = obs["ctx"]                      # (B, CTX_RAW)
        cards = obs["cards"]                  # (B, N, CARD_RAW)
        card_mask = obs["cardMask"]           # (B, N) bool
        cands = obs["cands"]                  # (B, M, CAND_RAW)
        cand_mask = obs["candMask"]           # (B, M) bool
        cand_idx = obs["candIdx"]             # (B, M) int64

        # Card embeddings + Deep Sets pooling (mean + max, permutation-invariant)
        card_embs = F.relu(self.card_emb(cards))               # (B, N, CARD_EMB)
        cm = card_mask.unsqueeze(-1).to(card_embs.dtype)        # (B, N, 1)
        n_cards = cm.sum(dim=1).clamp(min=1.0)                  # (B, 1)
        mean_pool = (card_embs * cm).sum(dim=1) / n_cards       # (B, CARD_EMB)
        max_pool = card_embs.masked_fill(~card_mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        board = torch.cat([mean_pool, max_pool], dim=-1)        # (B, BOARD_DIM)

        # Context embedding
        ctx_in = torch.cat([ctx, board], dim=-1)                # (B, CTX_IN)
        ctx_emb = F.relu(self.ctx_emb(ctx_in))                  # (B, CTX_EMB)

        # Per-candidate scoring (batched over candidates)
        cand_embs = F.relu(self.cand_emb(cands))                # (B, M, CAND_EMB)
        b, m = cand_embs.shape[0], cand_embs.shape[1]
        scorer_in = torch.cat(
            [cand_embs, ctx_emb.unsqueeze(1).expand(b, m, CTX_EMB)], dim=-1
        )                                                       # (B, M, SCORER_IN)
        logits_c = self.scorer(scorer_in).squeeze(-1)           # (B, M)
        logits_c = logits_c.masked_fill(~cand_mask, INVALID_LOGIT)

        # Scatter candidate logits onto the 128 primitive action indices.
        # One-hot bmm (masked by candMask) avoids any overwrite from padded
        # entries; entries with no candidate stay at INVALID_LOGIT, exactly
        # matching the TS InferNetworkV3 forward.
        one_hot = F.one_hot(cand_idx.clamp(min=0), self.max_actions).to(logits_c.dtype)
        one_hot = one_hot * cand_mask.unsqueeze(-1).to(logits_c.dtype)   # (B, M, A)
        logits = torch.bmm(one_hot.transpose(1, 2), logits_c.unsqueeze(-1)).squeeze(-1)  # (B, A)
        has_cand = one_hot.sum(dim=1) > 0                       # (B, A)
        logits = logits.masked_fill(~has_cand, INVALID_LOGIT)
        logits = logits.masked_fill(~mask, INVALID_LOGIT)
        logprobs = F.log_softmax(logits, dim=-1)

        value = self.value_fc2(F.relu(self.value_fc1(ctx_emb))).squeeze(-1)
        return logprobs, value
