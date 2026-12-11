from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterSurroundPolicy(nn.Module):
    """One-frame-per-center sampler over fixed center-local pools.

    The retrieval scaffold is fixed outside the module. This policy only learns a
    residual preference for frames inside each center's +/- local-radius pool.
    """

    def __init__(self, feature_dim: int = 10, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.score_scale = nn.Parameter(torch.tensor(1.0))
        self.offset_penalty = nn.Parameter(torch.tensor(1.0))

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        """Return logits for one local pool, features shape [L, feature_dim]."""
        residual = self.mlp(features).squeeze(-1)
        score_norm = features[:, 0]
        abs_offset = features[:, 3]
        prior = self.score_scale * score_norm - F.softplus(self.offset_penalty) * abs_offset
        return residual + prior


def sample_categorical(logits: torch.Tensor, temperature: float = 8.0) -> tuple[int, torch.Tensor]:
    """Gumbel-sample one index and return its policy log-probability."""
    if logits.numel() <= 0:
        raise ValueError("cannot sample from empty logits")
    logits_f = logits.float()
    eps = torch.finfo(torch.float32).eps
    noise = -torch.log(-torch.log(torch.rand_like(logits_f).clamp_(eps, 1.0 - eps)))
    picked = int(torch.argmax(logits_f / max(float(temperature), 1e-6) + noise).item())
    logp = torch.log_softmax(logits_f, dim=0)[picked].to(logits.dtype)
    return picked, logp


def argmax_categorical(logits: torch.Tensor) -> tuple[int, torch.Tensor]:
    if logits.numel() <= 0:
        raise ValueError("cannot select from empty logits")
    picked = int(torch.argmax(logits.float()).item())
    logp = torch.log_softmax(logits.float(), dim=0)[picked].to(logits.dtype)
    return picked, logp
