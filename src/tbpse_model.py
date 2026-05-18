"""Compact TB-PSE implementation for anonymous review.

This module implements the core idea of TB-PSE: a shared sensor encoder followed
by two residual prediction branches, one for the field mean and one for the
field standard deviation.
"""

from __future__ import annotations

import torch
from torch import nn


class ResidualMLPBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class TBPSE(nn.Module):
    """Twin-branch probabilistic stress estimator."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_blocks: int = 3,
        min_std: float = 3e-2,
    ) -> None:
        super().__init__()
        self.min_std = min_std
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mean_branch = nn.Sequential(
            *[ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)],
            nn.Linear(hidden_dim, output_dim),
        )
        self.std_branch = nn.Sequential(
            *[ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)],
            nn.Linear(hidden_dim, output_dim),
        )
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        mu = self.mean_branch(z)
        std = self.softplus(self.std_branch(z)) + self.min_std
        return mu, std


def gaussian_nll(y_true: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    var = std.pow(2).clamp_min(1e-8)
    return 0.5 * (torch.log(2.0 * torch.pi * var) + (y_true - mu).pow(2) / var).mean()


def tbpse_loss(
    y_true: torch.Tensor,
    mu: torch.Tensor,
    std: torch.Tensor,
    mse_weight: float = 0.5,
) -> torch.Tensor:
    mse = torch.mean((mu - y_true).pow(2))
    nll = gaussian_nll(y_true, mu, std)
    return mse_weight * mse + nll
