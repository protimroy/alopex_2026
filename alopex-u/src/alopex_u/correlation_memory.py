"""Persistent ALOPEX coefficient memory."""

from __future__ import annotations

import torch
from torch import Tensor


class CoefficientMemory:
    def __init__(
        self,
        k: int,
        rho: float = 0.9,
        beta: float = 0.95,
        delta: float = 1e-6,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.rho, self.beta, self.delta = rho, beta, delta
        self.c = torch.zeros(k, device=device, dtype=dtype)
        self.v = torch.zeros(k, device=device, dtype=dtype)

    def update(self, estimate: Tensor) -> Tensor:
        self.c.mul_(self.rho).add_(estimate, alpha=1.0 - self.rho)
        innovation = estimate - self.c
        self.v.mul_(self.beta).addcmul_(innovation, innovation, value=1.0 - self.beta)
        return self.c / (self.v.sqrt() + self.delta)


def memoryless_normalize(estimate: Tensor, delta: float = 1e-6) -> Tensor:
    return estimate / (estimate.abs() + delta)
