"""Parameter-space correlative memory for Phase-B residual recovery."""

from __future__ import annotations

import math

import torch
from torch import Tensor


class ParameterSpaceMemory:
    """EMA state indexed by parameters rather than rotating probe slots.

    The observed estimate must be a flattened parameter vector.  Changing the
    probe basis between events therefore does not change the identity of a
    memory coordinate.
    """

    def __init__(
        self,
        size: int,
        *,
        rho: float = 0.9,
        beta: float = 0.95,
        delta: float = 1e-6,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("size must be a positive integer")
        for name, value in {"rho": rho, "beta": beta}.items():
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1]")
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be positive")
        self.size = size
        self.rho = float(rho)
        self.beta = float(beta)
        self.delta = float(delta)
        self.c = torch.zeros(size, device=device, dtype=dtype)
        self.v = torch.zeros(size, device=device, dtype=dtype)

    def _validate(self, estimate: Tensor) -> Tensor:
        if estimate.ndim != 1 or estimate.numel() != self.size:
            raise ValueError(
                f"estimate must be a flat vector of length {self.size}; "
                f"received shape {tuple(estimate.shape)}"
            )
        if estimate.device != self.c.device or estimate.dtype != self.c.dtype:
            raise ValueError("estimate must have the same device and dtype as memory state")
        return estimate.detach()

    def update(self, estimate: Tensor, active_mask: Tensor | None = None) -> Tensor:
        """Update EMA state and return ``c / (sqrt(v) + delta)``.

        The second moment follows the Phase-B definition and is taken about
        zero, not about the newly updated mean.  Use :meth:`correction` for the
        associated descent direction.
        """
        observed = self._validate(estimate)
        mask: Tensor | None = None
        if active_mask is not None:
            if active_mask.ndim != 1 or active_mask.numel() != self.size:
                raise ValueError(
                    f"active_mask must be a flat vector of length {self.size}; "
                    f"received shape {tuple(active_mask.shape)}"
                )
            if active_mask.device != self.c.device:
                raise ValueError("active_mask must be on the same device as memory state")
            mask = active_mask.detach().to(dtype=torch.bool)
            observed = torch.where(mask, observed, torch.zeros_like(observed))
        self.c.mul_(self.rho).add_(observed, alpha=1.0 - self.rho)
        self.v.mul_(self.beta).addcmul_(observed, observed, value=1.0 - self.beta)
        if mask is not None:
            self.c.masked_fill_(~mask, 0.0)
            self.v.masked_fill_(~mask, 0.0)
        return self.normalized()

    def normalized(self) -> Tensor:
        return self.c / (self.v.sqrt() + self.delta)

    def correction(self) -> Tensor:
        """Return the deterministic residual descent direction ``-c/sqrt(v)``."""
        return -self.normalized()

    def update_and_correction(
        self, estimate: Tensor, active_mask: Tensor | None = None
    ) -> Tensor:
        self.update(estimate, active_mask)
        return self.correction()

    def reset(self) -> None:
        self.c.zero_()
        self.v.zero_()

    def state_dict(self) -> dict[str, Tensor | float | int]:
        return {
            "size": self.size,
            "rho": self.rho,
            "beta": self.beta,
            "delta": self.delta,
            "c": self.c.clone(),
            "v": self.v.clone(),
        }


# More explicit alias for callers that prefer the architecture terminology.
ParameterCorrelationMemory = ParameterSpaceMemory
