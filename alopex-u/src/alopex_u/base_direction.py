"""Base optimizer directions. Gap credit never enters these states."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


class AdamWDirection:
    """Stateful AdamW proposal on a flat parameter vector."""

    def __init__(
        self,
        size: int,
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-3,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.m = torch.zeros(size, device=device, dtype=dtype)
        self.v = torch.zeros(size, device=device, dtype=dtype)
        self.step = 0

    def propose(self, theta: Tensor, gradient: Tensor) -> Tensor:
        self.step += 1
        b1, b2 = self.betas
        self.m.mul_(b1).add_(gradient, alpha=1.0 - b1)
        self.v.mul_(b2).addcmul_(gradient, gradient, value=1.0 - b2)
        m_hat = self.m / (1.0 - b1**self.step)
        v_hat = self.v / (1.0 - b2**self.step)
        return -self.lr * (m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * theta)


def zeroth_power_via_newton_schulz(matrix: Tensor, steps: int = 5) -> Tensor:
    """Approximate the polar factor used by Muon, in float32."""
    if matrix.ndim != 2:
        raise ValueError("Muon orthogonalization expects a matrix")
    x = matrix.float()
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    else:
        transposed = False
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    if transposed:
        x = x.T
    return x.to(matrix.dtype)


class MuonDirection:
    """Muon for matrix slices and AdamW for vector/bias slices."""

    def __init__(
        self,
        shapes: Sequence[torch.Size],
        lr: float = 2e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-3,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.shapes = list(shapes)
        self.lr, self.momentum, self.weight_decay = lr, momentum, weight_decay
        self.slices: list[slice] = []
        start = 0
        for shape in self.shapes:
            stop = start + shape.numel()
            self.slices.append(slice(start, stop))
            start = stop
        self.buffers = [torch.zeros(shape, device=device, dtype=dtype) for shape in self.shapes]
        self.bias_adam = AdamWDirection(
            start, lr=lr, weight_decay=weight_decay, device=device, dtype=dtype
        )

    def propose(self, theta: Tensor, gradient: Tensor) -> Tensor:
        fallback = self.bias_adam.propose(theta, gradient)
        pieces: list[Tensor] = []
        for shape, part, buffer, fallback_slice in zip(
            self.shapes, self.slices, self.buffers, self.slices
        ):
            g = gradient[part].view(shape)
            if len(shape) == 2:
                buffer.mul_(self.momentum).add_(g, alpha=1.0 - self.momentum)
                update = zeroth_power_via_newton_schulz(buffer)
                scale = max(1.0, (shape[0] / shape[1]) ** 0.5)
                pieces.append(
                    (-self.lr * scale * update - self.lr * self.weight_decay * theta[part].view(shape)).reshape(-1)
                )
            else:
                pieces.append(fallback[fallback_slice])
        return torch.cat(pieces)
