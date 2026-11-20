"""Structured, low-rank probe construction."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def unit(vector: Tensor, eps: float = 1e-12) -> Tensor:
    norm = vector.norm()
    return vector / norm if norm > eps else torch.zeros_like(vector)


def _orthogonal_add(candidate: Tensor, columns: list[Tensor], eps: float = 1e-8) -> bool:
    value = candidate.clone()
    original_norm = value.norm()
    # Re-orthogonalization avoids accepting float32 cancellation residue when
    # gradient and momentum are (nearly) collinear.
    for _ in range(2):
        for column in columns:
            value -= torch.dot(value, column) * column
    norm = value.norm()
    if norm <= eps * max(float(original_norm.item()), 1.0):
        return False
    columns.append(value / norm)
    return True


def structured_probe_basis(
    gradient: Tensor,
    momentum: Tensor,
    k: int,
    generator: torch.Generator,
    recent_successes: Sequence[Tensor] = (),
    active_mask: Tensor | None = None,
) -> Tensor:
    """Gradient, momentum, random Rademacher, then recent residual directions."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if gradient.ndim != 1 or momentum.shape != gradient.shape:
        raise ValueError("gradient and momentum must be matching flat vectors")
    if active_mask is None:
        active_mask = torch.ones_like(gradient)
    active_mask = active_mask.to(device=gradient.device, dtype=gradient.dtype)
    if active_mask.shape != gradient.shape:
        raise ValueError("active_mask must match the flattened gradient shape")
    active_rank = int(torch.count_nonzero(active_mask).item())
    if active_rank < k:
        raise ValueError(
            "requested probe count exceeds active parameter rank: "
            f"requested {k}, active rank {active_rank}"
        )
    columns: list[Tensor] = []
    _orthogonal_add(gradient * active_mask, columns)
    _orthogonal_add(momentum * active_mask, columns)
    random_target = max(k // 2, k - 2 - len(recent_successes))
    random_added = 0
    attempts = 0
    while len(columns) < k and random_added < random_target and attempts < 8 * k:
        sample = torch.randint(
            0, 2, gradient.shape, generator=generator, device="cpu", dtype=torch.int64
        ).to(device=gradient.device, dtype=gradient.dtype)
        sample.mul_(2).sub_(1).mul_(active_mask)
        random_added += int(_orthogonal_add(sample, columns))
        attempts += 1
    for direction in reversed(recent_successes):
        if len(columns) >= k:
            break
        _orthogonal_add(direction * active_mask, columns)
    fill_attempts = 0
    maximum_fill_attempts = max(32, 16 * k)
    while len(columns) < k and fill_attempts < maximum_fill_attempts:
        sample = torch.randn(gradient.shape, generator=generator, device="cpu").to(
            device=gradient.device, dtype=gradient.dtype
        )
        sample.mul_(active_mask)
        _orthogonal_add(sample, columns)
        fill_attempts += 1
    if len(columns) < k:
        raise ValueError(
            "unable to construct the requested full-rank probe basis after "
            f"{maximum_fill_attempts} bounded fill attempts; requested {k}, "
            f"constructed {len(columns)}, active rank {active_rank}"
        )
    return torch.stack(columns[:k], dim=1)
