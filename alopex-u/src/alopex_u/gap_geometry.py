"""Gap-vector diagnostics and robust scalar helpers."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def cosine(left: Tensor, right: Tensor, eps: float = 1e-12) -> float:
    denominator = left.norm() * right.norm()
    if denominator <= eps:
        return float("nan")
    return float(torch.dot(left, right).div(denominator).item())


def decompose_gap(base: Tensor, gap: Tensor, eps: float = 1e-12) -> dict[str, float]:
    base_norm = base.norm()
    gap_norm = gap.norm()
    if base_norm <= eps:
        parallel = torch.zeros_like(gap)
    else:
        parallel = torch.dot(gap, base) / base_norm.square() * base
    orthogonal = gap - parallel
    return {
        "gap_norm": float(gap_norm.item()),
        "base_norm": float(base_norm.item()),
        "gap_base_ratio": float((gap_norm / (base_norm + eps)).item()),
        "base_gap_cosine": cosine(base, gap),
        "parallel_gap_norm": float(parallel.norm().item()),
        "orthogonal_gap_norm": float(orthogonal.norm().item()),
    }


def finite_or_nan(value: float | Tensor) -> float:
    number = float(value.item()) if isinstance(value, Tensor) else float(value)
    return number if math.isfinite(number) else float("nan")

