"""Paired finite-difference residual subtraction."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor


def paired_residual_coefficients(
    theta: Tensor,
    basis: Tensor,
    epsilon: float,
    evaluate: Callable[[Tensor], tuple[Tensor, Tensor]],
) -> tuple[Tensor, int]:
    """Return (Delta J - Delta L_known)/(2 epsilon) for every probe."""
    coefficients: list[Tensor] = []
    with torch.no_grad():
        for column in basis.T:
            j_plus, known_plus = evaluate(theta + epsilon * column)
            j_minus, known_minus = evaluate(theta - epsilon * column)
            delta_total = j_plus - j_minus
            delta_known = known_plus - known_minus
            coefficients.append((delta_total - delta_known) / (2.0 * epsilon))
    return torch.stack(coefficients), 2 * basis.shape[1]


def total_directional_coefficients(
    theta: Tensor,
    basis: Tensor,
    epsilon: float,
    evaluate_complete: Callable[[Tensor], Tensor],
) -> tuple[Tensor, int]:
    values: list[Tensor] = []
    with torch.no_grad():
        for column in basis.T:
            plus = evaluate_complete(theta + epsilon * column)
            minus = evaluate_complete(theta - epsilon * column)
            values.append((plus - minus) / (2.0 * epsilon))
    return torch.stack(values), 2 * basis.shape[1]


def reconstruct_gap(basis: Tensor, coefficients: Tensor) -> Tensor:
    """Reconstruct the minimum-norm gap consistent with probe coefficients.

    For an orthonormal basis this is simply ``basis @ coefficients``.  A
    general full-column-rank basis requires the Gram solve
    ``basis @ solve(basis.T @ basis, coefficients)``.
    """
    if basis.ndim != 2:
        raise ValueError("basis must be a two-dimensional matrix")
    if coefficients.ndim not in (1, 2):
        raise ValueError("coefficients must be a vector or matrix")
    if coefficients.shape[0] != basis.shape[1]:
        raise ValueError("the leading coefficient dimension must match basis columns")
    if basis.shape[1] == 0:
        raise ValueError("basis must contain at least one column")
    if basis.device != coefficients.device or basis.dtype != coefficients.dtype:
        raise ValueError("basis and coefficients must have the same device and dtype")
    gram = basis.T @ basis
    if int(torch.linalg.matrix_rank(gram).item()) < gram.shape[0]:
        raise ValueError("basis columns must be linearly independent")
    return basis @ torch.linalg.solve(gram, coefficients)
