"""Deterministic reference simulator for the 1994 Boltzmann ALOPEX rule.

This module follows equations (3), (6c), and (7)--(9) in Unnikrishnan and
Venugopal (1994).  It is intentionally independent of Manim so the scientific
logic can be tested without a rendering environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]
Objective = Callable[[Array], float]
_EPS = np.finfo(np.float64).eps


@dataclass(frozen=True)
class AlopexTrace:
    """Complete state history returned by :func:`simulate_alopex`.

    All leading dimensions have length ``iterations + 1``.  The first entry is
    the initial state.  ``keep_probabilities`` is NaN until two error samples
    exist, and ``annealing_events`` marks the state produced immediately after
    a full correlation window updates the temperature.
    """

    weights: Array
    errors: Array
    directions: Array
    temperatures: Array
    keep_probabilities: Array
    annealing_events: NDArray[np.bool_]


def _sigmoid(value: float) -> float:
    """Numerically stable scalar logistic function."""

    if value >= 0.0:
        exponent = np.exp(-value)
        return float(1.0 / (1.0 + exponent))
    exponent = np.exp(value)
    return float(exponent / (1.0 + exponent))


def local_correlation(delta_weight: Array, delta_error: float) -> Array:
    """Equation (4): local weight change times broadcast global error change."""

    return np.asarray(delta_weight, dtype=np.float64) * float(delta_error)


def negative_step_probability(correlation: Array | float, temperature: float) -> Array:
    """Equation (3): probability that a coordinate takes a negative step."""

    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    values = np.asarray(correlation, dtype=np.float64) / temperature
    clipped = np.clip(values, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def keep_direction_probability(delta_error: float, delta: float, temperature: float) -> float:
    """Equation (9): probability of retaining the previous binary direction."""

    if delta <= 0.0 or not np.isfinite(delta):
        raise ValueError("delta must be finite and positive")
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    return _sigmoid(-delta * float(delta_error) / temperature)


def annealed_temperature(delta: float, error_changes: Array) -> float:
    """Equation (6c): ``delta`` times mean absolute error change."""

    changes = np.asarray(error_changes, dtype=np.float64)
    if changes.ndim != 1 or changes.size == 0:
        raise ValueError("error_changes must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(changes)):
        raise ValueError("error_changes must be finite")
    return max(float(delta * np.mean(np.abs(changes))), _EPS)


def simulate_alopex(
    objective: Objective,
    initial_weights: Array,
    *,
    delta: float,
    anneal_interval: int,
    initial_temperature: float,
    iterations: int,
    seed: int,
) -> AlopexTrace:
    """Run the original fixed-step, binary-direction ALOPEX algorithm.

    The first update establishes the two samples required for ``Delta E``.
    Thereafter each coordinate independently keeps or flips its direction using
    equation (9).  Temperature is updated after every complete window of
    ``anneal_interval`` observed error changes.
    """

    weights0 = np.asarray(initial_weights, dtype=np.float64)
    if weights0.ndim != 1 or weights0.size == 0:
        raise ValueError("initial_weights must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(weights0)):
        raise ValueError("initial_weights must be finite")
    if iterations < 1:
        raise ValueError("iterations must be at least one")
    if anneal_interval < 1:
        raise ValueError("anneal_interval must be at least one")
    if initial_temperature <= 0.0 or not np.isfinite(initial_temperature):
        raise ValueError("initial_temperature must be finite and positive")
    if delta <= 0.0 or not np.isfinite(delta):
        raise ValueError("delta must be finite and positive")

    rng = np.random.default_rng(seed)
    shape = (iterations + 1, weights0.size)
    weights = np.empty(shape, dtype=np.float64)
    directions = np.empty(shape, dtype=np.float64)
    errors = np.empty(iterations + 1, dtype=np.float64)
    temperatures = np.full(iterations + 1, initial_temperature, dtype=np.float64)
    keep_probabilities = np.full(iterations + 1, np.nan, dtype=np.float64)
    annealing_events = np.zeros(iterations + 1, dtype=np.bool_)

    initial_direction = rng.choice(np.array([-1.0, 1.0]), size=weights0.size)
    weights[0] = weights0
    directions[0] = initial_direction
    errors[0] = float(objective(weights[0].copy()))
    if not np.isfinite(errors[0]):
        raise ValueError("objective returned a non-finite initial value")

    # Warm-up update: this creates the first measurable error change.
    weights[1] = weights[0] + delta * initial_direction
    directions[1] = initial_direction
    errors[1] = float(objective(weights[1].copy()))
    if not np.isfinite(errors[1]):
        raise ValueError("objective returned a non-finite value")

    observed_changes: list[float] = [float(errors[1] - errors[0])]
    temperature = float(initial_temperature)

    for state_index in range(2, iterations + 1):
        # A full window changes the temperature before the next stochastic step.
        if len(observed_changes) % anneal_interval == 0:
            temperature = annealed_temperature(
                delta, np.asarray(observed_changes[-anneal_interval:], dtype=np.float64)
            )
            annealing_events[state_index] = True

        delta_error = observed_changes[-1]
        keep_probability = keep_direction_probability(delta_error, delta, temperature)
        keep_mask = rng.random(weights0.size) < keep_probability
        direction = np.where(keep_mask, directions[state_index - 1], -directions[state_index - 1])

        directions[state_index] = direction
        weights[state_index] = weights[state_index - 1] + delta * direction
        errors[state_index] = float(objective(weights[state_index].copy()))
        if not np.isfinite(errors[state_index]):
            raise ValueError("objective returned a non-finite value")
        temperatures[state_index] = temperature
        keep_probabilities[state_index] = keep_probability
        observed_changes.append(float(errors[state_index] - errors[state_index - 1]))

    return AlopexTrace(
        weights=weights,
        errors=errors,
        directions=directions,
        temperatures=temperatures,
        keep_probabilities=keep_probabilities,
        annealing_events=annealing_events,
    )


def illustrative_objective(weights: Array) -> float:
    """Smooth two-dimensional multi-well surface used only in the animation."""

    x_coord, y_coord = np.asarray(weights, dtype=np.float64)
    bowl = 0.055 * ((x_coord - 1.1) ** 2 + (y_coord + 0.7) ** 2)
    ripples = 0.34 * np.sin(1.45 * x_coord) ** 2 + 0.28 * np.sin(1.65 * y_coord) ** 2
    coupling = 0.10 * (1.0 + np.sin(0.72 * x_coord * y_coord))
    return float(bowl + ripples + coupling)


def illustrative_trace() -> AlopexTrace:
    """Return the fixed trajectory used by the loss-landscape scene."""

    return simulate_alopex(
        illustrative_objective,
        np.array([-3.25, 2.6], dtype=np.float64),
        delta=0.16,
        anneal_interval=12,
        initial_temperature=1_000.0,
        iterations=150,
        seed=1994,
    )
