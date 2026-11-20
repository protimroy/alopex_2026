from __future__ import annotations

import numpy as np
import pytest

from alopex_sim import (
    annealed_temperature,
    keep_direction_probability,
    local_correlation,
    negative_step_probability,
    simulate_alopex,
)


def sphere(weights: np.ndarray) -> float:
    return float(np.dot(weights, weights))


def test_local_correlation_preserves_coordinate_signs() -> None:
    result = local_correlation(np.array([0.2, -0.2]), -3.0)
    np.testing.assert_allclose(result, np.array([-0.6, 0.6]))


def test_boltzmann_negative_step_probability_matches_equation_three() -> None:
    correlations = np.array([-2.0, 0.0, 2.0])
    result = negative_step_probability(correlations, temperature=1.0)
    assert result[0] < 0.5
    assert result[1] == pytest.approx(0.5)
    assert result[2] > 0.5
    assert np.all((result >= 0.0) & (result <= 1.0))


def test_improvement_favors_keep_and_worsening_favors_flip() -> None:
    improving = keep_direction_probability(delta_error=-1.0, delta=0.1, temperature=0.05)
    worsening = keep_direction_probability(delta_error=1.0, delta=0.1, temperature=0.05)
    assert improving > 0.5
    assert worsening < 0.5
    assert improving == pytest.approx(1.0 - worsening)


def test_high_temperature_approaches_random_choice() -> None:
    probability = keep_direction_probability(delta_error=-100.0, delta=0.1, temperature=1e12)
    assert probability == pytest.approx(0.5, abs=1e-10)


def test_equation_six_c_temperature() -> None:
    changes = np.array([-1.0, 2.0, -3.0, 4.0])
    assert annealed_temperature(0.2, changes) == pytest.approx(0.5)


def test_temperature_updates_after_each_complete_window() -> None:
    trace = simulate_alopex(
        sphere,
        np.array([1.0, -0.5]),
        delta=0.05,
        anneal_interval=3,
        initial_temperature=1000.0,
        iterations=10,
        seed=7,
    )
    assert np.flatnonzero(trace.annealing_events).tolist() == [4, 7, 10]
    assert np.all(trace.temperatures[:4] == 1000.0)
    assert np.all(trace.temperatures[4:] > 0.0)


def test_seeded_simulation_is_deterministic_and_well_formed() -> None:
    kwargs = dict(
        objective=sphere,
        initial_weights=np.array([1.5, -0.75, 0.25]),
        delta=0.03,
        anneal_interval=5,
        initial_temperature=1000.0,
        iterations=40,
        seed=42,
    )
    first = simulate_alopex(**kwargs)
    second = simulate_alopex(**kwargs)

    np.testing.assert_array_equal(first.weights, second.weights)
    np.testing.assert_array_equal(first.errors, second.errors)
    np.testing.assert_array_equal(first.directions, second.directions)
    assert first.weights.shape == (41, 3)
    assert first.errors.shape == (41,)
    assert first.keep_probabilities.shape == (41,)
    assert np.all(np.isfinite(first.weights))
    assert np.all(np.isfinite(first.errors))
    assert np.all(np.isfinite(first.temperatures))
    finite_probabilities = first.keep_probabilities[np.isfinite(first.keep_probabilities)]
    assert np.all((finite_probabilities >= 0.0) & (finite_probabilities <= 1.0))
