from types import SimpleNamespace
import unittest

import torch
from torch import nn

from alopex_u.experiment_support import FlatFunctionalModel
from alopex_u.phase_b_support import (
    EVIDENCE_SEEDS,
    NoiseKey,
    PhaseBData,
    PhaseBObjective,
    TensorPool,
    active_parameter_mask,
    build_phase_b_model,
    keyed_standard_normal,
    precompute_phase_b_schedule,
)


def _config(**overrides):
    values = dict(
        regime="medium",
        optimizer="adamw",
        hidden_width=10,
        noise_std=0.02,
        quantization=2e-4,
        base_steps=9,
        continuation_steps=18,
        batch_size=4,
        verify_batch_size=5,
        probe_interval=8,
        probe_steps=(1, 9),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _pool(start, size, source):
    return TensorPool(
        inputs=torch.arange(size * 2, dtype=torch.float32).view(size, 1, 1, 2),
        labels=torch.arange(size) % 2,
        sample_ids=torch.arange(start, start + size, dtype=torch.int64),
        source_indices=torch.arange(size, dtype=torch.int64),
        source=source,
    )


def test_disjoint_pools_and_paired_schedules_are_precomputed_and_reproducible():
    data = PhaseBData(
        optimization=_pool(0, 13, "optimization"),
        verifier=_pool(100, 11, "verifier"),
        validation=_pool(200, 7, "validation"),
    )
    first = precompute_phase_b_schedule(_config(), data, seed=23)
    second = precompute_phase_b_schedule(_config(), data, seed=23)

    assert first.optimization_sample_hash == second.optimization_sample_hash
    assert first.verifier_sample_hash == second.verifier_sample_hash
    assert len(first.optimization_batches) == 18
    assert set(first.verifier_batches) == {1, 9}
    assert all(torch.equal(a, b) for a, b in zip(first.optimization_batches, second.optimization_batches))
    assert all(torch.unique(batch).numel() == len(batch) for batch in first.optimization_batches)
    assert all(torch.unique(batch).numel() == len(batch) for batch in first.verifier_batches.values())
    assert first.stream_seeds["optimization_schedule"] != first.stream_seeds["verifier_schedule"]
    assert not (
        set(data.optimization.sample_ids.tolist())
        & set(data.verifier.sample_ids.tolist())
    )


def test_overlapping_data_pool_ids_fail_fast():
    with unittest.TestCase().assertRaisesRegex(ValueError, "must be disjoint"):
        PhaseBData(
            optimization=_pool(0, 4, "optimization"),
            verifier=_pool(3, 4, "verifier"),
            validation=_pool(20, 4, "validation"),
        )


def test_keyed_noise_is_order_independent_and_uses_every_key_field():
    ids = torch.tensor([91, 17, 44, 8])
    key = NoiseKey(seed=11, step=9, event="probe", side="plus")
    values = keyed_standard_normal(key, ids)
    permutation = torch.tensor([2, 0, 3, 1])
    reordered = keyed_standard_normal(key, ids[permutation])

    assert torch.equal(reordered, values[permutation])
    assert torch.equal(values, keyed_standard_normal(key, ids))
    assert not torch.equal(
        values,
        keyed_standard_normal(NoiseKey(11, 9, "probe", "minus"), ids),
    )
    assert not torch.equal(
        values,
        keyed_standard_normal(NoiseKey(11, 10, "probe", "plus"), ids),
    )


class _ControlledClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(10, 28 * 28))

    def forward(self, inputs):
        logits = inputs.flatten(1) @ self.weight.T
        return logits, logits


def _cyclic_calibration_batch():
    inputs = torch.zeros(10, 1, 28, 28)
    labels = torch.arange(10)
    inputs[torch.arange(10), 0, labels, 0] = 1.0
    return inputs, labels


def test_cyclic_label_conflict_is_calibrated_and_negative_for_evidence_seeds():
    inputs, labels = _cyclic_calibration_batch()
    for seed in EVIDENCE_SEEDS:
        adapter = FlatFunctionalModel(_ControlledClassifier())
        theta0 = adapter.flatten()
        objective = PhaseBObjective(
            adapter,
            theta0,
            inputs,
            labels,
            _config(regime="conflict"),
            seed,
            torch.ones_like(theta0),
        )
        known = objective.known_gradient_evaluation(theta0, inputs, labels).gradient
        assert known is not None
        raw = objective._gradient_of_raw_hidden(theta0, inputs, labels)
        assert objective.initial_hidden_known_cosine < 0
        assert torch.allclose(
            objective.hidden_scale * raw.norm(), known.norm(), rtol=1e-5, atol=1e-7
        )
        losses = objective.per_example(theta0, inputs, labels)
        expected = torch.nn.functional.cross_entropy(
            losses.logits, (labels + 1) % 10, reduction="none"
        )
        assert torch.equal(losses.raw_hidden, expected)
        assert objective.weight == 0.5


def test_muon_mask_precedes_orthogonal_objective_and_excludes_biases():
    config = _config(regime="orthogonal", optimizer="muon", hidden_width=6)
    _, adapter, theta0, mask = build_phase_b_model(config, seed=11, device=torch.device("cpu"))
    inputs = torch.rand(16, 1, 28, 28, generator=torch.Generator().manual_seed(4))
    labels = torch.arange(16) % 10
    objective = PhaseBObjective(adapter, theta0, inputs, labels, config, 11, mask)
    known = objective.known_gradient_evaluation(theta0, inputs, labels).gradient
    gap = objective.exact_gap_gradient(theta0, inputs, labels)

    assert known is not None and gap is not None
    assert torch.count_nonzero(mask == 0) > 0
    assert torch.equal(gap[mask == 0], torch.zeros_like(gap[mask == 0]))
    active_dot = torch.dot(gap * mask, known * mask)
    assert abs(float(active_dot)) <= 2e-6 * float(gap.norm() * known.norm())


def test_noisy_objective_requires_key_and_has_a_noiseless_truth_path():
    inputs, labels = _cyclic_calibration_batch()
    adapter = FlatFunctionalModel(_ControlledClassifier())
    theta0 = adapter.flatten()
    config = _config(regime="noisy", hidden_width=10)
    objective = PhaseBObjective(adapter, theta0, inputs, labels, config, 11, torch.ones_like(theta0))

    with unittest.TestCase().assertRaisesRegex(ValueError, "sample_ids"):
        objective.per_example(theta0, inputs, labels, observed=True)
    truth = objective.per_example(theta0, inputs, labels)
    observed = objective.per_example(
        theta0,
        inputs,
        labels,
        observed=True,
        sample_ids=torch.arange(10),
        noise_key=NoiseKey(11, 1, "probe", "plus"),
    )
    assert not torch.equal(observed.complete, truth.complete)
    assert torch.equal(observed.known, truth.known)


def test_total_gradient_is_single_complete_backward_and_absent_for_nondifferentiable():
    inputs, labels = _cyclic_calibration_batch()
    adapter = FlatFunctionalModel(_ControlledClassifier())
    theta0 = adapter.flatten()
    medium = PhaseBObjective(
        adapter, theta0, inputs, labels, _config(regime="medium"), 11, torch.ones_like(theta0)
    )
    evaluation = medium.total_gradient_evaluation(theta0, inputs, labels)
    assert evaluation.gradient is not None

    nondiff = PhaseBObjective(
        adapter,
        theta0,
        inputs,
        labels,
        _config(regime="nondifferentiable"),
        11,
        torch.ones_like(theta0),
    )
    assert nondiff.total_gradient(theta0, inputs, labels) is None
    assert nondiff.exact_gap_gradient(theta0, inputs, labels) is None


def load_tests(loader, tests, pattern):
    """Let the dependency-light unittest runner execute the function tests."""

    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
