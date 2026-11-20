"""Data, objective, and gradient support for the Phase-B protocol.

This module intentionally does not depend on the Phase-A controller.  It keeps
the Phase-B paired-data schedule and black-box evaluator deterministic so that
running methods in a different order cannot change the experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.datasets import MNIST

from .experiment_support import FlatFunctionalModel, TinyMLP, find_data_root
from .gap_geometry import cosine

if TYPE_CHECKING:  # Avoid an import cycle while the protocol is being built.
    from .phase_b_protocol import PhaseBConfig


PHASE_B_REGIME_WEIGHTS: Mapping[str, float] = {
    "null": 0.0,
    "small": 0.05,
    "medium": 0.25,
    "strong": 1.0,
    "orthogonal": 0.25,
    "conflict": 0.5,
    "noisy": 0.25,
    "nondifferentiable": 0.25,
}

EVIDENCE_SEEDS = (11, 23, 37, 53, 71)
_DATA_PARTITION_SEED = 7_301
_TEST_PARTITION_SEED = 7_302
DATA_PARTITION_STREAM_IDS = {
    "mnist_train_partition": _DATA_PARTITION_SEED,
    "mnist_test_partition": _TEST_PARTITION_SEED,
}


def regime_weight(regime: str) -> float:
    """Return the predeclared Phase-B auxiliary-objective weight."""

    if regime == "conflicting":  # Read legacy metadata without reviving its objective.
        regime = "conflict"
    try:
        return PHASE_B_REGIME_WEIGHTS[regime]
    except KeyError as error:
        choices = ", ".join(PHASE_B_REGIME_WEIGHTS)
        raise ValueError(f"Unknown Phase-B regime {regime!r}; choose from {choices}") from error


def named_seed(seed: int, stream: str) -> int:
    """Derive a stable torch-compatible seed for a named RNG stream."""

    payload = f"alopex-u|phase_b_1|{int(seed)}|{stream}".encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    return value % (2**63 - 1)


def tensor_sha256(values: Tensor) -> str:
    """Hash tensor values in a device-independent representation."""

    value = values.detach().contiguous().cpu()
    header = f"{value.dtype}|{tuple(value.shape)}|".encode("ascii")
    return hashlib.sha256(header + value.numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class TensorPool:
    """One fixed data pool with source-qualified, globally unique sample IDs."""

    inputs: Tensor
    labels: Tensor
    sample_ids: Tensor
    source_indices: Tensor
    source: str

    def __post_init__(self) -> None:
        size = len(self.labels)
        if len(self.inputs) != size or len(self.sample_ids) != size or len(self.source_indices) != size:
            raise ValueError("inputs, labels, sample_ids, and source_indices must have equal length")
        if self.sample_ids.ndim != 1 or self.source_indices.ndim != 1:
            raise ValueError("sample IDs and source indices must be one-dimensional")
        if torch.unique(self.sample_ids).numel() != size:
            raise ValueError(f"{self.source} pool contains duplicate sample IDs")

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, local_indices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        indices = local_indices.to(device=self.labels.device, dtype=torch.long)
        ids = self.sample_ids.detach().cpu()[local_indices.detach().cpu()].to(self.labels.device)
        return self.inputs[indices], self.labels[indices], ids

    @property
    def id_hash(self) -> str:
        return tensor_sha256(self.sample_ids)


@dataclass(frozen=True)
class PhaseBData:
    """Disjoint optimization, fresh-verifier, and validation pools."""

    optimization: TensorPool
    verifier: TensorPool
    validation: TensorPool

    def __post_init__(self) -> None:
        pools = (self.optimization, self.verifier, self.validation)
        ids = [set(pool.sample_ids.detach().cpu().tolist()) for pool in pools]
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise ValueError("optimization, verifier, and validation pools must be disjoint")

    @property
    def pool_hashes(self) -> dict[str, str]:
        return {
            "optimization": self.optimization.id_hash,
            "verifier": self.verifier.id_hash,
            "validation": self.validation.id_hash,
        }


@dataclass(frozen=True)
class PhaseBSchedule:
    """Precomputed paired schedule shared by every method for one seed."""

    seed: int
    optimization_batches: tuple[Tensor, ...]
    verifier_batches: Mapping[int, Tensor]
    probe_steps: tuple[int, ...]
    stream_seeds: Mapping[str, int]
    optimization_sample_hash: str
    verifier_sample_hash: str

    def optimization_batch(self, step: int) -> Tensor:
        if not 1 <= step <= len(self.optimization_batches):
            raise IndexError(f"optimization step {step} is outside the precomputed schedule")
        return self.optimization_batches[step - 1]

    def verifier_batch(self, step: int) -> Tensor:
        try:
            return self.verifier_batches[step]
        except KeyError as error:
            raise KeyError(f"step {step} is not a predeclared probe step") from error


def _epoch_batches(
    pool_size: int,
    count: int,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[Tensor, ...]:
    if pool_size < 1 or count < 1 or batch_size < 1:
        raise ValueError("pool size, batch count, and batch size must be positive")
    if pool_size < batch_size:
        raise ValueError(
            f"pool size {pool_size} is smaller than requested batch size {batch_size}"
        )
    batches: list[Tensor] = []
    while len(batches) < count:
        permutation = torch.randperm(pool_size, generator=generator)
        full_batches = pool_size // batch_size
        for batch_index in range(full_batches):
            start = batch_index * batch_size
            batches.append(permutation[start : start + batch_size].clone())
            if len(batches) == count:
                break
    return tuple(batches)


def _config_probe_steps(config: Any) -> tuple[int, ...]:
    configured = getattr(config, "probe_steps", None)
    if configured is not None:
        return tuple(int(step) for step in configured)
    base_steps = int(getattr(config, "base_steps", 120))
    interval = int(getattr(config, "probe_interval", 8))
    return tuple(range(1, base_steps + 1, interval))


def precompute_phase_b_schedule(
    config: PhaseBConfig | Any,
    data: PhaseBData,
    seed: int,
) -> PhaseBSchedule:
    """Build all data choices before any optimizer method is run.

    Optimization batches cover the compute-matched continuation (twice the
    Phase-B base-step count by default).  A separate named stream produces the
    verifier schedule, so changes to probing or controls cannot perturb the
    training order.
    """

    base_steps = int(getattr(config, "base_steps", 120))
    continuation_steps = int(getattr(config, "continuation_steps", 2 * base_steps))
    batch_size = int(getattr(config, "batch_size", 128))
    verify_batch_size = int(getattr(config, "verify_batch_size", 256))
    probe_steps = _config_probe_steps(config)
    streams = {
        name: named_seed(seed, name)
        for name in (
            "initialization",
            "optimization_schedule",
            "verifier_schedule",
            "probe_basis",
            "objective",
            "noise",
            "random_control",
            "shuffled_control",
        )
    }
    train_generator = torch.Generator().manual_seed(streams["optimization_schedule"])
    verify_generator = torch.Generator().manual_seed(streams["verifier_schedule"])
    optimization_batches = _epoch_batches(
        len(data.optimization), continuation_steps, batch_size, train_generator
    )
    verifier_values = _epoch_batches(
        len(data.verifier), len(probe_steps), verify_batch_size, verify_generator
    )
    verifier_batches = dict(zip(probe_steps, verifier_values))

    optimization_ids = torch.cat(
        [data.optimization.sample_ids[indices] for indices in optimization_batches]
    )
    verifier_ids = torch.cat(
        [data.verifier.sample_ids[verifier_batches[step]] for step in probe_steps]
    )
    return PhaseBSchedule(
        seed=int(seed),
        optimization_batches=optimization_batches,
        verifier_batches=verifier_batches,
        probe_steps=probe_steps,
        stream_seeds=streams,
        optimization_sample_hash=tensor_sha256(optimization_ids),
        verifier_sample_hash=tensor_sha256(verifier_ids),
    )


def _source_qualified_ids(source: str, indices: Tensor) -> Tensor:
    # MNIST has fewer than 2**32 examples.  The high word prevents train/test
    # numeric indices from looking like an overlap in audit code.
    source_code = {"mnist_train": 1, "mnist_test": 2}.get(source)
    if source_code is None:
        digest = hashlib.blake2b(source.encode("utf-8"), digest_size=4).digest()
        source_code = int.from_bytes(digest, "little") & 0x7FFF_FFFF
    return indices.to(torch.int64) + source_code * 2**32


def load_phase_b_mnist(config: PhaseBConfig | Any, device: torch.device) -> PhaseBData:
    """Load MNIST into fixed disjoint pools, independent of experiment seed."""

    root = find_data_root(getattr(config, "data_root", None))
    download = bool(getattr(config, "download", True))
    train_set = MNIST(root=str(root), train=True, download=download)
    test_set = MNIST(root=str(root), train=False, download=download)
    optimization_size = int(getattr(config, "optimization_size", 10_000))
    verifier_size = int(getattr(config, "verifier_size", 2_000))
    validation_size = int(getattr(config, "validation_size", 5_000))
    if optimization_size + verifier_size > len(train_set):
        raise ValueError("optimization_size + verifier_size exceeds the MNIST train set")
    if validation_size > len(test_set):
        raise ValueError("validation_size exceeds the MNIST test set")

    train_order = torch.randperm(
        len(train_set), generator=torch.Generator().manual_seed(_DATA_PARTITION_SEED)
    )
    test_order = torch.randperm(
        len(test_set), generator=torch.Generator().manual_seed(_TEST_PARTITION_SEED)
    )
    optimization_ids = train_order[:optimization_size]
    verifier_ids = train_order[optimization_size : optimization_size + verifier_size]
    validation_ids = test_order[:validation_size]

    def train_pool(indices: Tensor, source: str) -> TensorPool:
        return TensorPool(
            inputs=train_set.data[indices].float().div(255.0).unsqueeze(1).to(device),
            labels=train_set.targets[indices].to(device),
            sample_ids=_source_qualified_ids("mnist_train", indices),
            source_indices=indices,
            source=source,
        )

    validation = TensorPool(
        inputs=test_set.data[validation_ids].float().div(255.0).unsqueeze(1).to(device),
        labels=test_set.targets[validation_ids].to(device),
        sample_ids=_source_qualified_ids("mnist_test", validation_ids),
        source_indices=validation_ids,
        source="validation",
    )
    return PhaseBData(
        optimization=train_pool(optimization_ids, "optimization"),
        verifier=train_pool(verifier_ids, "verifier"),
        validation=validation,
    )


def active_parameter_mask(adapter: FlatFunctionalModel, optimizer: str) -> Tensor:
    """Return the correction/objective mask selected before objective creation.

    AdamW uses every parameter.  Muon residual corrections and the synthetic
    orthogonal objective are restricted to true matrix parameters; vector
    biases continue to be handled only by the base optimizer.
    """

    theta = adapter.flatten()
    if optimizer.lower() == "adamw":
        return torch.ones_like(theta)
    if optimizer.lower() != "muon":
        raise ValueError(f"Unsupported Phase-B optimizer {optimizer!r}")
    pieces = [
        torch.ones(shape.numel(), device=theta.device, dtype=theta.dtype)
        if len(shape) == 2
        else torch.zeros(shape.numel(), device=theta.device, dtype=theta.dtype)
        for shape in adapter.shapes
    ]
    mask = torch.cat(pieces)
    if not torch.any(mask):
        raise ValueError("Muon requires at least one matrix parameter")
    return mask


def build_phase_b_model(
    config: PhaseBConfig | Any,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, FlatFunctionalModel, Tensor, Tensor]:
    """Create paired initial weights and the optimizer-specific active mask."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(named_seed(seed, "initialization"))
        model = TinyMLP(int(getattr(config, "hidden_width", 16)))
    model = model.to(device)
    adapter = FlatFunctionalModel(model)
    theta0 = adapter.flatten().to(device)
    mask = active_parameter_mask(adapter, str(getattr(config, "optimizer", "adamw")))
    return model, adapter, theta0, mask


@dataclass(frozen=True)
class NoiseKey:
    seed: int
    step: int
    event: str
    side: str


def keyed_standard_normal(
    key: NoiseKey,
    sample_ids: Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return deterministic per-sample Gaussian noise for an evaluator call."""

    stream_seed = named_seed(key.seed, "noise")
    values: list[float] = []
    for sample_id in sample_ids.detach().cpu().reshape(-1).tolist():
        payload = (
            f"alopex-u|phase_b_1|noise|{stream_seed}|{key.step}|{key.event}|"
            f"{key.side}|{int(sample_id)}"
        ).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=16).digest()
        first = int.from_bytes(digest[:8], "little")
        second = int.from_bytes(digest[8:], "little")
        # Map into open (0, 1), then use a deterministic Box-Muller transform.
        u1 = (first + 0.5) / 2**64
        u2 = (second + 0.5) / 2**64
        values.append(math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))
    target_device = device if device is not None else sample_ids.device
    return torch.tensor(values, device=target_device, dtype=dtype).view(sample_ids.shape)


@dataclass(frozen=True)
class PerExampleLosses:
    known: Tensor
    raw_hidden: Tensor
    hidden: Tensor
    weighted_hidden: Tensor
    complete: Tensor
    logits: Tensor

    def means(self) -> dict[str, float]:
        return {
            "known_loss": float(self.known.detach().mean().item()),
            "raw_hidden_loss": float(self.raw_hidden.detach().mean().item()),
            "hidden_loss": float(self.hidden.detach().mean().item()),
            "weighted_hidden_loss": float(self.weighted_hidden.detach().mean().item()),
            "complete_loss": float(self.complete.detach().mean().item()),
        }


@dataclass(frozen=True)
class GradientEvaluation:
    gradient: Tensor | None
    losses: PerExampleLosses

    @property
    def metrics(self) -> dict[str, float]:
        return self.losses.means()


class PhaseBObjective:
    """Controlled complete objective with a keyed black-box observation path."""

    def __init__(
        self,
        adapter: FlatFunctionalModel,
        theta0: Tensor,
        calibration_x: Tensor,
        calibration_y: Tensor,
        config: PhaseBConfig | Any,
        seed: int,
        active_mask: Tensor,
    ) -> None:
        self.adapter = adapter
        self.regime = str(getattr(config, "regime", "medium"))
        if self.regime == "conflicting":
            self.regime = "conflict"
        self.weight = regime_weight(self.regime)
        self.seed = int(seed)
        self.noise_std = float(getattr(config, "noise_std", 2e-2))
        self.quantization = float(getattr(config, "quantization", 2e-4))
        if self.quantization <= 0:
            raise ValueError("quantization must be positive")
        if active_mask.shape != theta0.shape:
            raise ValueError("active_mask must have the flattened parameter shape")
        self.active_mask = active_mask.to(device=theta0.device, dtype=theta0.dtype)
        active_rank = int(torch.count_nonzero(self.active_mask).item())
        if active_rank < 2:
            raise ValueError("the Phase-B objective requires at least two active parameters")
        self.differentiable = self.regime != "nondifferentiable"
        self.hidden_scale = 1.0
        self.target_theta: Tensor | None = None

        projection_generator = torch.Generator().manual_seed(named_seed(seed, "objective"))
        projection = torch.randn(
            28 * 28,
            int(getattr(config, "hidden_width", 16)),
            generator=projection_generator,
            dtype=theta0.dtype,
        )
        self.projection = projection.to(theta0.device) / math.sqrt(28 * 28)

        known_gradient = self._gradient_of_known(theta0, calibration_x, calibration_y)
        known_active = known_gradient * self.active_mask
        if self.regime == "orthogonal":
            raw = torch.randn(
                theta0.shape,
                generator=projection_generator,
                dtype=theta0.dtype,
                device="cpu",
            ).to(theta0.device)
            raw.mul_(self.active_mask)
            denominator = known_active.square().sum()
            if denominator > 1e-20:
                raw -= torch.dot(raw, known_active) / denominator * known_active
            raw.mul_(self.active_mask)
            raw_norm = raw.norm()
            known_norm = known_active.norm()
            if raw_norm <= 1e-12 or known_norm <= 1e-12:
                raise ValueError("cannot construct an orthogonal objective from a zero-rank gradient")
            desired = raw / raw_norm * known_norm
            self.target_theta = theta0.detach() - desired
            self.initial_hidden_known_cosine = cosine(known_active, desired)
        elif self.regime != "null":
            raw_gradient = self._gradient_of_raw_hidden(theta0, calibration_x, calibration_y)
            raw_active = raw_gradient * self.active_mask
            raw_norm = raw_active.norm()
            known_norm = known_active.norm()
            if raw_norm <= 1e-12 or known_norm <= 1e-12:
                raise ValueError("cannot calibrate a hidden objective with a zero gradient")
            self.hidden_scale = float((known_norm / raw_norm).item())
            if self.regime == "conflict":
                initial_cosine = cosine(known_active, raw_active)
                if not math.isfinite(initial_cosine) or initial_cosine >= 0.0:
                    raise ValueError(
                        "cyclic-label conflict must have a negative initial hidden/known cosine; "
                        f"seed {seed} produced {initial_cosine:.6g}"
                    )
                self.initial_hidden_known_cosine = initial_cosine
            else:
                self.initial_hidden_known_cosine = cosine(known_active, raw_active)
        else:
            self.initial_hidden_known_cosine = float("nan")

    def _model_values(self, theta: Tensor, inputs: Tensor) -> tuple[Tensor, Tensor]:
        return self.adapter.forward(theta, inputs)

    def _raw_hidden_per_example(
        self,
        theta: Tensor,
        inputs: Tensor,
        labels: Tensor,
        logits: Tensor | None = None,
        hidden: Tensor | None = None,
    ) -> Tensor:
        if self.regime == "null":
            return theta.sum().mul(0.0).expand(len(labels))
        if logits is None or hidden is None:
            logits, hidden = self._model_values(theta, inputs)
        if self.regime == "conflict":
            return F.cross_entropy(logits, (labels + 1) % 10, reduction="none")
        if self.regime == "orthogonal":
            assert self.target_theta is not None
            value = 0.5 * ((theta - self.target_theta) * self.active_mask).square().sum()
            return value.expand(len(labels))
        target = torch.tanh(inputs.flatten(1) @ self.projection)
        return (hidden - target).square().mean(dim=1)

    def per_example(
        self,
        theta: Tensor,
        inputs: Tensor,
        labels: Tensor,
        *,
        observed: bool = False,
        sample_ids: Tensor | None = None,
        noise_key: NoiseKey | None = None,
    ) -> PerExampleLosses:
        logits, hidden_values = self._model_values(theta, inputs)
        known = F.cross_entropy(logits, labels, reduction="none")
        raw_hidden = self._raw_hidden_per_example(
            theta, inputs, labels, logits=logits, hidden=hidden_values
        )
        hidden = self.hidden_scale * raw_hidden
        if self.regime == "nondifferentiable":
            hidden = torch.round(hidden / self.quantization) * self.quantization
        weighted_hidden = self.weight * hidden
        complete = known + weighted_hidden
        if observed and self.regime == "noisy":
            if sample_ids is None or noise_key is None:
                raise ValueError("noisy observations require sample_ids and a NoiseKey")
            if sample_ids.numel() != complete.numel():
                raise ValueError("sample_ids must identify every per-example loss")
            complete = complete + self.noise_std * keyed_standard_normal(
                noise_key, sample_ids, device=complete.device, dtype=complete.dtype
            ).reshape_as(complete)
        return PerExampleLosses(
            known=known,
            raw_hidden=raw_hidden,
            hidden=hidden,
            weighted_hidden=weighted_hidden,
            complete=complete,
            logits=logits,
        )

    def _gradient_of_known(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> Tensor:
        variable = theta.detach().requires_grad_(True)
        logits, _ = self._model_values(variable, inputs)
        loss = F.cross_entropy(logits, labels)
        return torch.autograd.grad(loss, variable)[0].detach()

    def _gradient_of_raw_hidden(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> Tensor:
        variable = theta.detach().requires_grad_(True)
        logits, hidden = self._model_values(variable, inputs)
        raw = self._raw_hidden_per_example(
            variable, inputs, labels, logits=logits, hidden=hidden
        ).mean()
        return torch.autograd.grad(raw, variable)[0].detach()

    def known_gradient_evaluation(
        self, theta: Tensor, inputs: Tensor, labels: Tensor
    ) -> GradientEvaluation:
        variable = theta.detach().requires_grad_(True)
        losses = self.per_example(variable, inputs, labels)
        gradient = torch.autograd.grad(losses.known.mean(), variable)[0]
        return GradientEvaluation(gradient.detach(), losses)

    def total_gradient_evaluation(
        self, theta: Tensor, inputs: Tensor, labels: Tensor
    ) -> GradientEvaluation:
        """Compute the full-gradient oracle in one forward/backward pass.

        The non-differentiable regime deliberately has no full-gradient oracle;
        its losses are still returned for diagnostics.
        """

        variable = theta.detach().requires_grad_(True)
        losses = self.per_example(variable, inputs, labels)
        if not self.differentiable:
            return GradientEvaluation(None, losses)
        gradient = torch.autograd.grad(losses.complete.mean(), variable)[0]
        return GradientEvaluation(gradient.detach(), losses)

    def known_gradient(
        self, theta: Tensor, inputs: Tensor, labels: Tensor
    ) -> tuple[Tensor, float]:
        evaluation = self.known_gradient_evaluation(theta, inputs, labels)
        assert evaluation.gradient is not None
        return evaluation.gradient, evaluation.metrics["known_loss"]

    def total_gradient(
        self, theta: Tensor, inputs: Tensor, labels: Tensor
    ) -> tuple[Tensor, dict[str, float]] | None:
        evaluation = self.total_gradient_evaluation(theta, inputs, labels)
        if evaluation.gradient is None:
            return None
        return evaluation.gradient, evaluation.metrics

    def exact_gap_gradient(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> Tensor | None:
        if not self.differentiable:
            return None
        if self.weight == 0.0:
            return torch.zeros_like(theta)
        variable = theta.detach().requires_grad_(True)
        losses = self.per_example(variable, inputs, labels)
        gradient = torch.autograd.grad(losses.weighted_hidden.mean(), variable)[0]
        return gradient.detach()

    @torch.no_grad()
    def evaluate(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> dict[str, float]:
        losses = self.per_example(theta, inputs, labels)
        metrics = losses.means()
        metrics["accuracy"] = float(
            (losses.logits.argmax(dim=1) == labels).float().mean().item()
        )
        return metrics


# Clear aliases for callers that prefer "build" terminology.
build_phase_b_schedule = precompute_phase_b_schedule
PhaseBHiddenObjective = PhaseBObjective


__all__ = [
    "EVIDENCE_SEEDS",
    "DATA_PARTITION_STREAM_IDS",
    "GradientEvaluation",
    "NoiseKey",
    "PHASE_B_REGIME_WEIGHTS",
    "PerExampleLosses",
    "PhaseBData",
    "PhaseBHiddenObjective",
    "PhaseBObjective",
    "PhaseBSchedule",
    "TensorPool",
    "active_parameter_mask",
    "build_phase_b_model",
    "build_phase_b_schedule",
    "keyed_standard_normal",
    "load_phase_b_mnist",
    "named_seed",
    "precompute_phase_b_schedule",
    "regime_weight",
    "tensor_sha256",
]
