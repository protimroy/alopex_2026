"""Small MNIST benchmark and controlled hidden objectives."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call
from torchvision.datasets import MNIST

from .protocol import ExperimentConfig, lambda_for


class TinyMLP(nn.Module):
    def __init__(self, hidden_width: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden_width)
        self.fc2 = nn.Linear(hidden_width, 10)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        hidden = torch.tanh(self.fc1(inputs.flatten(1)))
        return self.fc2(hidden), hidden


class FlatFunctionalModel:
    """Functional parameter-vector view without mutating the module."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        named = list(model.named_parameters())
        self.names = [name for name, _ in named]
        self.shapes = [value.shape for _, value in named]
        self.sizes = [value.numel() for _, value in named]

    def flatten(self) -> Tensor:
        return torch.cat([value.detach().reshape(-1) for value in self.model.parameters()])

    def parameter_dict(self, flat: Tensor) -> dict[str, Tensor]:
        pieces = flat.split(self.sizes)
        return {name: piece.view(shape) for name, shape, piece in zip(self.names, self.shapes, pieces)}

    def forward(self, flat: Tensor, inputs: Tensor) -> tuple[Tensor, Tensor]:
        return functional_call(self.model, self.parameter_dict(flat), (inputs,))


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def find_data_root(configured: str | None = None) -> Path:
    if configured:
        return Path(configured).expanduser().resolve()
    candidates = [Path("data"), Path("../data"), Path("../../data"), Path("../../../data")]
    for candidate in candidates:
        if (candidate / "MNIST" / "raw").exists():
            return candidate.resolve()
    return Path("data").resolve()


def load_mnist_tensors(config: ExperimentConfig, device: torch.device) -> tuple[Tensor, ...]:
    root = find_data_root(config.data_root)
    train_set = MNIST(root=str(root), train=True, download=config.download)
    test_set = MNIST(root=str(root), train=False, download=config.download)
    generator = torch.Generator().manual_seed(7_301)
    train_ids = torch.randperm(len(train_set), generator=generator)[: config.train_size]
    val_ids = torch.randperm(len(test_set), generator=generator)[: config.validation_size]
    train_x = train_set.data[train_ids].float().div_(255.0).unsqueeze(1).to(device)
    train_y = train_set.targets[train_ids].to(device)
    val_x = test_set.data[val_ids].float().div_(255.0).unsqueeze(1).to(device)
    val_y = test_set.targets[val_ids].to(device)
    return train_x, train_y, val_x, val_y


class HiddenObjective:
    """Scalar hidden evaluator; its gradient is used only by diagnostics/oracle."""

    differentiable: bool

    def __init__(
        self,
        adapter: FlatFunctionalModel,
        theta0: Tensor,
        calibration_x: Tensor,
        calibration_y: Tensor,
        known_gradient: Tensor,
        config: ExperimentConfig,
        seed: int,
    ) -> None:
        self.adapter = adapter
        self.regime = config.regime
        self.weight = lambda_for(config.regime)
        self.noise_std = config.noise_std
        self.quantization = config.quantization
        self.differentiable = config.regime != "nondifferentiable"
        cpu_generator = torch.Generator().manual_seed(seed + 91_003)
        projection = torch.randn(28 * 28, config.hidden_width, generator=cpu_generator)
        self.projection = projection.to(theta0.device) / math.sqrt(28 * 28)
        self.noise_generator = torch.Generator().manual_seed(seed + 44_021)
        self.target_theta: Tensor | None = None
        self.scale = 1.0

        if config.regime == "orthogonal":
            raw = torch.randn(theta0.shape, generator=cpu_generator).to(theta0.device)
            base_unit = known_gradient / (known_gradient.norm() + 1e-12)
            raw -= torch.dot(raw, base_unit) * base_unit
            desired = raw / (raw.norm() + 1e-12) * known_gradient.norm()
            self.target_theta = theta0.detach() - desired
        elif config.regime not in {"aligned", "conflicting"}:
            probe_theta = theta0.detach().requires_grad_(True)
            raw_hidden = self._raw_representation(probe_theta, calibration_x)
            raw_gradient = torch.autograd.grad(raw_hidden, probe_theta)[0]
            self.scale = float((known_gradient.norm() / (raw_gradient.norm() + 1e-12)).item())

    def _raw_representation(self, theta: Tensor, inputs: Tensor) -> Tensor:
        _, hidden = self.adapter.forward(theta, inputs)
        target = torch.tanh(inputs.flatten(1) @ self.projection)
        return F.mse_loss(hidden, target)

    def _components_with_logits(
        self, theta: Tensor, inputs: Tensor, labels: Tensor, observed: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        logits, hidden = self.adapter.forward(theta, inputs)
        known = F.cross_entropy(logits, labels)
        if self.regime == "aligned":
            hidden_value = known
        elif self.regime == "conflicting":
            hidden_value = -known
        elif self.regime == "orthogonal":
            assert self.target_theta is not None
            hidden_value = 0.5 * (theta - self.target_theta).square().sum()
        else:
            target = torch.tanh(inputs.flatten(1) @ self.projection)
            hidden_value = self.scale * F.mse_loss(hidden, target)
            if self.regime == "nondifferentiable":
                hidden_value = torch.round(hidden_value / self.quantization) * self.quantization
        complete = known + self.weight * hidden_value
        if observed and self.regime == "noisy":
            noise = torch.randn((), generator=self.noise_generator).to(complete.device)
            complete = complete + self.noise_std * noise
        return known, hidden_value, complete, logits

    def components(
        self, theta: Tensor, inputs: Tensor, labels: Tensor, observed: bool = False
    ) -> tuple[Tensor, Tensor, Tensor]:
        known, hidden, complete, _ = self._components_with_logits(
            theta, inputs, labels, observed
        )
        return known, hidden, complete

    def known_gradient(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> tuple[Tensor, float]:
        variable = theta.detach().requires_grad_(True)
        logits, _ = self.adapter.forward(variable, inputs)
        loss = F.cross_entropy(logits, labels)
        gradient = torch.autograd.grad(loss, variable)[0]
        return gradient.detach(), float(loss.detach().item())

    def exact_gap_gradient(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> Tensor | None:
        if self.regime == "nondifferentiable":
            return None
        if self.weight == 0.0:
            return torch.zeros_like(theta)
        variable = theta.detach().requires_grad_(True)
        _, hidden, _ = self.components(variable, inputs, labels, observed=False)
        gap = torch.autograd.grad(self.weight * hidden, variable)[0]
        return gap.detach()

    @torch.no_grad()
    def evaluate(self, theta: Tensor, inputs: Tensor, labels: Tensor) -> dict[str, float]:
        known, hidden, complete, logits = self._components_with_logits(
            theta, inputs, labels, observed=False
        )
        return {
            "known_loss": float(known.item()),
            "hidden_loss": float(hidden.item()),
            "complete_loss": float(complete.item()),
            "accuracy": float((logits.argmax(1) == labels).float().mean().item()),
        }
