"""Independent fp64 math checks for the v59 forward-credit engines.

These tests intentionally rederive the equations instead of reusing the v59
implementation.  They are an oracle for sign, normalization, trace reset, and
the block-Jacobian recurrence.
"""

from __future__ import annotations

import copy
import math
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F


DTYPE = torch.float64


def cosine_gain(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    actual = actual.reshape(-1)
    reference = reference.reshape(-1)
    cosine = F.cosine_similarity(actual, reference, dim=0).item()
    gain = (actual @ reference / reference.square().sum()).item()
    return cosine, gain


class TinyBlockRNN(nn.Module):
    """Small block RNN with the same recurrence and memoryless mixer as v59."""

    def __init__(self, vocab: int = 5, blocks: int = 2, block_size: int = 3, mix: int = 4):
        super().__init__()
        self.vocab = vocab
        self.blocks = blocks
        self.block_size = block_size
        self.hidden = blocks * block_size
        self.W_in = nn.ParameterList(
            [nn.Parameter(torch.randn(block_size, vocab, dtype=DTYPE) * 0.12) for _ in range(blocks)]
        )
        self.W_rec = nn.ParameterList(
            [nn.Parameter(torch.randn(block_size, block_size, dtype=DTYPE) * 0.12) for _ in range(blocks)]
        )
        self.b_h = nn.ParameterList(
            [nn.Parameter(torch.randn(block_size, dtype=DTYPE) * 0.03) for _ in range(blocks)]
        )
        self.M = nn.Parameter(torch.randn(mix, self.hidden, dtype=DTYPE) * 0.12)
        self.b_mix = nn.Parameter(torch.randn(mix, dtype=DTYPE) * 0.03)
        self.W_out = nn.Parameter(torch.randn(vocab, mix, dtype=DTYPE) * 0.12)
        self.b_out = nn.Parameter(torch.randn(vocab, dtype=DTYPE) * 0.03)
        self.register_buffer("alphas", torch.tensor([1.0 / (2**i) for i in range(blocks)], dtype=DTYPE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps = x.shape
        states = [torch.zeros(batch, self.block_size, dtype=DTYPE, device=x.device) for _ in range(self.blocks)]
        logits = []
        for t in range(steps):
            next_states = []
            for block in range(self.blocks):
                old = states[block]
                a = self.W_in[block][:, x[:, t]].T + old @ self.W_rec[block].T + self.b_h[block]
                candidate = torch.tanh(a)
                alpha = self.alphas[block]
                next_states.append((1.0 - alpha) * old + alpha * candidate)
            states = next_states
            hidden = torch.cat(states, dim=-1)
            mixed = torch.tanh(hidden @ self.M.T + self.b_mix)
            logits.append(mixed @ self.W_out.T + self.b_out)
        return torch.stack(logits, dim=1)


@torch.no_grad()
def manual_block_improvement_signals(
    model: TinyBlockRNN, x: torch.Tensor, y: torch.Tensor
) -> tuple[dict[str, torch.Tensor | list[torch.Tensor]], list[tuple[torch.Tensor, ...]]]:
    """Exact block-local RTRL signals, in the negative-gradient direction.

    For every parameter family, E has shape [batch, hidden_output, parameter].
    E_0 is created here, so no trace can leak between independent batches.
    """

    batch, steps = x.shape
    d, vocab = model.block_size, model.vocab
    states = [torch.zeros(batch, d, dtype=DTYPE, device=x.device) for _ in range(model.blocks)]
    e_in = [torch.zeros(batch, d, d * vocab, dtype=DTYPE) for _ in range(model.blocks)]
    e_rec = [torch.zeros(batch, d, d * d, dtype=DTYPE) for _ in range(model.blocks)]
    e_bias = [torch.zeros(batch, d, d, dtype=DTYPE) for _ in range(model.blocks)]
    first_traces: list[tuple[torch.Tensor, ...]] = []
    signals: dict[str, torch.Tensor | list[torch.Tensor]] = {
        "W_in": [torch.zeros_like(weight) for weight in model.W_in],
        "W_rec": [torch.zeros_like(weight) for weight in model.W_rec],
        "b_h": [torch.zeros_like(bias) for bias in model.b_h],
        "M": torch.zeros_like(model.M),
        "b_mix": torch.zeros_like(model.b_mix),
        "W_out": torch.zeros_like(model.W_out),
        "b_out": torch.zeros_like(model.b_out),
    }
    eye = torch.eye(d, dtype=DTYPE)

    for t in range(steps):
        next_states = []
        for block in range(model.blocks):
            old = states[block]
            token = x[:, t]
            a = model.W_in[block][:, token].T + old @ model.W_rec[block].T + model.b_h[block]
            candidate = torch.tanh(a)
            derivative = 1.0 - candidate.square()
            alpha = model.alphas[block]
            new = (1.0 - alpha) * old + alpha * candidate

            # J_t = (1-alpha) I + alpha diag(phi'(a_t)) W_rec.
            jacobian = (1.0 - alpha) * eye[None] + alpha * derivative[:, :, None] * model.W_rec[block][None]
            local_in = torch.zeros(batch, d, d * vocab, dtype=DTYPE)
            local_rec = torch.zeros(batch, d, d * d, dtype=DTYPE)
            for sample in range(batch):
                for row in range(d):
                    local_in[sample, row, row * vocab + int(token[sample])] = 1.0
                    local_rec[sample, row, row * d : (row + 1) * d] = old[sample]
            local_bias = eye[None].expand(batch, -1, -1)
            e_in[block] = jacobian @ e_in[block] + alpha * derivative[:, :, None] * local_in
            e_rec[block] = jacobian @ e_rec[block] + alpha * derivative[:, :, None] * local_rec
            e_bias[block] = jacobian @ e_bias[block] + alpha * derivative[:, :, None] * local_bias
            next_states.append(new)

        states = next_states
        if t == 0:
            first_traces = [
                (e_in[b].clone(), e_rec[b].clone(), e_bias[b].clone()) for b in range(model.blocks)
            ]
        hidden = torch.cat(states, dim=-1)
        mixed = torch.tanh(hidden @ model.M.T + model.b_mix)
        logits = mixed @ model.W_out.T + model.b_out
        target = F.one_hot(y[:, t], model.vocab).to(DTYPE)
        error = target - logits.softmax(dim=-1)
        q_mix = (error @ model.W_out) * (1.0 - mixed.square())
        q_hidden = q_mix @ model.M
        scale = 1.0 / (batch * steps)

        signals["W_out"].add_(error.T @ mixed, alpha=scale)  # type: ignore[union-attr]
        signals["b_out"].add_(error.sum(dim=0), alpha=scale)  # type: ignore[union-attr]
        signals["M"].add_(q_mix.T @ hidden, alpha=scale)  # type: ignore[union-attr]
        signals["b_mix"].add_(q_mix.sum(dim=0), alpha=scale)  # type: ignore[union-attr]
        for block in range(model.blocks):
            q_block = q_hidden[:, block * d : (block + 1) * d]
            signals["W_in"][block].add_(torch.einsum("bi,bip->p", q_block, e_in[block]).view(d, vocab), alpha=scale)  # type: ignore[index]
            signals["W_rec"][block].add_(torch.einsum("bi,bip->p", q_block, e_rec[block]).view(d, d), alpha=scale)  # type: ignore[index]
            signals["b_h"][block].add_(torch.einsum("bi,bip->p", q_block, e_bias[block]), alpha=scale)  # type: ignore[index]
    return signals, first_traces


def sylvester_hadamard(n: int) -> torch.Tensor:
    if n <= 0 or n & (n - 1):
        raise ValueError("Hadamard width must be a power of two")
    h = torch.ones(1, 1, dtype=DTYPE)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h


def plain_rnn_base_and_factorized_tangent(
    W_in: torch.Tensor,
    W_rec: torch.Tensor,
    b_h: torch.Tensor,
    W_out: torch.Tensor,
    b_out: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    directions: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Return per-sequence directional loss derivatives using s*u tangents."""

    k, batch, steps, hidden = directions.shape
    state = torch.zeros(batch, hidden, dtype=DTYPE)
    tangent = torch.zeros(k, batch, hidden, dtype=DTYPE)
    responses = torch.zeros(k, batch, dtype=DTYPE)
    max_scale = 0.0
    for t in range(steps):
        a = W_in[:, x[:, t]].T + state @ W_rec.T + b_h
        state = torch.tanh(a)
        raw_a_tangent = tangent @ W_rec.T + directions[:, :, t]
        raw_h_tangent = (1.0 - state.square())[None] * raw_a_tangent
        scale = raw_h_tangent.norm(dim=-1, keepdim=True)
        unit = raw_h_tangent / scale.clamp_min(torch.finfo(DTYPE).tiny)
        tangent = unit * scale  # exact reconstruction; scale is never discarded
        max_scale = max(max_scale, float(scale.max()))
        logits = state @ W_out.T + b_out
        loss_gradient_logits = logits.softmax(-1) - F.one_hot(y[:, t], W_out.shape[0]).to(DTYPE)
        tangent_logits = tangent @ W_out.T
        responses += torch.einsum("bv,kbv->kb", loss_gradient_logits, tangent_logits) / steps
    return responses, max_scale


class V59MathTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(5901)

    def test_block_rtrl_matches_negative_fp64_bptt(self) -> None:
        model = TinyBlockRNN()
        x = torch.randint(0, model.vocab, (2, 6))
        y = torch.randint(0, model.vocab, (2, 6))
        logits = model(x)
        F.cross_entropy(logits.reshape(-1, model.vocab), y.reshape(-1)).backward()
        reference = {name: -parameter.grad.detach().clone() for name, parameter in model.named_parameters()}

        frozen = copy.deepcopy(model).requires_grad_(False)
        signals, _ = manual_block_improvement_signals(frozen, x, y)
        for block in range(model.blocks):
            for family in ("W_in", "W_rec", "b_h"):
                actual = signals[family][block]  # type: ignore[index]
                expected = reference[f"{family}.{block}"]
                cosine, gain = cosine_gain(actual, expected)
                self.assertGreaterEqual(cosine, 0.9999999999, (family, block, cosine))
                self.assertAlmostEqual(gain, 1.0, places=10, msg=f"{family}[{block}]")
        for family in ("M", "b_mix", "W_out", "b_out"):
            cosine, gain = cosine_gain(signals[family], reference[family])  # type: ignore[arg-type]
            self.assertGreaterEqual(cosine, 0.9999999999, (family, cosine))
            self.assertAlmostEqual(gain, 1.0, places=10, msg=family)

    def test_trace_reset_and_forward_arm_has_no_grad(self) -> None:
        model = TinyBlockRNN().requires_grad_(False)
        x_a = torch.tensor([[1, 2, 3], [2, 1, 0]])
        x_b = torch.tensor([[1, 4, 4], [2, 3, 3]])  # identical first tokens only
        y = torch.zeros_like(x_a)
        with mock.patch.object(torch.Tensor, "backward", side_effect=AssertionError("backward called")) as backward:
            _, first_a = manual_block_improvement_signals(model, x_a, y)
            backward.assert_not_called()
        # An intervening unrelated call must not mutate or carry trace state.
        manual_block_improvement_signals(model, torch.flip(x_a, dims=(1,)), y)
        _, first_b = manual_block_improvement_signals(model, x_b, y)
        for traces_a, traces_b in zip(first_a, first_b):
            for trace_a, trace_b in zip(traces_a, traces_b):
                torch.testing.assert_close(trace_a, trace_b, rtol=0.0, atol=0.0)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_spectral_projection_and_jacobian_bound(self) -> None:
        model = TinyBlockRNN().requires_grad_(False)
        with torch.no_grad():
            for block, weight in enumerate(model.W_rec):
                weight.mul_(20.0)
                norm = torch.linalg.svdvals(weight)[0]
                weight.mul_(min(1.0, 1.0 / float(norm)))
                self.assertLessEqual(float(torch.linalg.svdvals(weight)[0]), 1.0 + 1e-12)
                derivative = torch.rand(5, model.block_size, dtype=DTYPE)
                alpha = model.alphas[block]
                jacobian = (
                    (1.0 - alpha) * torch.eye(model.block_size, dtype=DTYPE)[None]
                    + alpha * derivative[:, :, None] * weight[None]
                )
                self.assertLessEqual(float(torch.linalg.matrix_norm(jacobian, ord=2).max()), 1.0 + 1e-12)

    def test_factorized_tangent_matches_fp64_autograd_directional_derivative(self) -> None:
        batch, steps, hidden, vocab, k = 2, 6, 4, 5, 7
        W_in = torch.randn(hidden, vocab, dtype=DTYPE) * 0.15
        W_rec = torch.randn(hidden, hidden, dtype=DTYPE) * 0.15
        b_h = torch.randn(hidden, dtype=DTYPE) * 0.03
        W_out = torch.randn(vocab, hidden, dtype=DTYPE) * 0.15
        b_out = torch.randn(vocab, dtype=DTYPE) * 0.03
        x = torch.randint(0, vocab, (batch, steps))
        y = torch.randint(0, vocab, (batch, steps))
        directions = torch.randn(k, batch, steps, hidden, dtype=DTYPE)
        responses, max_scale = plain_rnn_base_and_factorized_tangent(
            W_in, W_rec, b_h, W_out, b_out, x, y, directions
        )
        self.assertTrue(math.isfinite(max_scale))

        noise = torch.zeros(batch, steps, hidden, dtype=DTYPE, requires_grad=True)
        state = torch.zeros(batch, hidden, dtype=DTYPE)
        token_losses = []
        for t in range(steps):
            a = W_in[:, x[:, t]].T + state @ W_rec.T + b_h + noise[:, t]
            state = torch.tanh(a)
            logits = state @ W_out.T + b_out
            token_losses.append(F.cross_entropy(logits, y[:, t], reduction="none"))
        per_sequence = torch.stack(token_losses, dim=1).mean(dim=1)
        gradient_noise = torch.autograd.grad(per_sequence.sum(), noise)[0]
        reference = torch.einsum("bth,kbth->kb", gradient_noise, directions)
        cosine, gain = cosine_gain(responses, reference)
        self.assertGreaterEqual(cosine, 0.9999999999)
        self.assertAlmostEqual(gain, 1.0, places=10)

    def test_local_control_variate_sign_scale_and_full_basis_addback(self) -> None:
        batch, hidden, vocab, steps = 3, 4, 5, 6
        a = torch.randn(batch, hidden, dtype=DTYPE, requires_grad=True)
        W_out = torch.randn(vocab, hidden, dtype=DTYPE)
        b_out = torch.randn(vocab, dtype=DTYPE)
        y = torch.randint(0, vocab, (batch,))
        h = torch.tanh(a)
        logits = h @ W_out.T + b_out
        loss = F.cross_entropy(logits, y, reduction="sum")
        negative_gradient = -torch.autograd.grad(loss, a)[0]
        q = (
            (F.one_hot(y, vocab).to(DTYPE) - logits.softmax(-1)) @ W_out
        ) * (1.0 - h.square())
        torch.testing.assert_close(q, negative_gradient, rtol=1e-12, atol=1e-12)
        # Sequence-mean activity signal uses q/T, not q or q/(B*T).
        torch.testing.assert_close(q / steps, negative_gradient / steps, rtol=1e-12, atol=1e-12)

        hadamard = sylvester_hadamard(hidden)
        true_delayed = torch.randn(batch, hidden, dtype=DTYPE)
        baseline = torch.randn(batch, hidden, dtype=DTYPE)
        # Two complete, independently sign-scrambled cycles remain exact.
        directions = torch.cat((hadamard, -hadamard[:, torch.randperm(hidden)]), dim=0)
        directions = directions[:, None].expand(-1, batch, -1)
        coefficient = torch.einsum("bh,kbh->kb", true_delayed, directions)
        projected_baseline = torch.einsum("bh,kbh->kb", baseline, directions)
        estimate = baseline + torch.einsum(
            "kb,kbh->bh", coefficient - projected_baseline, directions
        ) / directions.shape[0]
        torch.testing.assert_close(estimate, true_delayed, rtol=1e-12, atol=1e-12)

        # Unit-normalized tangent directions require the H/K decoder factor.
        unit = directions / math.sqrt(hidden)
        coefficient_unit = torch.einsum("bh,kbh->kb", true_delayed, unit)
        tangent_estimate = torch.einsum("kb,kbh->bh", coefficient_unit, unit) * (
            hidden / unit.shape[0]
        )
        torch.testing.assert_close(tangent_estimate, true_delayed, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
