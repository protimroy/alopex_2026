"""Independent fp64 math oracle for the v60 forward-credit experiment.

This file deliberately imports no experiment modules.  It rederives and tests
the DCT x Hadamard temporal decoder, the exact manual tangent recurrence, and
the vectorized block-RTRL eligibility recurrence from their defining equations.

Direction convention
--------------------
Let U be an orthonormal T-point DCT-II matrix and let R be a Sylvester
Hadamard matrix with R.T @ R = H I.  The flattened directions

    d_(f,r) = U[:, f] (x) R[r, :] / sqrt(H)

form an orthonormal basis of R^(T H).  If C complete hidden cycles (C temporal
frequencies, all H spatial rows) are sampled uniformly without replacement,
the unbiased decoder is

    g_hat = (T H / K) sum_k <g, d_k> d_k = (T / C) sum_k <g,d_k>d_k,

where K = C H.  A deterministic low-frequency subset is a biased projection;
the same scale is unbiased only when the frequency subset is randomized.
"""

from __future__ import annotations

import copy
import itertools
import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F


DTYPE = torch.float64


def cosine_gain(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Cosine and least-squares gain of ``actual`` relative to ``reference``."""

    actual_flat = actual.reshape(-1)
    reference_flat = reference.reshape(-1)
    cosine = F.cosine_similarity(actual_flat, reference_flat, dim=0).item()
    gain = (actual_flat @ reference_flat / reference_flat.square().sum()).item()
    return cosine, gain


def sylvester_hadamard(width: int) -> torch.Tensor:
    """Unnormalized H x H Hadamard matrix, so R.T R = H I."""

    if width <= 0 or width & (width - 1):
        raise ValueError("hidden width must be a positive power of two")
    matrix = torch.ones(1, 1, dtype=DTYPE)
    while matrix.shape[0] < width:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)),
            dim=0,
        )
    return matrix


def orthonormal_dct_ii(steps: int) -> torch.Tensor:
    """Return U[t, f], the orthonormal DCT-II temporal basis."""

    if steps <= 0:
        raise ValueError("steps must be positive")
    time = torch.arange(steps, dtype=DTYPE)[:, None]
    frequency = torch.arange(steps, dtype=DTYPE)[None, :]
    matrix = torch.cos(math.pi * (time + 0.5) * frequency / steps)
    matrix[:, 0] *= math.sqrt(1.0 / steps)
    if steps > 1:
        matrix[:, 1:] *= math.sqrt(2.0 / steps)
    return matrix


def dct_hadamard_directions(steps: int, hidden: int) -> torch.Tensor:
    """Return the full unit-norm basis with shape [T*H, T, H]."""

    temporal = orthonormal_dct_ii(steps)
    spatial = sylvester_hadamard(hidden) / math.sqrt(hidden)
    # f,r,t,h: each (f,r) pair is one flattened unit-norm direction.
    return torch.einsum("tf,rh->frth", temporal, spatial).reshape(steps * hidden, steps, hidden)


def complete_frequency_cycles(
    directions: torch.Tensor, frequencies: tuple[int, ...] | list[int]
) -> torch.Tensor:
    """Select complete H-row spatial cycles for the requested DCT frequencies."""

    total, steps, hidden = directions.shape
    if total != steps * hidden:
        raise ValueError("directions must contain the complete T x H basis")
    index = torch.as_tensor(frequencies, dtype=torch.long)
    return directions.reshape(steps, hidden, steps, hidden)[index].reshape(-1, steps, hidden)


def decode_temporal_subset(coefficients: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Decode complete sampled frequency cycles using the unbiased TH/K scale."""

    k, steps, hidden = directions.shape
    if k == 0 or k % hidden:
        raise ValueError("K must contain complete hidden cycles")
    if coefficients.shape[-1] != k:
        raise ValueError("coefficient count and direction count disagree")
    return torch.einsum("...k,kth->...th", coefficients, directions) * (steps * hidden / k)


def manual_tangent_responses(
    W_in: torch.Tensor,
    W_rec: torch.Tensor,
    b_h: torch.Tensor,
    W_out: torch.Tensor,
    b_out: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    directions: torch.Tensor,
) -> torch.Tensor:
    """Directional derivatives of each sequence-mean CE loss.

    There is intentionally no norm factorization.  The recurrence is the exact
    JVP of additive pre-activation noise at every timestep.
    """

    k, steps, hidden = directions.shape
    batch = x.shape[0]
    state = torch.zeros(batch, hidden, dtype=DTYPE)
    tangent = torch.zeros(k, batch, hidden, dtype=DTYPE)
    response = torch.zeros(batch, k, dtype=DTYPE)
    for step in range(steps):
        preactivation = W_in[:, x[:, step]].T + state @ W_rec.T + b_h
        state = torch.tanh(preactivation)
        tangent_a = tangent @ W_rec.T + directions[:, step, :][:, None, :]
        tangent = (1.0 - state.square())[None, :, :] * tangent_a
        logits = state @ W_out.T + b_out
        gradient_logits = logits.softmax(-1) - F.one_hot(y[:, step], W_out.shape[0]).to(DTYPE)
        tangent_logits = tangent @ W_out.T
        response.add_(torch.einsum("bv,kbv->bk", gradient_logits, tangent_logits), alpha=1.0 / steps)
    return response


class TinyBlockRNN(nn.Module):
    """Small leaky block RNN with a memoryless dense cross-block mixer."""

    def __init__(
        self,
        vocab: int = 5,
        groups: int = 3,
        block_size: int = 2,
        mixer: int = 4,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.groups = groups
        self.block_size = block_size
        self.hidden = groups * block_size
        self.W_in = nn.Parameter(torch.randn(groups, block_size, vocab, dtype=DTYPE) * 0.12)
        self.W_rec = nn.Parameter(torch.randn(groups, block_size, block_size, dtype=DTYPE) * 0.12)
        self.b_h = nn.Parameter(torch.randn(groups, block_size, dtype=DTYPE) * 0.03)
        self.M = nn.Parameter(torch.randn(mixer, self.hidden, dtype=DTYPE) * 0.12)
        self.b_mix = nn.Parameter(torch.randn(mixer, dtype=DTYPE) * 0.03)
        self.W_out = nn.Parameter(torch.randn(vocab, mixer, dtype=DTYPE) * 0.12)
        self.b_out = nn.Parameter(torch.randn(vocab, dtype=DTYPE) * 0.03)
        # All timescales are useful inside this test horizon; no 1/64 or 1/128 tail.
        alpha_values = [1.0, 0.5, 0.25][:groups]
        if len(alpha_values) != groups:
            alpha_values = torch.logspace(0.0, -2.0, groups, base=2.0, dtype=DTYPE).tolist()
        self.register_buffer("alphas", torch.tensor(alpha_values, dtype=DTYPE))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, steps = tokens.shape
        hidden = torch.zeros(batch, self.groups, self.block_size, dtype=DTYPE, device=tokens.device)
        all_logits = []
        for step in range(steps):
            one_hot = F.one_hot(tokens[:, step], self.vocab).to(DTYPE)
            input_term = torch.einsum("bv,giv->bgi", one_hot, self.W_in)
            recurrent_term = torch.einsum("bgj,gij->bgi", hidden, self.W_rec)
            candidate = torch.tanh(input_term + recurrent_term + self.b_h)
            alpha = self.alphas[None, :, None]
            hidden = (1.0 - alpha) * hidden + alpha * candidate
            flat = hidden.flatten(1)
            mixed = torch.tanh(flat @ self.M.T + self.b_mix)
            all_logits.append(mixed @ self.W_out.T + self.b_out)
        return torch.stack(all_logits, dim=1)


def inject_local_eligibility_vectorized(
    eligibility: torch.Tensor,
    local_factor: torch.Tensor,
    old_hidden: torch.Tensor,
    tokens: torch.Tensor,
    vocab: int,
) -> None:
    """Scatter all direct W_in/W_rec/bias derivatives without sample/row loops."""

    batch, groups, size, parameters = eligibility.shape
    p_in = size * vocab
    p_rec = size * size
    if parameters != p_in + p_rec + size:
        raise ValueError("eligibility parameter axis has the wrong size")

    rows = torch.arange(size, device=tokens.device).view(1, 1, size, 1)
    input_indices = rows * vocab + tokens.view(batch, 1, 1, 1)
    input_indices = input_indices.expand(batch, groups, size, 1)

    columns = torch.arange(size, device=tokens.device).view(1, 1, 1, size)
    recurrent_indices = p_in + rows * size + columns
    recurrent_indices = recurrent_indices.expand(batch, groups, size, size)

    bias_indices = p_in + p_rec + rows
    bias_indices = bias_indices.expand(batch, groups, size, 1)

    input_values = local_factor.unsqueeze(-1)
    recurrent_values = local_factor.unsqueeze(-1) * old_hidden.unsqueeze(-2)
    bias_values = local_factor.unsqueeze(-1)
    indices = torch.cat((input_indices, recurrent_indices, bias_indices), dim=-1)
    values = torch.cat((input_values, recurrent_values, bias_values), dim=-1)
    eligibility.scatter_add_(dim=-1, index=indices, src=values)


@torch.no_grad()
def vectorized_block_rtrl_improvement(
    model: TinyBlockRNN,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Exact negative-gradient signals with a fresh E_0 for each invocation."""

    batch, steps = x.shape
    groups, size, vocab = model.groups, model.block_size, model.vocab
    p_in, p_rec, p_bias = size * vocab, size * size, size
    hidden = torch.zeros(batch, groups, size, dtype=DTYPE)
    eligibility = torch.zeros(batch, groups, size, p_in + p_rec + p_bias, dtype=DTYPE)
    initial_eligibility = eligibility.clone()
    identity = torch.eye(size, dtype=DTYPE).view(1, 1, size, size)
    signals = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
    scale = 1.0 / (batch * steps)

    for step in range(steps):
        old = hidden
        token = x[:, step]
        one_hot = F.one_hot(token, vocab).to(DTYPE)
        preactivation = (
            torch.einsum("bv,giv->bgi", one_hot, model.W_in)
            + torch.einsum("bgj,gij->bgi", old, model.W_rec)
            + model.b_h
        )
        candidate = torch.tanh(preactivation)
        derivative = 1.0 - candidate.square()
        alpha = model.alphas.view(1, groups, 1)
        hidden = (1.0 - alpha) * old + alpha * candidate

        jacobian = (
            (1.0 - alpha).unsqueeze(-1) * identity
            + alpha.unsqueeze(-1) * derivative.unsqueeze(-1) * model.W_rec.unsqueeze(0)
        )
        eligibility = torch.einsum("bgij,bgjp->bgip", jacobian, eligibility)
        inject_local_eligibility_vectorized(eligibility, alpha * derivative, old, token, vocab)

        flat = hidden.flatten(1)
        mixed = torch.tanh(flat @ model.M.T + model.b_mix)
        logits = mixed @ model.W_out.T + model.b_out
        error = F.one_hot(y[:, step], vocab).to(DTYPE) - logits.softmax(-1)
        q_mix = (error @ model.W_out) * (1.0 - mixed.square())
        q_hidden = (q_mix @ model.M).reshape(batch, groups, size)

        signals["W_out"].add_(error.T @ mixed, alpha=scale)
        signals["b_out"].add_(error.sum(dim=0), alpha=scale)
        signals["M"].add_(q_mix.T @ flat, alpha=scale)
        signals["b_mix"].add_(q_mix.sum(dim=0), alpha=scale)
        combined = torch.einsum("bgi,bgip->gp", q_hidden, eligibility)
        signals["W_in"].add_(combined[:, :p_in].reshape(groups, size, vocab), alpha=scale)
        signals["W_rec"].add_(
            combined[:, p_in : p_in + p_rec].reshape(groups, size, size), alpha=scale
        )
        signals["b_h"].add_(combined[:, p_in + p_rec :].reshape(groups, size), alpha=scale)
    return signals, initial_eligibility


@torch.no_grad()
def project_spectral_batched(weights: torch.Tensor, cap: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a [G,D,D] stack with one batched spectral-norm calculation."""

    if weights.ndim != 3 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("weights must have shape [groups, size, size]")
    norms = torch.linalg.matrix_norm(weights, ord=2, dim=(-2, -1))
    scales = (cap / norms.clamp_min(torch.finfo(weights.dtype).tiny)).clamp(max=1.0)
    return weights * scales[:, None, None], scales


class V60MathTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(6001)

    def test_dct_hadamard_covariance_and_full_reconstruction(self) -> None:
        steps, hidden = 5, 4
        directions = dct_hadamard_directions(steps, hidden)
        flattened = directions.flatten(1)
        torch.testing.assert_close(
            flattened @ flattened.T,
            torch.eye(steps * hidden, dtype=DTYPE),
            rtol=2e-14,
            atol=2e-14,
        )
        gradient = torch.randn(3, steps, hidden, dtype=DTYPE)
        coefficients = torch.einsum("bth,kth->bk", gradient, directions)
        decoded = decode_temporal_subset(coefficients, directions)
        torch.testing.assert_close(decoded, gradient, rtol=2e-13, atol=2e-13)

    def test_random_complete_frequency_cycles_are_unbiased(self) -> None:
        steps, hidden, cycles = 4, 4, 2
        full = dct_hadamard_directions(steps, hidden)
        gradient = torch.randn(2, steps, hidden, dtype=DTYPE)
        estimates = []
        for frequencies in itertools.combinations(range(steps), cycles):
            selected = complete_frequency_cycles(full, frequencies)
            coefficients = torch.einsum("bth,kth->bk", gradient, selected)
            estimates.append(decode_temporal_subset(coefficients, selected))
        average = torch.stack(estimates).mean(dim=0)
        torch.testing.assert_close(average, gradient, rtol=2e-13, atol=2e-13)

        # A fixed low-frequency subset is a projection, not an unbiased estimate.
        low = complete_frequency_cycles(full, (0, 1))
        low_estimate = decode_temporal_subset(torch.einsum("bth,kth->bk", gradient, low), low)
        self.assertGreater(float((low_estimate - gradient).norm()), 1e-3)

    def test_local_only_is_exact_and_delayed_addback_has_correct_scale(self) -> None:
        batch, steps, hidden, vocab = 2, 4, 4, 5
        preactivation = torch.randn(batch, steps, hidden, dtype=DTYPE, requires_grad=True)
        W_out = torch.randn(vocab, hidden, dtype=DTYPE) * 0.2
        b_out = torch.randn(vocab, dtype=DTYPE) * 0.03
        targets = torch.randint(0, vocab, (batch, steps))
        hidden_state = torch.tanh(preactivation)
        logits = hidden_state @ W_out.T + b_out
        per_sequence_loss = F.cross_entropy(
            logits.reshape(-1, vocab), targets.reshape(-1), reduction="none"
        ).reshape(batch, steps).mean(dim=1)
        reference_local = -torch.autograd.grad(per_sequence_loss.sum(), preactivation)[0]
        error = F.one_hot(targets, vocab).to(DTYPE) - logits.softmax(-1)
        local = (error @ W_out) * (1.0 - hidden_state.square()) / steps
        torch.testing.assert_close(local, reference_local, rtol=2e-13, atol=2e-13)

        full = dct_hadamard_directions(steps, hidden)
        arbitrary_subset = complete_frequency_cycles(full, (0, 2))
        local_coefficients = torch.einsum("bth,kth->bk", local, arbitrary_subset)
        residual_coefficients = local_coefficients - local_coefficients
        local_only_estimate = local + decode_temporal_subset(residual_coefficients, arbitrary_subset)
        torch.testing.assert_close(local_only_estimate, local, rtol=0.0, atol=0.0)

        delayed = torch.randn_like(local) * 0.1
        total = local + delayed
        total_coefficients = torch.einsum("bth,kth->bk", total, full)
        projected_local = torch.einsum("bth,kth->bk", local, full)
        reconstructed = local + decode_temporal_subset(total_coefficients - projected_local, full)
        torch.testing.assert_close(reconstructed, total, rtol=2e-13, atol=2e-13)

    def test_dct_tangent_matches_fp64_jvp_and_decodes_activity_gradient(self) -> None:
        batch, steps, hidden, vocab = 2, 4, 4, 5
        W_in = torch.randn(hidden, vocab, dtype=DTYPE) * 0.15
        W_rec = torch.randn(hidden, hidden, dtype=DTYPE) * 0.15
        b_h = torch.randn(hidden, dtype=DTYPE) * 0.03
        W_out = torch.randn(vocab, hidden, dtype=DTYPE) * 0.15
        b_out = torch.randn(vocab, dtype=DTYPE) * 0.03
        x = torch.randint(0, vocab, (batch, steps))
        y = torch.randint(0, vocab, (batch, steps))
        directions = dct_hadamard_directions(steps, hidden)
        manual = manual_tangent_responses(W_in, W_rec, b_h, W_out, b_out, x, y, directions)

        noise = torch.zeros(batch, steps, hidden, dtype=DTYPE, requires_grad=True)
        state = torch.zeros(batch, hidden, dtype=DTYPE)
        losses = []
        for step in range(steps):
            state = torch.tanh(W_in[:, x[:, step]].T + state @ W_rec.T + b_h + noise[:, step])
            losses.append(F.cross_entropy(state @ W_out.T + b_out, y[:, step], reduction="none"))
        per_sequence = torch.stack(losses, dim=1).mean(dim=1)
        activity_gradient = torch.autograd.grad(per_sequence.sum(), noise)[0]
        reference = torch.einsum("bth,kth->bk", activity_gradient, directions)
        cosine, gain = cosine_gain(manual, reference)
        self.assertGreaterEqual(cosine, 0.999999999999)
        self.assertAlmostEqual(gain, 1.0, places=12)

        decoded_improvement = decode_temporal_subset(-manual, directions)
        torch.testing.assert_close(decoded_improvement, -activity_gradient, rtol=2e-12, atol=2e-12)

    def test_vectorized_block_rtrl_matches_fp64_bptt(self) -> None:
        model = TinyBlockRNN()
        x = torch.randint(0, model.vocab, (3, 5))
        y = torch.randint(0, model.vocab, (3, 5))
        logits = model(x)
        F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
        reference = {name: -parameter.grad.detach().clone() for name, parameter in model.named_parameters()}

        frozen = copy.deepcopy(model).requires_grad_(False)
        actual, initial_trace = vectorized_block_rtrl_improvement(frozen, x, y)
        torch.testing.assert_close(initial_trace, torch.zeros_like(initial_trace), rtol=0.0, atol=0.0)
        for name, expected in reference.items():
            cosine, gain = cosine_gain(actual[name], expected)
            self.assertGreaterEqual(cosine, 0.999999999999, (name, cosine))
            self.assertAlmostEqual(gain, 1.0, places=11, msg=name)
        self.assertTrue(all(parameter.grad is None for parameter in frozen.parameters()))

    def test_batched_spectral_projection_and_jacobian_bound(self) -> None:
        groups, size = 5, 4
        weights = torch.randn(groups, size, size, dtype=DTYPE)
        weights[0].mul_(0.01)  # This block should be left unchanged.
        projected, scales = project_spectral_batched(weights, cap=1.0)
        norms = torch.linalg.matrix_norm(projected, ord=2, dim=(-2, -1))
        self.assertLessEqual(float(norms.max()), 1.0 + 2e-13)
        torch.testing.assert_close(projected[0], weights[0], rtol=0.0, atol=0.0)
        self.assertEqual(float(scales[0]), 1.0)

        batch = 7
        derivative = torch.rand(batch, groups, size, dtype=DTYPE)
        alpha = torch.linspace(1.0, 0.1, groups, dtype=DTYPE).view(1, groups, 1, 1)
        identity = torch.eye(size, dtype=DTYPE).view(1, 1, size, size)
        jacobian = (
            (1.0 - alpha) * identity
            + alpha * derivative.unsqueeze(-1) * projected.unsqueeze(0)
        )
        jacobian_norms = torch.linalg.matrix_norm(jacobian, ord=2, dim=(-2, -1))
        self.assertLessEqual(float(jacobian_norms.max()), 1.0 + 3e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
