"""Extracted v48 MLP core. Original algorithm; no data loading or experiment launch."""

import math, random, copy
from typing import List
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 1523

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_DIM = 784

NUM_CLASSES = 10

WIDTH = 1024

BATCH_SIZE = 256

TEST_BATCH_SIZE = 1024

NUM_WORKERS = 2

EPOCHS = 20

LABEL_SMOOTHING = 0.05

K_FAST_LAST = 256

K_FAST_EARLY = 128

K_LAST = 64

K_EARLY = 32

PAIR_CHUNK = 16

RUN_SIMULTANEOUS_2H = False

RUN_FULL_CORR_HEAD = True

RUN_FULL_CORR_1H = True

RUN_FULL_CORR_4H = True

RUN_4H = True

SIGMA_REL = 0.03

SIGMA_REL_FINAL = 0.01

SIGMA_MIN = 1e-3

RHO_CORR = 0.95

BETA_SCALE = 0.99

AB_EPS = 1e-8

STEP_CLIP = 0.02

MAX_REL_STEP = 2e-3

REL_STEP_RMS_FLOOR = 1e-3

LR_HIDDEN = 5e-4

USE_FASTSTART_CORR = True

FASTSTART_EPOCHS = 1

FAST_RHO_CORR = 0.90

FAST_BETA_SCALE = 0.98

FAST_STEP_CLIP = 0.04

LR_HIDDEN_FAST = 1e-3

USE_SIGMA_SCALED_CREDIT = True

CREDIT_CLIP = 3.0

DEN_BETA = 0.98

LR_HEAD = 0.02

HEAD_PRECOND_EPS = 1e-4

K_HEAD = NUM_CLASSES

HEAD_SIGMA_REL = 0.05

HEAD_SIGMA_MIN = 1e-3

LR_HEAD_CORR = 1e-3

DEPTHS = (1, 4, 8)

SEEDS = (1523,)

TRAIN_STEPS = 1_000

MAX_TRAIN_EPOCHS = 5

CHECKPOINT_STEPS = (250, 500, 750, 1_000)

RUN_HEADNAT = False

RUN_FULLCORR = True

RUN_ADAMW_CONTEXT = False

ADAMW_CONTEXT_EPOCHS = 0

RESULTS_V48_DIR = "./results_v48"

HEAD_ESTIMATOR = "coordinate_central_difference_raw"

def smooth_targets(y, num_classes=10, smoothing=0.05):
    with torch.no_grad():
        off = smoothing / (num_classes - 1)
        target = torch.full((y.shape[0], num_classes), off, device=y.device)
        target.scatter_(1, y.view(-1, 1), 1.0 - smoothing)
    return target

def smoothed_ce_from_logits(logits, y, smoothing=0.05, reduction="mean"):
    target = smooth_targets(y, logits.shape[-1], smoothing)
    logp = F.log_softmax(logits, dim=-1)
    loss = -(target * logp).sum(dim=-1)
    return loss if reduction == "none" else loss.mean()

def batched_smoothed_ce(logits_kbc, y, smoothing=0.05):
    target = smooth_targets(y, logits_kbc.shape[-1], smoothing).unsqueeze(0)
    logp = F.log_softmax(logits_kbc, dim=-1)
    return -(target * logp).sum(dim=-1)

def accuracy_from_logits(logits, y):
    return (logits.argmax(dim=-1) == y).float().mean().item()

def make_hadamard(n: int, device=DEVICE, dtype=torch.float32):
    assert n & (n - 1) == 0, "Hadamard size must be a power of 2"
    H = torch.tensor([[1.0]], device=device, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H

class ResidualTanhMLP(nn.Module):
    """Pre-normalized tanh residual blocks with a local perturbation branch."""
    def __init__(self, hidden_sizes: List[int], input_dim=784, num_classes=10):
        super().__init__()
        self.hidden_sizes = list(hidden_sizes)
        if not self.hidden_sizes:
            raise ValueError("at least one hidden block is required")
        width = self.hidden_sizes[0]
        if any(h != width for h in self.hidden_sizes[1:]):
            raise ValueError("residual hidden blocks must share one width")
        self.hidden = nn.ModuleList([nn.Linear(input_dim, width, bias=True)] +
                                    [nn.Linear(width, width, bias=True) for _ in self.hidden_sizes[1:]])
        self.norms = nn.ModuleList([nn.Identity()] +
                                   [nn.LayerNorm(width, elementwise_affine=False) for _ in self.hidden_sizes[1:]])
        self.head_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.head = nn.Linear(width, num_classes, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        residual_gain = 1.0 / math.sqrt(max(1, len(self.hidden) - 1))
        for idx, layer in enumerate(self.hidden):
            nn.init.xavier_uniform_(layer.weight, gain=1.0 if idx == 0 else residual_gain)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_with_acts(self, x):
        layer_inputs, branches, states = [], [], []
        h = x
        for idx, layer in enumerate(self.hidden):
            branch_input = h if idx == 0 else self.norms[idx](h)
            branch = torch.tanh(layer(branch_input))
            h = branch if idx == 0 else h + branch
            layer_inputs.append(branch_input)
            branches.append(branch)
            states.append(h)
        head_input = self.head_norm(h)
        logits = self.head(head_input)
        cache = {"layer_inputs": layer_inputs, "branches": branches,
                 "states": states, "head_input": head_input}
        return logits, cache, branches

    def downstream_from_hidden_batched(self, h_kbh, layer_idx):
        K, B, H = h_kbh.shape
        h = h_kbh.reshape(K * B, H)
        for j in range(layer_idx + 1, len(self.hidden)):
            h = h + torch.tanh(self.hidden[j](self.norms[j](h)))
        logits = self.head(self.head_norm(h))
        return logits.view(K, B, -1)

    def forward(self, x):
        logits, _, _ = self.forward_with_acts(x)
        return logits

class V43FastStartDepthTrainer:
    """
    v43 Hadamard-BIA FastStart, made depth-stable.

    Critical v45 fix:
        Keep per-sample activation credit G_h[B,H].
        Convert to weights via dW = G_a.T @ prev / B.

    Hidden update is gradient-free:
        uses only antithetic forward energy comparisons.
        no hidden backprop.
        no hidden Adam moments.
    """
    def __init__(self, model, name, hidden_mode="roundrobin", head_mode="headnat",
                 k_last=K_LAST, k_early=K_EARLY, pair_chunk=PAIR_CHUNK):
        self.model = model
        self.name = name
        self.hidden_mode = hidden_mode
        self.head_mode = head_mode
        self.k_last = k_last
        self.k_early = k_early
        self.pair_chunk = pair_chunk
        self.num_hidden = len(model.hidden)
        self.H_tables = {w: make_hadamard(w) for w in set(model.hidden_sizes)}
        self.probe_orders = [torch.randperm(w, device=DEVICE) for w in model.hidden_sizes]
        self.probe_offsets = [0 for _ in model.hidden_sizes]
        # v43's high-SNR estimator applies a fresh Rademacher sign to each
        # example and Hadamard row.  Retain that feature in the deep port.
        self.probe_gen = torch.Generator(device=DEVICE)
        self.probe_gen.manual_seed(torch.initial_seed() + 7919)
        self.head_probe_dim = 1 << (NUM_CLASSES - 1).bit_length()
        self.head_hadamard = make_hadamard(self.head_probe_dim)
        self.head_probe_order = torch.randperm(self.head_probe_dim, device=DEVICE)
        self.head_probe_offset = 0

        self.Cw, self.Sw, self.Cb, self.Sb = [], [], [], []
        for layer in model.hidden:
            self.Cw.append(torch.zeros_like(layer.weight.data)); self.Sw.append(torch.zeros_like(layer.weight.data))
            self.Cb.append(torch.zeros_like(layer.bias.data)); self.Sb.append(torch.zeros_like(layer.bias.data))

        self.C_head_w = torch.zeros_like(model.head.weight.data)
        self.S_head_w = torch.zeros_like(model.head.weight.data)
        self.C_head_b = torch.zeros_like(model.head.bias.data)
        self.S_head_b = torch.zeros_like(model.head.bias.data)

        # Each residual branch has its own BIA exploration controller.
        self.den_hidden = [torch.tensor(1.0, device=DEVICE) for _ in model.hidden]
        self.den_head = torch.tensor(1.0, device=DEVICE)
        self.forward_evals = 0
        self.credit_log = []

    def _epoch_params(self, epoch):
        if USE_FASTSTART_CORR and epoch <= FASTSTART_EPOCHS:
            return FAST_RHO_CORR, FAST_BETA_SCALE, FAST_STEP_CLIP, LR_HIDDEN_FAST
        return RHO_CORR, BETA_SCALE, STEP_CLIP, LR_HIDDEN

    def _k_for_layer(self, layer_idx, epoch):
        if epoch <= FASTSTART_EPOCHS:
            return K_FAST_LAST if layer_idx == self.num_hidden - 1 else K_FAST_EARLY
        return self.k_last if layer_idx == self.num_hidden - 1 else self.k_early

    def _sigma(self, h, epoch, epochs):
        t = (epoch - 1) / max(epochs - 1, 1)
        sigma_rel = SIGMA_REL * (1 - t) + SIGMA_REL_FINAL * t
        rms = h.detach().pow(2).mean().sqrt()
        return torch.clamp(sigma_rel * rms, min=SIGMA_MIN)

    def _next_directions(self, layer_idx, K, H):
        """Cycle through a shuffled Hadamard basis without materializing K-by-B probes."""
        offset = self.probe_offsets[layer_idx]
        order = self.probe_orders[layer_idx]
        rows = order[(torch.arange(K, device=DEVICE) + offset) % H]
        self.probe_offsets[layer_idx] = int((offset + K) % H)
        return self.H_tables[H].index_select(0, rows)

    def _next_head_directions(self, K):
        rows = self.head_probe_order[(torch.arange(K, device=DEVICE) + self.head_probe_offset) % self.head_probe_dim]
        self.head_probe_offset = int((self.head_probe_offset + K) % self.head_probe_dim)
        return self.head_hadamard.index_select(0, rows)[:, :NUM_CLASSES]

    def _limit_step(self, param, step, absolute_clip):
        step = step.clamp(-absolute_clip, absolute_clip)
        step_rms = step.pow(2).mean().sqrt()
        param_rms = param.detach().pow(2).mean().sqrt().clamp_min(REL_STEP_RMS_FLOOR)
        scale = (MAX_REL_STEP * param_rms / (step_rms + AB_EPS)).clamp(max=1.0)
        return step * scale

    def _layers_to_update(self, global_step):
        if self.hidden_mode == "last":
            return [self.num_hidden - 1]
        if self.hidden_mode == "all":
            return list(range(self.num_hidden))  # optional interference control only
        if self.hidden_mode == "roundrobin":
            order = list(reversed(range(self.num_hidden)))
            return [order[global_step % len(order)]]
        raise ValueError(self.hidden_mode)

    @torch.no_grad()
    def _headnat_update(self, h_last, logits, y):
        target = smooth_targets(y, NUM_CLASSES, LABEL_SMOOTHING)
        p = F.softmax(logits, dim=-1)
        e = target - p
        B = h_last.shape[0]
        G_w = e.t().matmul(h_last) / B
        G_b = e.mean(dim=0)
        h2 = h_last.pow(2).mean(dim=0).clamp_min(HEAD_PRECOND_EPS)
        G_w = G_w / h2.sqrt().unsqueeze(0)
        step_w = self._limit_step(self.model.head.weight.data, LR_HEAD * G_w, STEP_CLIP)
        step_b = self._limit_step(self.model.head.bias.data, LR_HEAD * G_b, STEP_CLIP)
        self.model.head.weight.data += step_w
        self.model.head.bias.data += step_b

    @torch.no_grad()
    def _head_corr_update(self, h_last, y):
        # Strictly gradient-free coordinate central differences in the 10-logit
        # output space.  This has no analytic output derivative and no autograd.
        W = self.model.head.weight.data
        b = self.model.head.bias.data
        logits = F.linear(h_last, W, b)
        sigma = torch.clamp(HEAD_SIGMA_REL * logits.detach().pow(2).mean().sqrt(), min=HEAD_SIGMA_MIN)
        dirs = torch.eye(NUM_CLASSES, device=DEVICE, dtype=logits.dtype)
        logits_plus = logits.unsqueeze(0) + sigma * dirs.unsqueeze(1)
        logits_minus = logits.unsqueeze(0) - sigma * dirs.unsqueeze(1)
        loss_plus = batched_smoothed_ce(logits_plus, y, LABEL_SMOOTHING)
        loss_minus = batched_smoothed_ce(logits_minus, y, LABEL_SMOOTHING)
        delta = loss_minus - loss_plus
        self.den_head = DEN_BETA * self.den_head + (1 - DEN_BETA) * delta.abs().mean().clamp_min(1e-8)

        # Coordinate central differences are already a direct low-variance
        # estimate.  Keep BIA den as a diagnostic, not a nonlinear controller.
        q = delta / (2.0 * sigma + AB_EPS)
        G_logits = torch.einsum("kb,kc->bc", q, dirs) / NUM_CLASSES
        B = h_last.shape[0]
        dW = G_logits.t().matmul(h_last) / B
        db = G_logits.mean(dim=0)
        rho_corr, beta_scale, step_clip, _ = self._epoch_params(999)
        self.C_head_w.mul_(rho_corr).add_(dW, alpha=(1-rho_corr))
        self.C_head_b.mul_(rho_corr).add_(db, alpha=(1-rho_corr))
        self.S_head_w.mul_(beta_scale).addcmul_(dW, dW, value=(1-beta_scale))
        self.S_head_b.mul_(beta_scale).addcmul_(db, db, value=(1-beta_scale))
        step_w = LR_HEAD_CORR * self.C_head_w / (self.S_head_w.sqrt() + AB_EPS)
        step_b = LR_HEAD_CORR * self.C_head_b / (self.S_head_b.sqrt() + AB_EPS)
        step_w = self._limit_step(W, step_w, step_clip)
        step_b = self._limit_step(b, step_b, step_clip)
        W += step_w
        b += step_b
        self.forward_evals += 2 * NUM_CLASSES
        self.credit_log.append({"layer": self.num_hidden, "site": "head", "K": NUM_CLASSES,
                                "sigma": float(sigma.item()), "den": float(self.den_head.item()),
                                "mean_abs_delta": float(delta.abs().mean().item()),
                                "branch_rms": float(h_last.pow(2).mean().sqrt().item()),
                                "eligibility": 1.0,
                                "G_h_rms": float(G_logits.pow(2).mean().sqrt().item()),
                                "G_a_rms": float(G_logits.pow(2).mean().sqrt().item()),
                                "dW_rms": float(dW.pow(2).mean().sqrt().item()),
                                "step_w_rms": float(step_w.pow(2).mean().sqrt().item()),
                                "weight_rms": float(W.pow(2).mean().sqrt().item()),
                                "relative_step": float((step_w.pow(2).mean().sqrt() / (W.pow(2).mean().sqrt() + AB_EPS)).item())})
    @torch.no_grad()
    def _hidden_corr_update_layer(self, cache, y, layer_idx, epoch, epochs):
        layer = self.model.hidden[layer_idx]
        branch_input = cache["layer_inputs"][layer_idx].detach()
        branch = cache["branches"][layer_idx].detach()
        base_state = None if layer_idx == 0 else cache["states"][layer_idx - 1].detach()
        B, H = branch.shape
        K = self._k_for_layer(layer_idx, epoch)
        sigma = self._sigma(branch, epoch, epochs)
        G_branch = torch.zeros_like(branch)
        delta_abs_values = []
        dirs_all = self._next_directions(layer_idx, K, H)

        for start in range(0, K, self.pair_chunk):
            kc = min(self.pair_chunk, K - start)
            base_dirs = dirs_all[start:start + kc]
            signs = torch.randint(
                0, 2, (kc, B, 1), device=DEVICE, generator=self.probe_gen,
                dtype=torch.int64,
            ).to(branch.dtype).mul_(2.0).sub_(1.0)
            dirs = base_dirs.unsqueeze(1) * signs
            branch_plus = branch.unsqueeze(0) + sigma * dirs
            branch_minus = branch.unsqueeze(0) - sigma * dirs
            if base_state is None:
                h_plus, h_minus = branch_plus, branch_minus
            else:
                base = base_state.unsqueeze(0)
                h_plus, h_minus = base + branch_plus, base + branch_minus
            logits_plus = self.model.downstream_from_hidden_batched(h_plus, layer_idx)
            logits_minus = self.model.downstream_from_hidden_batched(h_minus, layer_idx)
            loss_plus = batched_smoothed_ce(logits_plus, y, LABEL_SMOOTHING)
            loss_minus = batched_smoothed_ce(logits_minus, y, LABEL_SMOOTHING)
            delta = loss_minus - loss_plus
            delta_abs_values.append(delta.abs().mean().detach())
            self.den_hidden[layer_idx] = (DEN_BETA * self.den_hidden[layer_idx] +
                                         (1 - DEN_BETA) * delta.abs().mean().clamp_min(1e-8))
            q = delta / self.den_hidden[layer_idx]
            if USE_SIGMA_SCALED_CREDIT:
                q = q / (2.0 * sigma + AB_EPS)
            q = q.clamp(-CREDIT_CLIP, CREDIT_CLIP)
            G_branch += torch.einsum("kb,kbh->bh", q, dirs) / K
            self.forward_evals += 2 * kc

        # Credit is attached to the tanh residual branch, never backpropagated.
        G_a = G_branch * (1.0 - branch.pow(2))
        dW = G_a.t().matmul(branch_input) / B
        db = G_a.mean(dim=0)

        rho_corr, beta_scale, step_clip, lr_hidden_now = self._epoch_params(epoch)
        self.Cw[layer_idx].mul_(rho_corr).add_(dW, alpha=(1-rho_corr))
        self.Cb[layer_idx].mul_(rho_corr).add_(db, alpha=(1-rho_corr))
        # Normalize persistent correlation by raw correlative evidence, not C itself.
        # This avoids the large first-step C/sqrt(C^2) sign jump that saturated deep branches.
        self.Sw[layer_idx].mul_(beta_scale).addcmul_(dW, dW, value=(1-beta_scale))
        self.Sb[layer_idx].mul_(beta_scale).addcmul_(db, db, value=(1-beta_scale))
        step_w = lr_hidden_now * self.Cw[layer_idx] / (self.Sw[layer_idx].sqrt() + AB_EPS)
        step_b = lr_hidden_now * self.Cb[layer_idx] / (self.Sb[layer_idx].sqrt() + AB_EPS)
        step_w = self._limit_step(layer.weight.data, step_w, step_clip)
        step_b = self._limit_step(layer.bias.data, step_b, step_clip)
        layer.weight.data += step_w
        layer.bias.data += step_b

        self.credit_log.append({"layer": layer_idx, "site": "hidden", "K": K, "sigma": float(sigma.item()),
                                "den": float(self.den_hidden[layer_idx].item()),
                                "mean_abs_delta": float(torch.stack(delta_abs_values).mean().item()),
                                "branch_rms": float(branch.pow(2).mean().sqrt().item()),
                                "eligibility": float((1.0 - branch.pow(2)).mean().item()),
                                "G_h_rms": float(G_branch.pow(2).mean().sqrt().item()),
                                "G_a_rms": float(G_a.pow(2).mean().sqrt().item()),
                                "dW_rms": float(dW.pow(2).mean().sqrt().item()),
                                "step_w_rms": float(step_w.pow(2).mean().sqrt().item()),
                                "weight_rms": float(layer.weight.data.pow(2).mean().sqrt().item()),
                                "relative_step": float((step_w.pow(2).mean().sqrt() / (layer.weight.data.pow(2).mean().sqrt() + AB_EPS)).item())})

    @torch.no_grad()
    def step(self, x, y, epoch, epochs, global_step):
        self.model.train()
        logits, cache, _ = self.model.forward_with_acts(x)
        self.forward_evals += 1
        if self.head_mode == "headnat":
            self._headnat_update(cache["head_input"].detach(), logits.detach(), y)
        elif self.head_mode == "full_corr":
            self._head_corr_update(cache["head_input"].detach(), y)
        else:
            raise ValueError(self.head_mode)
        for li in self._layers_to_update(global_step):
            self._hidden_corr_update_layer(cache, y, li, epoch, epochs)
        loss = smoothed_ce_from_logits(logits, y, LABEL_SMOOTHING)
        acc = accuracy_from_logits(logits, y)
        return loss.item(), acc
