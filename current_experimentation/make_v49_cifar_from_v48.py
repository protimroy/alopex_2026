"""Build v49: a compact, fully gradient-free CIFAR-10 CNN feasibility pilot."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "alopex_bia_v48_faststart_depth_feasibility.ipynb"
TARGET = HERE / "alopex_bia_v49_cifar_hadamard_faststart.ipynb"


def set_source(cell, value: str) -> None:
    cell["source"] = textwrap.dedent(value).lstrip("\n").splitlines(keepends=True)


nb = json.loads(SOURCE.read_text())
if len(nb["cells"]) != 10:
    raise RuntimeError("expected the 10-cell v48 notebook layout")
for cell in nb["cells"]:
    cell["outputs"] = []
    cell["execution_count"] = None

set_source(
    nb["cells"][0],
    """
    # Alopex-B v49 — CIFAR-10 Convolutional Hadamard FastStart

    v49 is a compact test of whether the v43/v48 gradient-free FastStart
    mechanism transfers from dense MNIST networks to convolutional CIFAR-10
    models. It is a feasibility pilot, not an ImageNet-scale claim.

    The algorithmic core is unchanged:

    - v43-style signed structured Hadamard antithetic credit;
    - Alopex-B correlative memory, raw-evidence scaling, and trust regions;
    - a coordinate central-difference 10-class head; and
    - no autograd, backward pass, or analytic output derivative.

    CNN-specific plumbing is deliberately local: directions perturb channels
    uniformly over space, and kernel evidence is the local
    activation-credit × input-patch correlation. Plus/minus probes share the
    exact sampled, augmented batch, so augmentation cannot masquerade as
    perturbation credit.
    """,
)

set_source(
    nb["cells"][1],
    """
    # ============================================================
    # 0. Imports and compact v49 configuration
    # ============================================================
    import math, time, random, json
    from pathlib import Path
    from typing import List

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    SEED = 1523
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print("DEVICE:", DEVICE)

    NUM_CLASSES = 10
    WIDTH = 64
    GROUPS = 8
    BATCH_SIZE = 128
    TEST_BATCH_SIZE = 512
    NUM_WORKERS = 2
    LABEL_SMOOTHING = 0.05

    # v43-style high-SNR first phase. A width-64 CNN has a complete
    # 64-channel Hadamard basis, rather than v43's width-1024 basis.
    K_FAST_LAST = 64
    K_FAST_EARLY = 32
    K_LAST = 32
    K_EARLY = 16
    PAIR_CHUNK = 4
    FASTSTART_STEPS = 250

    SIGMA_REL = 0.03
    SIGMA_REL_FINAL = 0.01
    SIGMA_MIN = 1e-3
    RHO_CORR, BETA_SCALE, STEP_CLIP, LR_HIDDEN = 0.95, 0.99, 0.02, 5e-4
    FAST_RHO_CORR, FAST_BETA_SCALE = 0.90, 0.98
    FAST_STEP_CLIP, LR_HIDDEN_FAST = 0.04, 1e-3
    AB_EPS = 1e-8
    MAX_REL_STEP = 2e-3
    REL_STEP_RMS_FLOOR = 1e-3
    DEN_BETA = 0.98
    CREDIT_CLIP = 3.0

    # Strictly gradient-free readout: exact coordinate central differences.
    K_HEAD = NUM_CLASSES
    HEAD_SIGMA_REL = 0.05
    HEAD_SIGMA_MIN = 1e-3
    LR_HEAD_CORR = 1e-3

    # Compact equal-step feasibility matrix.
    DEPTHS = (1, 4, 8)  # number of residual convolutional blocks
    SEEDS = (1523,)
    TRAIN_STEPS = 1_000
    CHECKPOINT_STEPS = (250, 500, 750, 1_000)
    MAX_TRAIN_EPOCHS = 4
    RESULTS_V49_DIR = "./results_v49"
    """,
)

set_source(
    nb["cells"][2],
    """
    # ============================================================
    # 1. CIFAR-10 data
    # ============================================================
    CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR_STD = (0.2470, 0.2435, 0.2616)

    # Augmentation is sampled once by the loader. Every plus/minus probe in a
    # trainer step receives this same x tensor.
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    train_ds = datasets.CIFAR10("./data", train=True, download=True, transform=train_transform)
    test_ds = datasets.CIFAR10("./data", train=False, download=True, transform=test_transform)
    print(f"CIFAR-10: train={len(train_ds)}, test={len(test_ds)}")
    """,
)

set_source(
    nb["cells"][3],
    """
    # ============================================================
    # 2. Gradient-free utilities
    # ============================================================
    def seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


    @torch.no_grad()
    def smooth_targets(y, classes=NUM_CLASSES, smoothing=LABEL_SMOOTHING):
        off = smoothing / (classes - 1)
        target = torch.full((y.shape[0], classes), off, device=y.device)
        target.scatter_(1, y[:, None], 1.0 - smoothing)
        return target


    @torch.no_grad()
    def smoothed_ce(logits, y, reduction="mean"):
        loss = -(smooth_targets(y, logits.shape[-1]) * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        return loss if reduction == "none" else loss.mean()


    @torch.no_grad()
    def batched_smoothed_ce(logits_kbc, y):
        target = smooth_targets(y, logits_kbc.shape[-1]).unsqueeze(0)
        return -(target * F.log_softmax(logits_kbc, dim=-1)).sum(dim=-1)


    @torch.no_grad()
    def accuracy(logits, y):
        return (logits.argmax(dim=-1) == y).float().mean().item()


    @torch.no_grad()
    def evaluate_model(model, loader):
        model.eval()
        total_loss = total_correct = total_n = 0
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            logits = model(x)
            total_loss += float(smoothed_ce(logits, y).item()) * x.size(0)
            total_correct += int((logits.argmax(dim=-1) == y).sum().item())
            total_n += x.size(0)
        return {"test_loss": total_loss / total_n, "test_acc": total_correct / total_n}


    def make_hadamard(n, device=DEVICE):
        if n < 1 or n & (n - 1):
            raise ValueError(f"Hadamard size must be a positive power of two, got {n}")
        h = torch.ones(1, 1, device=device)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        return h
    """,
)

set_source(
    nb["cells"][4],
    """
    # ============================================================
    # 3. Residual CIFAR CNN with local perturbation entry points
    # ============================================================
    class ResidualCifarNet(nn.Module):
        def __init__(self, residual_depth, width=WIDTH):
            super().__init__()
            if width % GROUPS:
                raise ValueError("WIDTH must divide GROUPS")
            self.residual_depth = int(residual_depth)
            self.width = int(width)
            self.convs = nn.ModuleList(
                [nn.Conv2d(3, width, 3, stride=2, padding=1, bias=True)]
                + [nn.Conv2d(width, width, 3, padding=1, bias=True) for _ in range(residual_depth)]
            )
            self.norms = nn.ModuleList(
                [nn.Identity()] + [nn.GroupNorm(GROUPS, width, affine=False) for _ in range(residual_depth)]
            )
            self.head_norm = nn.GroupNorm(GROUPS, width, affine=False)
            self.head = nn.Linear(width, NUM_CLASSES)
            self.reset_parameters()

        def reset_parameters(self):
            residual_gain = 1.0 / math.sqrt(max(1, self.residual_depth))
            for index, conv in enumerate(self.convs):
                nn.init.xavier_uniform_(conv.weight, gain=1.0 if index == 0 else residual_gain)
                nn.init.zeros_(conv.bias)
            nn.init.xavier_uniform_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward_with_cache(self, x):
            layer_inputs, branches, states = [], [], []
            h = None
            for index, conv in enumerate(self.convs):
                layer_input = x if index == 0 else self.norms[index](h)
                branch = torch.tanh(conv(layer_input))
                h = branch if index == 0 else h + branch
                layer_inputs.append(layer_input)
                branches.append(branch)
                states.append(h)
            head_input = F.adaptive_avg_pool2d(self.head_norm(h), 1).flatten(1)
            logits = self.head(head_input)
            return logits, {
                "layer_inputs": layer_inputs,
                "branches": branches,
                "states": states,
                "head_input": head_input,
            }

        @torch.no_grad()
        def downstream_from_branch_batched(self, branch_kbchw, layer_idx, base_state=None):
            # branch_kbchw has shape [K, B, C, H, W].  The perturbation is
            # channel-wise and shared spatially, preserving convolutional
            # equivariance while avoiding a pixel-wise probe dimension.
            K, B, C, H, W = branch_kbchw.shape
            if layer_idx == 0:
                h = branch_kbchw.reshape(K * B, C, H, W)
            else:
                h = (base_state.unsqueeze(0) + branch_kbchw).reshape(K * B, C, H, W)
            for index in range(layer_idx + 1, len(self.convs)):
                branch = torch.tanh(self.convs[index](self.norms[index](h)))
                h = h + branch
            head_input = F.adaptive_avg_pool2d(self.head_norm(h), 1).flatten(1)
            logits = self.head(head_input)
            return logits.view(K, B, NUM_CLASSES)

        def forward(self, x):
            return self.forward_with_cache(x)[0]
    """,
)

set_source(
    nb["cells"][5],
    """
    # ============================================================
    # 4. v43 FastStart correlative CNN trainer — no autograd
    # ============================================================
    class V43FastStartConvTrainer:
        def __init__(self, model, name):
            self.model = model
            self.name = name
            self.num_sites = len(model.convs)
            self.hadamard = make_hadamard(model.width)
            self.probe_orders = [torch.randperm(model.width, device=DEVICE) for _ in range(self.num_sites)]
            self.probe_offsets = [0 for _ in range(self.num_sites)]
            self.probe_gen = torch.Generator(device=DEVICE)
            self.probe_gen.manual_seed(torch.initial_seed() + 7919)

            self.Cw, self.Sw, self.Cb, self.Sb = [], [], [], []
            for conv in model.convs:
                self.Cw.append(torch.zeros_like(conv.weight))
                self.Sw.append(torch.zeros_like(conv.weight))
                self.Cb.append(torch.zeros_like(conv.bias))
                self.Sb.append(torch.zeros_like(conv.bias))
            self.C_head_w, self.S_head_w = torch.zeros_like(model.head.weight), torch.zeros_like(model.head.weight)
            self.C_head_b, self.S_head_b = torch.zeros_like(model.head.bias), torch.zeros_like(model.head.bias)
            self.den_hidden = [torch.tensor(1.0, device=DEVICE) for _ in range(self.num_sites)]
            self.den_head = torch.tensor(1.0, device=DEVICE)
            self.forward_evals = 0
            self.credit_log = []

        def _fast(self, global_step):
            return global_step < FASTSTART_STEPS

        def _params(self, global_step):
            if self._fast(global_step):
                return FAST_RHO_CORR, FAST_BETA_SCALE, FAST_STEP_CLIP, LR_HIDDEN_FAST
            return RHO_CORR, BETA_SCALE, STEP_CLIP, LR_HIDDEN

        def _k_for_layer(self, layer_idx, global_step):
            if self._fast(global_step):
                return K_FAST_LAST if layer_idx == self.num_sites - 1 else K_FAST_EARLY
            return K_LAST if layer_idx == self.num_sites - 1 else K_EARLY

        def _sigma(self, branch, global_step):
            progress = global_step / max(1, TRAIN_STEPS - 1)
            sigma_rel = SIGMA_REL * (1.0 - progress) + SIGMA_REL_FINAL * progress
            return torch.clamp(sigma_rel * branch.pow(2).mean().sqrt(), min=SIGMA_MIN)

        def _next_directions(self, layer_idx, K):
            offset, order = self.probe_offsets[layer_idx], self.probe_orders[layer_idx]
            rows = order[(torch.arange(K, device=DEVICE) + offset) % self.model.width]
            self.probe_offsets[layer_idx] = int((offset + K) % self.model.width)
            return self.hadamard.index_select(0, rows)

        def _limit_step(self, parameter, step, absolute_clip):
            step = step.clamp(-absolute_clip, absolute_clip)
            step_rms = step.pow(2).mean().sqrt()
            parameter_rms = parameter.pow(2).mean().sqrt().clamp_min(REL_STEP_RMS_FLOOR)
            return step * (MAX_REL_STEP * parameter_rms / (step_rms + AB_EPS)).clamp(max=1.0)

        @torch.no_grad()
        def _head_update(self, h_last, y, global_step):
            W, b = self.model.head.weight, self.model.head.bias
            logits = F.linear(h_last, W, b)
            sigma = torch.clamp(HEAD_SIGMA_REL * logits.pow(2).mean().sqrt(), min=HEAD_SIGMA_MIN)
            directions = torch.eye(NUM_CLASSES, device=DEVICE, dtype=logits.dtype)
            plus = logits.unsqueeze(0) + sigma * directions.unsqueeze(1)
            minus = logits.unsqueeze(0) - sigma * directions.unsqueeze(1)
            delta = batched_smoothed_ce(minus, y) - batched_smoothed_ce(plus, y)
            self.den_head = DEN_BETA * self.den_head + (1.0 - DEN_BETA) * delta.abs().mean().clamp_min(1e-8)
            q = delta / (2.0 * sigma + AB_EPS)
            g_logits = torch.einsum("kb,kc->bc", q, directions) / NUM_CLASSES
            dW = g_logits.t().matmul(h_last) / h_last.shape[0]
            db = g_logits.mean(0)
            rho, beta, clip, _ = self._params(global_step)
            self.C_head_w.mul_(rho).add_(dW, alpha=1.0 - rho)
            self.C_head_b.mul_(rho).add_(db, alpha=1.0 - rho)
            self.S_head_w.mul_(beta).addcmul_(dW, dW, value=1.0 - beta)
            self.S_head_b.mul_(beta).addcmul_(db, db, value=1.0 - beta)
            step_w = self._limit_step(W, LR_HEAD_CORR * self.C_head_w / (self.S_head_w.sqrt() + AB_EPS), clip)
            step_b = self._limit_step(b, LR_HEAD_CORR * self.C_head_b / (self.S_head_b.sqrt() + AB_EPS), clip)
            W.add_(step_w)
            b.add_(step_b)
            self.forward_evals += 2 * NUM_CLASSES
            self.credit_log.append({
                "site": "head", "layer": self.num_sites, "K": NUM_CLASSES,
                "eligibility": 1.0, "mean_abs_delta": float(delta.abs().mean()),
                "credit_rms": float(g_logits.pow(2).mean().sqrt()),
                "relative_step": float(step_w.pow(2).mean().sqrt() / (W.pow(2).mean().sqrt() + AB_EPS)),
            })

        @torch.no_grad()
        def _conv_update(self, cache, y, layer_idx, global_step):
            conv = self.model.convs[layer_idx]
            layer_input = cache["layer_inputs"][layer_idx].detach()
            branch = cache["branches"][layer_idx].detach()
            base_state = None if layer_idx == 0 else cache["states"][layer_idx - 1].detach()
            B, C, H, W = branch.shape
            K = self._k_for_layer(layer_idx, global_step)
            sigma = self._sigma(branch, global_step)
            G_branch = torch.zeros_like(branch)
            deltas = []
            directions_all = self._next_directions(layer_idx, K)

            for start in range(0, K, PAIR_CHUNK):
                kc = min(PAIR_CHUNK, K - start)
                base_directions = directions_all[start:start + kc]
                signs = torch.randint(
                    0, 2, (kc, B, 1, 1, 1), device=DEVICE,
                    generator=self.probe_gen, dtype=torch.int64,
                ).to(branch.dtype).mul_(2.0).sub_(1.0)
                directions = base_directions[:, None, :, None, None] * signs
                plus = branch.unsqueeze(0) + sigma * directions
                minus = branch.unsqueeze(0) - sigma * directions
                logits_plus = self.model.downstream_from_branch_batched(plus, layer_idx, base_state)
                logits_minus = self.model.downstream_from_branch_batched(minus, layer_idx, base_state)
                delta = batched_smoothed_ce(logits_minus, y) - batched_smoothed_ce(logits_plus, y)
                self.den_hidden[layer_idx] = (
                    DEN_BETA * self.den_hidden[layer_idx]
                    + (1.0 - DEN_BETA) * delta.abs().mean().clamp_min(1e-8)
                )
                q = (delta / self.den_hidden[layer_idx] / (2.0 * sigma + AB_EPS)).clamp(-CREDIT_CLIP, CREDIT_CLIP)
                G_branch.add_(torch.einsum("kb,kbchw->bchw", q, directions) / K)
                deltas.append(delta.abs().mean())
                self.forward_evals += 2 * kc

            # Local, gradient-free convolutional eligibility: each kernel
            # entry receives average activation-credit × input-patch evidence.
            G_a = G_branch * (1.0 - branch.square())
            patches = F.unfold(
                layer_input, kernel_size=conv.kernel_size, dilation=conv.dilation,
                padding=conv.padding, stride=conv.stride,
            ).transpose(1, 2)
            L = patches.shape[1]
            local_credit = G_a.reshape(B, conv.out_channels, L)
            dW = torch.einsum("bol,bli->oi", local_credit, patches).reshape_as(conv.weight) / (B * L)
            db = G_a.mean((0, 2, 3))

            rho, beta, clip, lr = self._params(global_step)
            self.Cw[layer_idx].mul_(rho).add_(dW, alpha=1.0 - rho)
            self.Cb[layer_idx].mul_(rho).add_(db, alpha=1.0 - rho)
            self.Sw[layer_idx].mul_(beta).addcmul_(dW, dW, value=1.0 - beta)
            self.Sb[layer_idx].mul_(beta).addcmul_(db, db, value=1.0 - beta)
            step_w = self._limit_step(conv.weight, lr * self.Cw[layer_idx] / (self.Sw[layer_idx].sqrt() + AB_EPS), clip)
            step_b = self._limit_step(conv.bias, lr * self.Cb[layer_idx] / (self.Sb[layer_idx].sqrt() + AB_EPS), clip)
            conv.weight.add_(step_w)
            conv.bias.add_(step_b)
            self.credit_log.append({
                "site": "conv", "layer": layer_idx, "K": K,
                "sigma": float(sigma), "den": float(self.den_hidden[layer_idx]),
                "eligibility": float((1.0 - branch.square()).mean()),
                "branch_rms": float(branch.square().mean().sqrt()),
                "mean_abs_delta": float(torch.stack(deltas).mean()),
                "credit_rms": float(G_a.square().mean().sqrt()),
                "relative_step": float(step_w.square().mean().sqrt() / (conv.weight.square().mean().sqrt() + AB_EPS)),
            })

        @torch.no_grad()
        def step(self, x, y, global_step):
            self.model.train()
            logits, cache = self.model.forward_with_cache(x)
            self.forward_evals += 1
            self._head_update(cache["head_input"].detach(), y, global_step)
            active_layer = self.num_sites - 1 - (global_step % self.num_sites)
            self._conv_update(cache, y, active_layer, global_step)
            return float(smoothed_ce(logits, y)), accuracy(logits, y)
    """,
)

set_source(
    nb["cells"][6],
    """
    # ============================================================
    # 5. Fixed-step CIFAR launchers
    # ============================================================
    def v49_loaders(seed):
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        )
        test_loader = DataLoader(
            test_ds, batch_size=TEST_BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        )
        return train_loader, test_loader


    def v49_step_cost(depth, global_step):
        sites = depth + 1  # stem plus residual blocks
        layer_idx = sites - 1 - (global_step % sites)
        fast = global_step < FASTSTART_STEPS
        k = (K_FAST_LAST if fast else K_LAST) if layer_idx == sites - 1 else (K_FAST_EARLY if fast else K_EARLY)
        logical_loss_evals = 1 + 2 * K_HEAD + 2 * k
        replay_units = (sites + 1) + 2 * k * (sites - layer_idx)
        return logical_loss_evals, replay_units


    def run_alopex_v49(seed, depth):
        seed_everything(seed)
        train_loader, test_loader = v49_loaders(seed)
        model = ResidualCifarNet(depth).to(DEVICE)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trainer = V43FastStartConvTrainer(model, f"v49_cifar_d{depth}_s{seed}")

        rows, replay_units = [], 0
        checkpoint_index, global_step, epoch, done = 0, 0, 0, False
        start = time.time()
        while not done and epoch < MAX_TRAIN_EPOCHS:
            for x, y in train_loader:
                if global_step >= TRAIN_STEPS:
                    done = True
                    break
                _, next_replay = v49_step_cost(depth, global_step)
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                train_loss, train_acc = trainer.step(x, y, global_step)
                replay_units += next_replay
                global_step += 1
                while checkpoint_index < len(CHECKPOINT_STEPS) and global_step >= CHECKPOINT_STEPS[checkpoint_index]:
                    ev = evaluate_model(model, test_loader)
                    rows.append({
                        "seed": seed, "depth": depth, "global_step": global_step, "epoch": epoch + 1,
                        "step_fraction": CHECKPOINT_STEPS[checkpoint_index] / TRAIN_STEPS,
                        "train_loss": train_loss, "train_acc": train_acc,
                        "logical_forward_evals": trainer.forward_evals,
                        "model_replay_units": replay_units, "elapsed_sec": time.time() - start, **ev,
                    })
                    checkpoint_index += 1
            epoch += 1

        if not rows or rows[-1]["global_step"] != global_step:
            ev = evaluate_model(model, test_loader)
            rows.append({
                "seed": seed, "depth": depth, "global_step": global_step, "epoch": epoch,
                "step_fraction": global_step / TRAIN_STEPS, "train_loss": float("nan"), "train_acc": float("nan"),
                "logical_forward_evals": trainer.forward_evals, "model_replay_units": replay_units,
                "elapsed_sec": time.time() - start, **ev,
            })
        best, final = max(rows, key=lambda row: row["test_acc"]), rows[-1]
        summary = {
            "seed": seed, "depth": depth, "best_acc": best["test_acc"],
            "best_step_fraction": best["step_fraction"], "final_acc": final["test_acc"],
            "final_loss": final["test_loss"], "logical_forward_evals": final["logical_forward_evals"],
            "model_replay_units": final["model_replay_units"], "steps_completed": global_step,
            "epochs_completed": epoch, "elapsed_sec": final["elapsed_sec"],
        }
        credit = [{**row, "seed": seed, "depth": depth} for row in trainer.credit_log]
        print(
            f"v49 CIFAR depth={depth} best={summary['best_acc']:.4f} "
            f"final={summary['final_acc']:.4f} steps={global_step}/{TRAIN_STEPS}"
        )
        return summary, rows, credit
    """,
)

set_source(
    nb["cells"][7],
    """
    # ============================================================
    # 6. Registered compact matrix
    # ============================================================
    summary_rows, history_rows, credit_rows = [], [], []
    for seed in SEEDS:
        for depth in DEPTHS:
            summary, history, credit = run_alopex_v49(seed, depth)
            summary_rows.append(summary)
            history_rows.extend(history)
            credit_rows.extend(credit)

    summary_df = pd.DataFrame(summary_rows)
    history_df = pd.DataFrame(history_rows)
    credit_df = pd.DataFrame(credit_rows)
    display(summary_df.sort_values(["depth", "seed"]))
    """,
)

set_source(
    nb["cells"][8],
    """
    # ============================================================
    # 7. Feasibility diagnostics
    # ============================================================
    law_rows = []
    for depth, group in summary_df.groupby("depth"):
        law_rows.append({
            "depth": depth, "log2_depth": math.log2(depth), "n_seeds": len(group),
            "best_acc_mean": group["best_acc"].mean(), "best_acc_std": group["best_acc"].std(ddof=1),
            "final_acc_mean": group["final_acc"].mean(), "final_acc_std": group["final_acc"].std(ddof=1),
            "replay_units_mean": group["model_replay_units"].mean(),
            "elapsed_sec_mean": group["elapsed_sec"].mean(),
        })
    law_df = pd.DataFrame(law_rows).sort_values("depth")

    slopes = []
    for seed, group in summary_df.groupby("seed"):
        group = group.sort_values("depth")
        x = np.log2(group["depth"].to_numpy(dtype=float))
        for metric in ("best_acc", "final_acc"):
            slope, intercept = np.polyfit(x, group[metric].to_numpy(dtype=float), 1)
            slopes.append({
                "seed": seed, "metric": metric,
                "accuracy_points_per_doubling": 100.0 * slope, "intercept": intercept,
            })
    slope_df = pd.DataFrame(slopes)
    print("v49 CIFAR-10 convolutional FastStart feasibility")
    display(law_df)
    print("Accuracy points per residual-depth doubling")
    display(slope_df)
    """,
)

set_source(
    nb["cells"][9],
    """
    # ============================================================
    # 8. Curves, eligibility, and durable outputs
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for depth, group in history_df.groupby("depth"):
        axes[0].plot(group["global_step"], 100.0 * group["test_acc"], marker="o", label=f"depth {depth}")
    axes[0].set_xlabel("Training updates")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("CIFAR-10 fully gradient-free FastStart")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if len(credit_df):
        conv_credit = credit_df.query("site == 'conv'").groupby(["depth", "layer"])["eligibility"].mean().reset_index()
        for depth, group in conv_credit.groupby("depth"):
            axes[1].plot(group["layer"], group["eligibility"], marker="o", label=f"depth {depth}")
    axes[1].set_xlabel("Convolutional site (0 = stem)")
    axes[1].set_ylabel("Mean tanh eligibility")
    axes[1].set_title("Convolutional eligibility through depth")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.show()

    results_dir = Path(RESULTS_V49_DIR)
    results_dir.mkdir(exist_ok=True)
    summary_df.to_csv(results_dir / "v49_summary.csv", index=False)
    history_df.to_csv(results_dir / "v49_history.csv", index=False)
    credit_df.to_csv(results_dir / "v49_credit.csv", index=False)
    law_df.to_csv(results_dir / "v49_depth_law.csv", index=False)
    slope_df.to_csv(results_dir / "v49_slope_summary.csv", index=False)
    with open(results_dir / "v49_config.json", "w") as f:
        json.dump({
            "dataset": "CIFAR-10", "depths": DEPTHS, "seeds": SEEDS,
            "train_steps": TRAIN_STEPS, "checkpoint_steps": CHECKPOINT_STEPS,
            "width": WIDTH, "faststart_steps": FASTSTART_STEPS,
            "k_fast_last": K_FAST_LAST, "k_fast_early": K_FAST_EARLY,
            "k_settle_last": K_LAST, "k_settle_early": K_EARLY,
            "head_estimator": "coordinate_central_difference",
        }, f, indent=2)
    print("Saved v49 outputs to", results_dir)
    """,
)

TARGET.write_text(json.dumps(nb, indent=1) + "\n")
print(f"Wrote {TARGET}")
