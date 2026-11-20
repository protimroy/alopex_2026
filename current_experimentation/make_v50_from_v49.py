"""Build v50: preserve CIFAR-10 FastStart gains with controlled schedules."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "alopex_bia_v49_cifar_hadamard_faststart.ipynb"
TARGET = HERE / "alopex_bia_v50_cifar_faststart_preservation.ipynb"


def set_source(cell, value: str) -> None:
    cell["source"] = textwrap.dedent(value).lstrip("\n").splitlines(keepends=True)


nb = json.loads(SOURCE.read_text())
if len(nb["cells"]) != 10:
    raise RuntimeError("expected the 10-cell v49 notebook layout")
for cell in nb["cells"]:
    cell["outputs"] = []
    cell["execution_count"] = None

set_source(
    nb["cells"][0],
    """
    # Alopex-B v50 — Preserve CIFAR-10 Convolutional FastStart

    v50 keeps the fully gradient-free v49 CNN algorithm intact and tests only
    how the FastStart regime hands off after step 250. The convolutional
    mechanism remains signed channel-wise Hadamard credit, local
    input-patch × activation-credit kernel evidence, persistent Alopex-B
    correlation state, and rotating update sites. The classifier remains the
    stable coordinate central-difference head.

    The notebook first screens five transition policies at depths 4 and 8,
    selects a winner using validation data only, then confirms that winner
    against the v49 hard switch with paired seeds at depths 1, 4, and 8.
    CIFAR-10 test data is evaluated only at the final step of each run.
    """,
)

set_source(
    nb["cells"][1],
    """
    # ============================================================
    # 0. Imports, schedules, and experiment configuration
    # ============================================================
    import math, time, random, json
    from dataclasses import dataclass, asdict
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print("DEVICE:", DEVICE)

    NUM_CLASSES = 10
    WIDTH = 64
    GROUPS = 8
    BATCH_SIZE = 128
    TEST_BATCH_SIZE = 512
    NUM_WORKERS = 2
    LABEL_SMOOTHING = 0.05

    K_FAST_LAST, K_FAST_EARLY = 64, 32
    K_SETTLE_LAST, K_SETTLE_EARLY = 32, 16
    PAIR_CHUNK = 4
    FASTSTART_STEPS = 250
    TRANSITION_END = 500

    SIGMA_REL, SIGMA_REL_FINAL, SIGMA_MIN = 0.03, 0.01, 1e-3
    FAST_RHO_CORR, SETTLE_RHO_CORR = 0.90, 0.95
    FAST_BETA_SCALE, SETTLE_BETA_SCALE = 0.98, 0.99
    FAST_STEP_CLIP, SETTLE_STEP_CLIP = 0.04, 0.02
    LR_HIDDEN_FAST, LR_HIDDEN_SETTLE = 1e-3, 5e-4
    CONV_REL_STEP_FAST = 2e-3
    GUARDED_REL_STEP_SETTLE = 1e-3
    HEAD_REL_STEP_LIMIT = 2e-3
    REL_STEP_RMS_FLOOR = 1e-3
    AB_EPS, DEN_BETA, CREDIT_CLIP = 1e-8, 0.98, 3.0

    K_HEAD = NUM_CLASSES
    HEAD_SIGMA_REL, HEAD_SIGMA_MIN, LR_HEAD_CORR = 0.05, 1e-3, 1e-3

    TRAIN_STEPS = 1_000
    CHECKPOINT_STEPS = (250, 375, 500, 625, 750, 875, 1_000)
    MAX_TRAIN_EPOCHS = 4
    SPLIT_SEED, VAL_SIZE = 1523, 5_000
    SCREEN_SEED = 1523
    SCREEN_DEPTHS = (4, 8)
    CONFIRM_SEEDS = (1523, 1701, 2027)
    CONFIRM_DEPTHS = (1, 4, 8)
    RESULTS_V50_DIR = "./results_v50"


    @dataclass(frozen=True)
    class ScheduleSpec:
        name: str
        hold_high_k: bool
        state_mode: str  # "hard", "fast", or "smooth"
        conv_rel_step_settle: float = CONV_REL_STEP_FAST


    @dataclass(frozen=True)
    class ScheduleValues:
        phase: str
        alpha: float
        k: int
        rho: float
        beta: float
        absolute_clip: float
        lr: float
        conv_rel_step_limit: float


    SCHEDULES = (
        ScheduleSpec("v49_hard", False, "hard"),
        ScheduleSpec("holdK_hard", True, "hard"),
        ScheduleSpec("holdK_fast", True, "fast"),
        ScheduleSpec("holdK_smooth", True, "smooth"),
        ScheduleSpec("holdK_guarded", True, "smooth", GUARDED_REL_STEP_SETTLE),
    )
    SCHEDULE_MAP = {spec.name: spec for spec in SCHEDULES}


    def smoothstep_alpha(global_step):
        if global_step <= FASTSTART_STEPS:
            return 0.0
        if global_step >= TRANSITION_END:
            return 1.0
        t = (global_step - FASTSTART_STEPS) / (TRANSITION_END - FASTSTART_STEPS)
        return t * t * (3.0 - 2.0 * t)


    def lerp(start, end, alpha):
        return start + (end - start) * alpha


    def schedule_values(spec, global_step, is_last):
        if spec.state_mode == "hard":
            alpha = 0.0 if global_step < FASTSTART_STEPS else 1.0
        elif spec.state_mode == "fast":
            alpha = 0.0
        elif spec.state_mode == "smooth":
            alpha = smoothstep_alpha(global_step)
        else:
            raise ValueError(spec.state_mode)

        if spec.hold_high_k or global_step < FASTSTART_STEPS:
            k = K_FAST_LAST if is_last else K_FAST_EARLY
        else:
            k = K_SETTLE_LAST if is_last else K_SETTLE_EARLY

        if global_step < FASTSTART_STEPS:
            phase = "fast"
        elif spec.state_mode == "fast":
            phase = "held_fast"
        elif spec.state_mode == "smooth" and global_step < TRANSITION_END:
            phase = "transition"
        else:
            phase = "settle"

        return ScheduleValues(
            phase=phase,
            alpha=alpha,
            k=int(k),
            rho=lerp(FAST_RHO_CORR, SETTLE_RHO_CORR, alpha),
            beta=lerp(FAST_BETA_SCALE, SETTLE_BETA_SCALE, alpha),
            absolute_clip=lerp(FAST_STEP_CLIP, SETTLE_STEP_CLIP, alpha),
            lr=lerp(LR_HIDDEN_FAST, LR_HIDDEN_SETTLE, alpha),
            conv_rel_step_limit=lerp(CONV_REL_STEP_FAST, spec.conv_rel_step_settle, alpha),
        )
    """,
)

set_source(
    nb["cells"][2],
    """
    # ============================================================
    # 1. Deterministic 45k/5k CIFAR-10 train/validation split
    # ============================================================
    CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR_STD = (0.2470, 0.2435, 0.2616)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    train_aug_full = datasets.CIFAR10("./data", train=True, download=True, transform=train_transform)
    train_eval_full = datasets.CIFAR10("./data", train=True, download=False, transform=eval_transform)
    test_ds = datasets.CIFAR10("./data", train=False, download=True, transform=eval_transform)

    split_generator = torch.Generator().manual_seed(SPLIT_SEED)
    permutation = torch.randperm(len(train_aug_full), generator=split_generator)
    val_indices = permutation[:VAL_SIZE].tolist()
    train_indices = permutation[VAL_SIZE:].tolist()
    train_ds = Subset(train_aug_full, train_indices)
    val_ds = Subset(train_eval_full, val_indices)

    assert len(train_ds) == 45_000 and len(val_ds) == 5_000
    assert set(train_indices).isdisjoint(val_indices)
    assert train_ds.dataset is train_aug_full and val_ds.dataset is train_eval_full
    print(f"CIFAR-10 split: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    """,
)

# Cells 3 and 4 retain v49's gradient-free utilities and residual CNN exactly.

set_source(
    nb["cells"][5],
    """
    # ============================================================
    # 4. Scheduled v43 FastStart CNN trainer — no autograd
    # ============================================================
    class V50FastStartConvTrainer:
        def __init__(self, model, schedule_spec, seed):
            self.model = model
            self.schedule_spec = schedule_spec
            self.num_sites = len(model.convs)
            self.hadamard = make_hadamard(model.width)
            self.probe_orders = [torch.randperm(model.width, device=DEVICE) for _ in range(self.num_sites)]
            self.probe_offsets = [0 for _ in range(self.num_sites)]
            self.probe_gen = torch.Generator(device=DEVICE)
            self.probe_gen.manual_seed(seed + 7919)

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

        def _sigma(self, branch, global_step):
            progress = global_step / max(1, TRAIN_STEPS - 1)
            sigma_rel = lerp(SIGMA_REL, SIGMA_REL_FINAL, progress)
            return torch.clamp(sigma_rel * branch.square().mean().sqrt(), min=SIGMA_MIN)

        def _next_directions(self, layer_idx, K):
            offset, order = self.probe_offsets[layer_idx], self.probe_orders[layer_idx]
            rows = order[(torch.arange(K, device=DEVICE) + offset) % self.model.width]
            self.probe_offsets[layer_idx] = int((offset + K) % self.model.width)
            return self.hadamard.index_select(0, rows)

        def _limit_step(self, parameter, proposed_step, absolute_clip, relative_limit):
            raw_step_rms = proposed_step.square().mean().sqrt()
            clipped_step = proposed_step.clamp(-absolute_clip, absolute_clip)
            clipped_rms = clipped_step.square().mean().sqrt()
            parameter_rms = parameter.square().mean().sqrt().clamp_min(REL_STEP_RMS_FLOOR)
            trust_scale = (relative_limit * parameter_rms / (clipped_rms + AB_EPS)).clamp(max=1.0)
            applied_step = clipped_step * trust_scale
            diagnostics = {
                "raw_proposed_step_rms": float(raw_step_rms),
                "applied_relative_step": float(
                    applied_step.square().mean().sqrt() / (parameter_rms + AB_EPS)
                ),
                "trust_limited": bool(float(trust_scale) < 0.999999),
            }
            return applied_step, diagnostics

        def _head_params(self, global_step):
            # Coordinate-head behavior is identical across every policy.
            if global_step < FASTSTART_STEPS:
                return FAST_RHO_CORR, FAST_BETA_SCALE, FAST_STEP_CLIP, "head_fast", 0.0
            return SETTLE_RHO_CORR, SETTLE_BETA_SCALE, SETTLE_STEP_CLIP, "head_settle", 1.0

        @torch.no_grad()
        def _head_update(self, h_last, y, global_step):
            W, b = self.model.head.weight, self.model.head.bias
            logits = F.linear(h_last, W, b)
            sigma = torch.clamp(HEAD_SIGMA_REL * logits.square().mean().sqrt(), min=HEAD_SIGMA_MIN)
            directions = torch.eye(NUM_CLASSES, device=DEVICE, dtype=logits.dtype)
            plus = logits.unsqueeze(0) + sigma * directions.unsqueeze(1)
            minus = logits.unsqueeze(0) - sigma * directions.unsqueeze(1)
            delta = batched_smoothed_ce(minus, y) - batched_smoothed_ce(plus, y)
            self.den_head = DEN_BETA * self.den_head + (1.0 - DEN_BETA) * delta.abs().mean().clamp_min(1e-8)
            q = delta / (2.0 * sigma + AB_EPS)
            g_logits = torch.einsum("kb,kc->bc", q, directions) / NUM_CLASSES
            dW = g_logits.t().matmul(h_last) / h_last.shape[0]
            db = g_logits.mean(0)
            rho, beta, clip, phase, alpha = self._head_params(global_step)
            self.C_head_w.mul_(rho).add_(dW, alpha=1.0 - rho)
            self.C_head_b.mul_(rho).add_(db, alpha=1.0 - rho)
            self.S_head_w.mul_(beta).addcmul_(dW, dW, value=1.0 - beta)
            self.S_head_b.mul_(beta).addcmul_(db, db, value=1.0 - beta)
            proposed_w = LR_HEAD_CORR * self.C_head_w / (self.S_head_w.sqrt() + AB_EPS)
            proposed_b = LR_HEAD_CORR * self.C_head_b / (self.S_head_b.sqrt() + AB_EPS)
            step_w, step_diag = self._limit_step(W, proposed_w, clip, HEAD_REL_STEP_LIMIT)
            step_b, _ = self._limit_step(b, proposed_b, clip, HEAD_REL_STEP_LIMIT)
            W.add_(step_w)
            b.add_(step_b)
            self.forward_evals += 2 * NUM_CLASSES
            self.credit_log.append({
                "global_step": global_step + 1, "schedule_step": global_step,
                "schedule": self.schedule_spec.name, "site": "head", "layer": self.num_sites,
                "phase": phase, "alpha": alpha, "K": NUM_CLASSES,
                "rho": rho, "beta": beta, "lr": LR_HEAD_CORR,
                "relative_step_limit": HEAD_REL_STEP_LIMIT,
                "eligibility": 1.0, "mean_abs_delta": float(delta.abs().mean()),
                "credit_rms": float(g_logits.square().mean().sqrt()),
                "C_rms": float(self.C_head_w.square().mean().sqrt()),
                "S_rms": float(self.S_head_w.mean().sqrt()),
                **step_diag,
            })

        @torch.no_grad()
        def _conv_update(self, cache, y, layer_idx, global_step):
            conv = self.model.convs[layer_idx]
            layer_input = cache["layer_inputs"][layer_idx].detach()
            branch = cache["branches"][layer_idx].detach()
            base_state = None if layer_idx == 0 else cache["states"][layer_idx - 1].detach()
            B = branch.shape[0]
            values = schedule_values(
                self.schedule_spec, global_step, layer_idx == self.num_sites - 1
            )
            sigma = self._sigma(branch, global_step)
            G_branch = torch.zeros_like(branch)
            deltas = []
            directions_all = self._next_directions(layer_idx, values.k)

            for start in range(0, values.k, PAIR_CHUNK):
                kc = min(PAIR_CHUNK, values.k - start)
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
                q = (delta / self.den_hidden[layer_idx] / (2.0 * sigma + AB_EPS)).clamp(
                    -CREDIT_CLIP, CREDIT_CLIP
                )
                G_branch.add_(torch.einsum("kb,kbchw->bchw", q, directions) / values.k)
                deltas.append(delta.abs().mean())
                self.forward_evals += 2 * kc

            G_a = G_branch * (1.0 - branch.square())
            patches = F.unfold(
                layer_input, kernel_size=conv.kernel_size, dilation=conv.dilation,
                padding=conv.padding, stride=conv.stride,
            ).transpose(1, 2)
            L = patches.shape[1]
            local_credit = G_a.reshape(B, conv.out_channels, L)
            dW = torch.einsum("bol,bli->oi", local_credit, patches).reshape_as(conv.weight) / (B * L)
            db = G_a.mean((0, 2, 3))

            self.Cw[layer_idx].mul_(values.rho).add_(dW, alpha=1.0 - values.rho)
            self.Cb[layer_idx].mul_(values.rho).add_(db, alpha=1.0 - values.rho)
            self.Sw[layer_idx].mul_(values.beta).addcmul_(dW, dW, value=1.0 - values.beta)
            self.Sb[layer_idx].mul_(values.beta).addcmul_(db, db, value=1.0 - values.beta)
            proposed_w = values.lr * self.Cw[layer_idx] / (self.Sw[layer_idx].sqrt() + AB_EPS)
            proposed_b = values.lr * self.Cb[layer_idx] / (self.Sb[layer_idx].sqrt() + AB_EPS)
            step_w, step_diag = self._limit_step(
                conv.weight, proposed_w, values.absolute_clip, values.conv_rel_step_limit
            )
            step_b, _ = self._limit_step(
                conv.bias, proposed_b, values.absolute_clip, values.conv_rel_step_limit
            )
            conv.weight.add_(step_w)
            conv.bias.add_(step_b)
            self.credit_log.append({
                "global_step": global_step + 1, "schedule_step": global_step,
                "schedule": self.schedule_spec.name, "site": "conv", "layer": layer_idx,
                "phase": values.phase, "alpha": values.alpha, "K": values.k,
                "rho": values.rho, "beta": values.beta, "lr": values.lr,
                "relative_step_limit": values.conv_rel_step_limit,
                "sigma": float(sigma), "den": float(self.den_hidden[layer_idx]),
                "eligibility": float((1.0 - branch.square()).mean()),
                "branch_rms": float(branch.square().mean().sqrt()),
                "mean_abs_delta": float(torch.stack(deltas).mean()),
                "credit_rms": float(G_a.square().mean().sqrt()),
                "C_rms": float(self.Cw[layer_idx].square().mean().sqrt()),
                "S_rms": float(self.Sw[layer_idx].mean().sqrt()),
                **step_diag,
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
    # 5. Fixed-step run and cost accounting
    # ============================================================
    def v50_loaders(seed):
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        )
        val_loader = DataLoader(
            val_ds, batch_size=TEST_BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        )
        test_loader = DataLoader(
            test_ds, batch_size=TEST_BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        )
        return train_loader, val_loader, test_loader


    def v50_step_cost(depth, schedule_spec, global_step):
        sites = depth + 1
        layer_idx = sites - 1 - (global_step % sites)
        values = schedule_values(schedule_spec, global_step, layer_idx == sites - 1)
        logical_loss_evals = 1 + 2 * K_HEAD + 2 * values.k
        replay_units = (sites + 1) + 2 * values.k * (sites - layer_idx)
        return logical_loss_evals, replay_units


    def run_alopex_v50(seed, depth, schedule_spec):
        seed_everything(seed)
        train_loader, val_loader, test_loader = v50_loaders(seed)
        model = ResidualCifarNet(depth).to(DEVICE)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trainer = V50FastStartConvTrainer(model, schedule_spec, seed)

        rows, replay_units = [], 0
        checkpoint_index = global_step = epoch = 0
        start = time.time()
        while global_step < TRAIN_STEPS and epoch < MAX_TRAIN_EPOCHS:
            for x, y in train_loader:
                if global_step >= TRAIN_STEPS:
                    break
                _, next_replay = v50_step_cost(depth, schedule_spec, global_step)
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                train_loss, train_acc = trainer.step(x, y, global_step)
                replay_units += next_replay
                global_step += 1
                if (
                    checkpoint_index < len(CHECKPOINT_STEPS)
                    and global_step == CHECKPOINT_STEPS[checkpoint_index]
                ):
                    val = evaluate_model(model, val_loader)
                    rows.append({
                        "seed": seed, "depth": depth, "schedule": schedule_spec.name,
                        "global_step": global_step, "epoch": epoch + 1,
                        "step_fraction": global_step / TRAIN_STEPS,
                        "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val["test_loss"], "val_acc": val["test_acc"],
                        "test_loss": float("nan"), "test_acc": float("nan"),
                        "logical_forward_evals": trainer.forward_evals,
                        "model_replay_units": replay_units,
                        "elapsed_sec": time.time() - start,
                    })
                    checkpoint_index += 1
            epoch += 1

        if global_step != TRAIN_STEPS:
            raise RuntimeError(f"run stopped at {global_step}, expected {TRAIN_STEPS}")
        if [row["global_step"] for row in rows] != list(CHECKPOINT_STEPS):
            raise RuntimeError("checkpoint coverage mismatch")

        test = evaluate_model(model, test_loader)
        rows[-1]["test_loss"] = test["test_loss"]
        rows[-1]["test_acc"] = test["test_acc"]
        rows[-1]["elapsed_sec"] = time.time() - start
        fast = next(row for row in rows if row["global_step"] == FASTSTART_STEPS)
        post_fast = [row for row in rows if row["global_step"] > FASTSTART_STEPS]
        best = max(rows, key=lambda row: row["val_acc"])
        final = rows[-1]
        summary = {
            "seed": seed, "depth": depth, "schedule": schedule_spec.name,
            "faststart_val_acc": fast["val_acc"],
            "post_fast_min_val_acc": min(row["val_acc"] for row in post_fast),
            "max_drawdown_pp": 100.0 * (
                fast["val_acc"] - min(row["val_acc"] for row in post_fast)
            ),
            "retention_pp": 100.0 * (final["val_acc"] - fast["val_acc"]),
            "best_val_acc": best["val_acc"], "best_step": best["global_step"],
            "final_val_acc": final["val_acc"], "final_test_acc": final["test_acc"],
            "final_test_loss": final["test_loss"],
            "logical_forward_evals": final["logical_forward_evals"],
            "model_replay_units": final["model_replay_units"],
            "steps_completed": global_step, "epochs_completed": epoch,
            "elapsed_sec": final["elapsed_sec"],
        }
        credit = [
            {**row, "seed": seed, "depth": depth, "schedule": schedule_spec.name}
            for row in trainer.credit_log
        ]
        print(
            f"v50 {schedule_spec.name:15s} depth={depth} seed={seed} "
            f"fast={summary['faststart_val_acc']:.4f} final_val={summary['final_val_acc']:.4f} "
            f"test={summary['final_test_acc']:.4f}"
        )
        return summary, rows, credit
    """,
)

set_source(
    nb["cells"][7],
    """
    # ============================================================
    # 6. One-seed screen and automatic winner selection
    # ============================================================
    run_cache = {}
    unique_summary_rows, unique_history_rows, unique_credit_rows = [], [], []


    def get_or_run(schedule_spec, seed, depth, origin_stage):
        key = (schedule_spec.name, seed, depth)
        reused = key in run_cache
        if not reused:
            summary, history, credit = run_alopex_v50(seed, depth, schedule_spec)
            run_cache[key] = (summary, history, credit, origin_stage)
            unique_summary_rows.append({**summary, "origin_stage": origin_stage})
            unique_history_rows.extend({**row, "origin_stage": origin_stage} for row in history)
            unique_credit_rows.extend({**row, "origin_stage": origin_stage} for row in credit)
        summary, history, credit, original_stage = run_cache[key]
        return summary, history, credit, reused, original_stage


    screen_rows = []
    for schedule_spec in SCHEDULES:
        for depth in SCREEN_DEPTHS:
            summary, _, _, reused, origin = get_or_run(
                schedule_spec, SCREEN_SEED, depth, "screen"
            )
            screen_rows.append({
                **summary, "reused": reused, "origin_stage": origin,
            })
    screen_df = pd.DataFrame(screen_rows)

    selection_rows = []
    for schedule_name, group in screen_df.groupby("schedule"):
        qualified = bool(
            (group["max_drawdown_pp"] <= 0.50).all()
            and (group["retention_pp"] >= -0.25).all()
        )
        selection_rows.append({
            "schedule": schedule_name,
            "qualified": qualified,
            "mean_final_val_acc": group["final_val_acc"].mean(),
            "mean_max_drawdown_pp": group["max_drawdown_pp"].mean(),
            "worst_max_drawdown_pp": group["max_drawdown_pp"].max(),
            "worst_retention_pp": group["retention_pp"].min(),
            "mean_replay_units": group["model_replay_units"].mean(),
        })
    winner_selection_df = pd.DataFrame(selection_rows)
    qualified_df = winner_selection_df.query("qualified")
    if len(qualified_df):
        ranked = qualified_df.sort_values(
            ["mean_final_val_acc", "mean_replay_units"],
            ascending=[False, True],
        )
        selection_rule = "qualified: highest final validation accuracy"
    else:
        ranked = winner_selection_df.sort_values(
            ["mean_max_drawdown_pp", "mean_final_val_acc", "mean_replay_units"],
            ascending=[True, False, True],
        )
        selection_rule = "fallback: smallest drawdown, then accuracy, then replay cost"
    WINNER_NAME = ranked.iloc[0]["schedule"]
    WINNER_SPEC = SCHEDULE_MAP[WINNER_NAME]
    winner_selection_df["selected"] = winner_selection_df["schedule"].eq(WINNER_NAME)
    winner_selection_df["selection_rule"] = selection_rule

    print("Screen results")
    display(screen_df.sort_values(["schedule", "depth"]))
    print("Winner:", WINNER_NAME, "—", selection_rule)
    display(winner_selection_df.sort_values("selected", ascending=False))
    """,
)

set_source(
    nb["cells"][8],
    """
    # ============================================================
    # 7. Paired three-seed confirmation and acceptance diagnostics
    # ============================================================
    confirmation_rows = []
    confirm_specs = [SCHEDULE_MAP["v49_hard"]]
    if WINNER_NAME != "v49_hard":
        confirm_specs.append(WINNER_SPEC)

    for schedule_spec in confirm_specs:
        for seed in CONFIRM_SEEDS:
            for depth in CONFIRM_DEPTHS:
                summary, _, _, reused, origin = get_or_run(
                    schedule_spec, seed, depth, "confirmation"
                )
                confirmation_rows.append({
                    **summary,
                    "reused_from_screen": reused and origin == "screen",
                    "origin_stage": origin,
                })

    confirmation_df = pd.DataFrame(confirmation_rows)
    all_summary_df = pd.DataFrame(unique_summary_rows)
    trajectory_df = pd.DataFrame(unique_history_rows)
    credit_df = pd.DataFrame(unique_credit_rows)

    paired_df = (
        confirmation_df.pivot(
            index=["seed", "depth"], columns="schedule", values="final_test_acc"
        )
        .reset_index()
    )
    if WINNER_NAME != "v49_hard":
        paired_df["winner_minus_v49_pp"] = 100.0 * (
            paired_df[WINNER_NAME] - paired_df["v49_hard"]
        )
    else:
        paired_df["winner_minus_v49_pp"] = 0.0

    slope_rows = []
    for (schedule_name, seed), group in confirmation_df.groupby(["schedule", "seed"]):
        group = group.sort_values("depth")
        slope, intercept = np.polyfit(
            np.log2(group["depth"].to_numpy(float)),
            group["final_test_acc"].to_numpy(float),
            1,
        )
        slope_rows.append({
            "schedule": schedule_name, "seed": seed,
            "test_accuracy_points_per_doubling": 100.0 * slope,
            "intercept": intercept,
        })
    slope_df = pd.DataFrame(slope_rows)

    winner_screen = screen_df.query("schedule == @WINNER_NAME")
    winner_confirm_credit = credit_df.query(
        "schedule == @WINNER_NAME and site == 'conv' and depth in [4, 8]"
    )
    min_layer_eligibility = (
        winner_confirm_credit.groupby(["seed", "depth", "layer"])["eligibility"]
        .mean()
        .min()
    )
    paired_deep_gain = paired_df.query("depth in [4, 8]")["winner_minus_v49_pp"].mean()
    winner_mean_slope = slope_df.query("schedule == @WINNER_NAME")[
        "test_accuracy_points_per_doubling"
    ].mean()
    acceptance_df = pd.DataFrame([
        {
            "criterion": "screen drawdown <= 0.50 pp",
            "value": winner_screen["max_drawdown_pp"].max(),
            "threshold": 0.50,
            "passed": bool((winner_screen["max_drawdown_pp"] <= 0.50).all()),
        },
        {
            "criterion": "screen final retention >= -0.25 pp",
            "value": winner_screen["retention_pp"].min(),
            "threshold": -0.25,
            "passed": bool((winner_screen["retention_pp"] >= -0.25).all()),
        },
        {
            "criterion": "paired deep test gain >= 0.25 pp",
            "value": paired_deep_gain,
            "threshold": 0.25,
            "passed": bool(paired_deep_gain >= 0.25),
        },
        {
            "criterion": "minimum deep layer eligibility >= 0.50",
            "value": min_layer_eligibility,
            "threshold": 0.50,
            "passed": bool(min_layer_eligibility >= 0.50),
        },
        {
            "criterion": "mean depth slope >= -0.50 pp/doubling",
            "value": winner_mean_slope,
            "threshold": -0.50,
            "passed": bool(winner_mean_slope >= -0.50),
        },
    ])

    compute_cost_df = all_summary_df[[
        "origin_stage", "schedule", "seed", "depth",
        "logical_forward_evals", "model_replay_units", "elapsed_sec",
    ]].sort_values(["origin_stage", "schedule", "seed", "depth"])

    print("Confirmation results")
    display(confirmation_df.sort_values(["schedule", "seed", "depth"]))
    print("Paired winner advantage")
    display(paired_df)
    print("Acceptance criteria")
    display(acceptance_df)
    """,
)

set_source(
    nb["cells"][9],
    """
    # ============================================================
    # 8. Plots and durable v50 outputs
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    screen_history = trajectory_df.query(
        "origin_stage == 'screen' and seed == @SCREEN_SEED"
    )
    for (schedule_name, depth), group in screen_history.groupby(["schedule", "depth"]):
        axes[0].plot(
            group["global_step"], 100.0 * group["val_acc"],
            marker="o", label=f"{schedule_name}, d={depth}",
        )
    axes[0].axvline(FASTSTART_STEPS, color="black", linestyle="--", alpha=0.5)
    axes[0].axvspan(FASTSTART_STEPS, TRANSITION_END, color="grey", alpha=0.08)
    axes[0].set_xlabel("Training updates")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].set_title("FastStart preservation screen")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)

    winner_curves = trajectory_df.query("schedule == @WINNER_NAME")
    for depth, group in winner_curves.groupby("depth"):
        mean_curve = group.groupby("global_step")["val_acc"].mean()
        axes[1].plot(
            mean_curve.index, 100.0 * mean_curve.values,
            marker="o", label=f"winner depth {depth}",
        )
    axes[1].axvline(FASTSTART_STEPS, color="black", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Training updates")
    axes[1].set_ylabel("Mean validation accuracy (%)")
    axes[1].set_title(f"Selected policy: {WINNER_NAME}")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.show()

    results_dir = Path(RESULTS_V50_DIR)
    results_dir.mkdir(exist_ok=True)
    screen_df.to_csv(results_dir / "v50_screen_summary.csv", index=False)
    confirmation_df.to_csv(results_dir / "v50_confirmation_summary.csv", index=False)
    trajectory_df.to_csv(results_dir / "v50_trajectory.csv", index=False)
    credit_df.to_csv(results_dir / "v50_credit.csv", index=False)
    winner_selection_df.to_csv(results_dir / "v50_winner_selection.csv", index=False)
    compute_cost_df.to_csv(results_dir / "v50_compute_cost.csv", index=False)
    acceptance_df.to_csv(results_dir / "v50_acceptance.csv", index=False)
    paired_df.to_csv(results_dir / "v50_paired_comparison.csv", index=False)
    slope_df.to_csv(results_dir / "v50_slope_summary.csv", index=False)
    with open(results_dir / "v50_config.json", "w") as f:
        json.dump({
            "dataset": "CIFAR-10",
            "train_size": len(train_ds), "validation_size": len(val_ds),
            "split_seed": SPLIT_SEED,
            "screen_seed": SCREEN_SEED, "screen_depths": SCREEN_DEPTHS,
            "confirm_seeds": CONFIRM_SEEDS, "confirm_depths": CONFIRM_DEPTHS,
            "train_steps": TRAIN_STEPS, "checkpoint_steps": CHECKPOINT_STEPS,
            "faststart_steps": FASTSTART_STEPS, "transition_end": TRANSITION_END,
            "schedules": [asdict(spec) for spec in SCHEDULES],
            "winner": WINNER_NAME, "selection_rule": selection_rule,
            "strictly_gradient_free": True,
        }, f, indent=2)
    print("Saved v50 outputs to", results_dir)
    """,
)

TARGET.write_text(json.dumps(nb, indent=1) + "\n")
print(f"Wrote {TARGET}")
