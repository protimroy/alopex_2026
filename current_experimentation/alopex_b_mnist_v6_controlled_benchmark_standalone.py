# %% [markdown]
# # Alopex-B MNIST v6 - controlled benchmark
#
# v5 showed a clear improvement after the head-to-hidden phase:
#
# - Head-only phase end: about 0.604 test accuracy.
# - Head + hidden-block final: about 0.688 test accuracy.
#
# v6 tests whether that gain is actually representation learning, or whether it
# is just the output head continuing to improve for more steps.
#
# The notebook is standalone: it does not import earlier experiment modules.

# %% [markdown]
# ## Benchmark arms
#
# Default arms:
#
# | Arm | Schedule | Purpose |
# | --- | --- | --- |
# | `head_only_20k` | 20k head-only steps | Control for continued head training. |
# | `v5_repro` | 12k head, then 8k head + hidden block | Reproduce the v5 schedule. |
# | `reduced_head_hidden_3sweeps` | 12k head, then 19.2k head + hidden block with reduced head delta | Stronger representation test over 3 hidden sweeps. |
#
# One hidden sweep is `hidden * hidden_block_steps = 256 * 25 = 6400` steps.

# %%
# Core imports
import copy
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import confusion_matrix

try:
    import torchvision
    from torchvision import datasets, transforms
except Exception as e:
    torchvision = None
    print("torchvision import failed:", repr(e))

pd.set_option("display.max_columns", 180)

# %%
@dataclass
class CFG:
    seed: int = 1523
    data_dir: str = "./data"
    output_dir: str = "./alopex_b_mnist_outputs"
    train_subset: int = 12000
    test_subset: int = 10000
    hidden: int = 256
    signal_batch_size: int = 512
    signal_refresh_steps: int = 100
    eval_every: int = 200
    log_every: int = 50
    lam: float = 0.5
    beta: float = 2.0
    delta_head_weight: float = 6e-4
    delta_head_bias: float = 6e-4
    delta_hidden_weight: float = 6e-5
    delta_hidden_bias: float = 6e-5
    delta_decay: float = 1.0
    delta_min_frac: float = 0.25
    loss_kind: str = "mse_sigmoid"
    use_balanced_signal_batch: bool = True
    save_results: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Arm:
    name: str
    description: str
    head_steps: int
    hidden_steps: int
    hidden_block_steps: int = 25
    phase2_update_head: bool = True
    phase2_update_hidden: bool = True
    phase2_head_delta_scale: float = 1.0
    phase2_hidden_delta_scale: float = 1.0

    @property
    def total_steps(self) -> int:
        return self.head_steps + self.hidden_steps

    @property
    def hidden_sweeps(self) -> float:
        if self.hidden_steps == 0:
            return 0.0
        return self.hidden_steps / (cfg.hidden * self.hidden_block_steps)


cfg = CFG()

ARMS = [
    Arm(
        name="head_only_20k",
        description="Head-only control: tests whether 20k head steps can match v5.",
        head_steps=20000,
        hidden_steps=0,
        phase2_update_head=False,
        phase2_update_hidden=False,
    ),
    Arm(
        name="v5_repro",
        description="v5 schedule: 12k head, then 8k head + hidden block.",
        head_steps=12000,
        hidden_steps=8000,
        phase2_update_head=True,
        phase2_update_hidden=True,
        phase2_head_delta_scale=1.0,
        phase2_hidden_delta_scale=1.0,
    ),
    Arm(
        name="reduced_head_hidden_3sweeps",
        description="12k head, then 3 hidden sweeps with head delta reduced to 25%.",
        head_steps=12000,
        hidden_steps=19200,
        phase2_update_head=True,
        phase2_update_hidden=True,
        phase2_head_delta_scale=0.25,
        phase2_hidden_delta_scale=1.0,
    ),
]

asdict(cfg), [asdict(a) | {"total_steps": a.total_steps, "hidden_sweeps": a.hidden_sweeps} for a in ARMS]

# %%
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_everything(cfg.seed)
print("device:", cfg.device)
print("torch:", torch.__version__)

# %% [markdown]
# ## Data
#
# Alopex-B uses the change in energy on a persistent signal batch. To keep that
# signal interpretable, the notebook uses a balanced signal batch and refreshes
# it every `signal_refresh_steps`.

# %%
if torchvision is None:
    raise RuntimeError("torchvision is required for MNIST loading in this notebook.")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1)),
])

train_ds_full = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=transform)
test_ds_full = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transform)

rng = np.random.default_rng(cfg.seed)
train_indices = rng.permutation(len(train_ds_full))[: cfg.train_subset]
test_indices = np.arange(min(cfg.test_subset, len(test_ds_full)))

train_ds = torch.utils.data.Subset(train_ds_full, train_indices.tolist())
test_ds = torch.utils.data.Subset(test_ds_full, test_indices.tolist())


def subset_to_tensors(ds):
    xs, ys = [], []
    loader = torch.utils.data.DataLoader(ds, batch_size=2048, shuffle=False, num_workers=0)
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return torch.cat(xs).float(), torch.cat(ys).long()


X_train_cpu, y_train_cpu = subset_to_tensors(train_ds)
X_test_cpu, y_test_cpu = subset_to_tensors(test_ds)

X_train = X_train_cpu.to(cfg.device)
y_train = y_train_cpu.to(cfg.device)
X_test = X_test_cpu.to(cfg.device)
y_test = y_test_cpu.to(cfg.device)

print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
print("train class counts:", torch.bincount(y_train.cpu(), minlength=10).tolist())

# %%
def make_balanced_indices(y: torch.Tensor, batch_size: int, seed: int):
    gen = torch.Generator(device=y.device)
    gen.manual_seed(seed)
    per_class = max(1, batch_size // 10)
    idxs = []
    for c in range(10):
        class_idx = torch.where(y == c)[0]
        perm = torch.randperm(class_idx.numel(), generator=gen, device=y.device)
        idxs.append(class_idx[perm[:per_class]])
    idx = torch.cat(idxs)
    if idx.numel() < batch_size:
        extra = torch.randint(
            0,
            y.numel(),
            (batch_size - idx.numel(),),
            generator=gen,
            device=y.device,
        )
        idx = torch.cat([idx, extra])
    perm = torch.randperm(idx.numel(), generator=gen, device=y.device)
    return idx[perm[:batch_size]]


def make_random_indices(y: torch.Tensor, batch_size: int, seed: int):
    gen = torch.Generator(device=y.device)
    gen.manual_seed(seed)
    return torch.randint(0, y.numel(), (batch_size,), generator=gen, device=y.device)

# %% [markdown]
# ## Model and evaluation
#
# The model matches v5: flattened MNIST, one sigmoid hidden layer, and a linear
# output head trained against sigmoid outputs plus one-hot squared error.

# %%
class AlopexBMNISTMLP(nn.Module):
    def __init__(self, input_dim=784, hidden=256, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.head = nn.Linear(hidden, num_classes)
        self.reset_parameters()
        for p in self.parameters():
            p.requires_grad_(False)

    def reset_parameters(self):
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.002)
        nn.init.zeros_(self.head.bias)

    def features(self, x):
        return torch.sigmoid(self.fc1(x))

    def logits(self, x):
        return self.head(self.features(x))

    def forward(self, x):
        return self.logits(x)


def one_hot(y, num_classes=10):
    return F.one_hot(y, num_classes=num_classes).float()


@torch.no_grad()
def energy_loss(model, x, y, kind="mse_sigmoid"):
    logits = model(x)
    if kind == "mse_sigmoid":
        out = torch.sigmoid(logits)
        target = one_hot(y, 10)
        return ((out - target) ** 2).sum(dim=1).mean()
    if kind == "ce":
        return F.cross_entropy(logits, y)
    raise ValueError(f"Unknown loss kind: {kind}")


@torch.no_grad()
def predict(model, x):
    return model(x).argmax(dim=1)


@torch.no_grad()
def evaluate(model, X, y, batch_size=2048, kind="mse_sigmoid", return_preds=False):
    losses, correct, n = [], 0, 0
    preds_all = []
    for start in range(0, X.shape[0], batch_size):
        xb = X[start : start + batch_size]
        yb = y[start : start + batch_size]
        loss = energy_loss(model, xb, yb, kind=kind)
        pred = predict(model, xb)
        losses.append(loss.item() * xb.shape[0])
        correct += (pred == yb).sum().item()
        n += xb.shape[0]
        preds_all.append(pred.detach().cpu())

    preds = torch.cat(preds_all).numpy()
    y_np = y.detach().cpu().numpy()
    cm = confusion_matrix(y_np, preds, labels=list(range(10)))
    class_acc = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    pred_counts = np.bincount(preds, minlength=10)

    out = {
        "loss": float(sum(losses) / n),
        "acc": float(correct / n),
        "class_acc": class_acc,
        "pred_counts": pred_counts,
        "cm": cm,
    }
    if return_preds:
        out["preds"] = preds
    return out


def clone_initial_state():
    seed_everything(cfg.seed)
    model = AlopexBMNISTMLP(hidden=cfg.hidden).to(cfg.device)
    return copy.deepcopy(model.state_dict())


initial_state = clone_initial_state()
probe_model = AlopexBMNISTMLP(hidden=cfg.hidden).to(cfg.device)
probe_model.load_state_dict(initial_state)
print(probe_model)
print("head params:", probe_model.head.weight.numel() + probe_model.head.bias.numel())
print("hidden block params:", probe_model.fc1.weight.shape[1] + 1)
print("initial:", evaluate(probe_model, X_test, y_test, kind=cfg.loss_kind)["acc"])

# %% [markdown]
# ## Alopex-B optimizer
#
# This is the same fixed-step Alopex-B rule used in v5. The only difference is
# that the active parameter groups are controlled by each benchmark arm.
#
# - Head-only: `head.weight + head.bias`
# - Hidden block: one row of `fc1.weight` plus the matching `fc1.bias`
# - Direction memory persists across signal-batch resets and hidden-block changes
# - The temporal energy baseline resets when the signal batch or active block changes

# %%
class AlopexBControlledOptimizer:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.lam = cfg.lam
        self.beta = cfg.beta
        self.eps = 1e-12
        self.prev_E = None
        self.denom = None
        self.t = 0

        self.head_weight_sign = self._random_sign_like(model.head.weight)
        self.head_bias_sign = self._random_sign_like(model.head.bias)
        self.hidden_weight_sign = self._random_sign_like(model.fc1.weight)
        self.hidden_bias_sign = self._random_sign_like(model.fc1.bias)

    def _random_sign_like(self, p):
        return torch.empty_like(p).bernoulli_(0.5).mul_(2).sub_(1)

    def reset_temporal_loss(self):
        self.prev_E = None
        self.denom = None

    def _active_tensors(
        self,
        update_head: bool,
        update_hidden: bool,
        hidden_block: int | None,
        head_delta_scale: float,
        hidden_delta_scale: float,
    ):
        active = []
        if update_head:
            active.extend(
                [
                    (
                        "head_weight",
                        "head",
                        self.model.head.weight,
                        self.head_weight_sign,
                        self.cfg.delta_head_weight * head_delta_scale,
                    ),
                    (
                        "head_bias",
                        "head",
                        self.model.head.bias,
                        self.head_bias_sign,
                        self.cfg.delta_head_bias * head_delta_scale,
                    ),
                ]
            )
        if update_hidden:
            if hidden_block is None:
                raise ValueError("hidden_block is required when update_hidden=True")
            active.extend(
                [
                    (
                        "hidden_weight",
                        "hidden",
                        self.model.fc1.weight[hidden_block],
                        self.hidden_weight_sign[hidden_block],
                        self.cfg.delta_hidden_weight * hidden_delta_scale,
                    ),
                    (
                        "hidden_bias",
                        "hidden",
                        self.model.fc1.bias[hidden_block : hidden_block + 1],
                        self.hidden_bias_sign[hidden_block : hidden_block + 1],
                        self.cfg.delta_hidden_bias * hidden_delta_scale,
                    ),
                ]
            )
        if not active:
            raise ValueError("No active tensors selected for this step.")
        return active

    @torch.no_grad()
    def _update_tensor(self, p, prev_sign, delta_scale, used_signal):
        if used_signal is None:
            prob_minus = None
            next_sign = self._random_sign_like(p)
        else:
            cprime = prev_sign * used_signal
            prob_minus = torch.sigmoid(self.beta * cprime)
            next_sign = torch.where(
                torch.rand_like(p) > prob_minus,
                torch.ones_like(p),
                -torch.ones_like(p),
            )

        frac = max(self.cfg.delta_min_frac, self.cfg.delta_decay ** self.t)
        delta = delta_scale * frac * next_sign
        p.add_(delta)

        if prob_minus is None:
            mean_p = np.nan
            mean_abs_p_minus_half = np.nan
            plus_rate = float((next_sign > 0).float().mean().item())
            same_rate = np.nan
        else:
            old_sign = prev_sign.clone()
            mean_p = float(prob_minus.float().mean().item())
            mean_abs_p_minus_half = float((prob_minus.float() - 0.5).abs().mean().item())
            plus_rate = float((next_sign > 0).float().mean().item())
            same_rate = float((next_sign == old_sign).float().mean().item())

        prev_sign.copy_(next_sign)
        return {
            "active_count": int(p.numel()),
            "step_norm_sq": float((delta.float() ** 2).sum().item()),
            "mean_p": mean_p,
            "mean_abs_p_minus_half": mean_abs_p_minus_half,
            "plus_rate": plus_rate,
            "same_rate": same_rate,
        }

    def _summarize_updates(self, updates):
        out = {
            "active_count": int(sum(u["active_count"] for _, u in updates)),
            "step_norm_l2": math.sqrt(sum(u["step_norm_sq"] for _, u in updates)),
        }
        for group in ["head", "hidden"]:
            group_updates = [u for g, u in updates if g == group]
            out[f"{group}_active_count"] = int(sum(u["active_count"] for u in group_updates))
            out[f"{group}_step_norm_l2"] = (
                math.sqrt(sum(u["step_norm_sq"] for u in group_updates))
                if group_updates
                else 0.0
            )
            for key, out_key in [
                ("mean_p", "mean_p"),
                ("mean_abs_p_minus_half", "mean_abs_p_minus_half"),
                ("plus_rate", "plus_step_rate"),
                ("same_rate", "same_sign_rate"),
            ]:
                vals = [u[key] for u in group_updates if not np.isnan(u[key])]
                out[f"{out_key}_{group}"] = float(np.mean(vals)) if vals else np.nan

        for key, out_key in [
            ("mean_p", "mean_p_active"),
            ("mean_abs_p_minus_half", "mean_abs_p_minus_half_active"),
            ("plus_rate", "plus_step_rate_active"),
            ("same_rate", "same_sign_rate_active"),
        ]:
            vals = [u[key] for _, u in updates if not np.isnan(u[key])]
            out[out_key] = float(np.mean(vals)) if vals else np.nan
        return out

    @torch.no_grad()
    def step(
        self,
        x_signal,
        y_signal,
        *,
        update_head: bool,
        update_hidden: bool,
        hidden_block: int | None,
        head_delta_scale: float,
        hidden_delta_scale: float,
    ):
        E = energy_loss(self.model, x_signal, y_signal, kind=self.cfg.loss_kind)
        E_float = float(E.item())
        active = self._active_tensors(
            update_head=update_head,
            update_hidden=update_hidden,
            hidden_block=hidden_block,
            head_delta_scale=head_delta_scale,
            hidden_delta_scale=hidden_delta_scale,
        )

        if self.prev_E is None:
            updates = []
            for _, group, p, prev_sign, delta_scale in active:
                updates.append((group, self._update_tensor(p, prev_sign, delta_scale, None)))
            self.prev_E = E_float
            self.t += 1
            return {
                "signal_loss": E_float,
                "delta_e": np.nan,
                "abs_delta_e": np.nan,
                "denom": np.nan,
                "used_signal": np.nan,
                **self._summarize_updates(updates),
            }

        delta_e = E_float - self.prev_E
        abs_delta_e = abs(delta_e)
        if self.denom is None:
            self.denom = abs_delta_e
        else:
            self.denom = self.lam * abs_delta_e + (1.0 - self.lam) * self.denom
        used_signal = delta_e / (self.denom + self.eps)

        updates = []
        for _, group, p, prev_sign, delta_scale in active:
            updates.append((group, self._update_tensor(p, prev_sign, delta_scale, used_signal)))

        self.prev_E = E_float
        self.t += 1
        return {
            "signal_loss": E_float,
            "delta_e": float(delta_e),
            "abs_delta_e": float(abs_delta_e),
            "denom": float(self.denom),
            "used_signal": float(used_signal),
            **self._summarize_updates(updates),
        }

# %%
@torch.no_grad()
def weight_norm(model):
    return math.sqrt(sum(float((p.float() ** 2).sum().item()) for p in model.parameters()))


@torch.no_grad()
def head_norm(model):
    return math.sqrt(
        float((model.head.weight.float() ** 2).sum().item())
        + float((model.head.bias.float() ** 2).sum().item())
    )


@torch.no_grad()
def hidden_norm(model):
    return math.sqrt(
        float((model.fc1.weight.float() ** 2).sum().item())
        + float((model.fc1.bias.float() ** 2).sum().item())
    )


@torch.no_grad()
def hidden_block_norm(model, hidden_block):
    if hidden_block is None:
        return np.nan
    w = model.fc1.weight[hidden_block]
    b = model.fc1.bias[hidden_block : hidden_block + 1]
    return math.sqrt(float((w.float() ** 2).sum().item() + (b.float() ** 2).sum().item()))


def arm_step_spec(arm: Arm, step: int):
    if step <= arm.head_steps:
        return {
            "stage": "head",
            "hidden_block": None,
            "update_head": True,
            "update_hidden": False,
            "head_delta_scale": 1.0,
            "hidden_delta_scale": 0.0,
        }

    if arm.hidden_steps <= 0:
        raise ValueError(f"Step {step} is outside the arm schedule for {arm.name}")

    local_step = step - arm.head_steps - 1
    hidden_block = (local_step // arm.hidden_block_steps) % cfg.hidden
    return {
        "stage": "phase2",
        "hidden_block": int(hidden_block),
        "update_head": arm.phase2_update_head,
        "update_hidden": arm.phase2_update_hidden,
        "head_delta_scale": arm.phase2_head_delta_scale,
        "hidden_delta_scale": arm.phase2_hidden_delta_scale,
    }


def add_eval_columns(row, ev):
    row["test_loss"] = ev["loss"]
    row["test_acc"] = ev["acc"]
    for d in range(10):
        row[f"class_acc_{d}"] = float(ev["class_acc"][d])
        row[f"pred_count_{d}"] = int(ev["pred_counts"][d])


def blank_eval_columns(row):
    row["test_loss"] = np.nan
    row["test_acc"] = np.nan
    for d in range(10):
        row[f"class_acc_{d}"] = np.nan
        row[f"pred_count_{d}"] = np.nan

# %% [markdown]
# ## Run benchmark
#
# The full default benchmark runs 71.2k Alopex-B steps across three arms. On the
# v5 machine this should be several minutes on CUDA. Set `ARMS` above to a
# shorter list if you only want one arm.

# %%
def run_arm(arm: Arm, initial_state):
    seed_everything(cfg.seed)
    model = AlopexBMNISTMLP(hidden=cfg.hidden).to(cfg.device)
    model.load_state_dict(copy.deepcopy(initial_state))
    opt = AlopexBControlledOptimizer(model, cfg)

    logs = []
    snapshots = {}
    start_time = time.time()
    signal_seed = cfg.seed + 10_000
    signal_idx = None
    current_key = None
    checkpoint_steps = {1, arm.total_steps, 12000, arm.head_steps}
    checkpoint_steps = {s for s in checkpoint_steps if 1 <= s <= arm.total_steps}

    initial_eval = evaluate(model, X_test, y_test, kind=cfg.loss_kind, return_preds=True)
    snapshots["initial"] = initial_eval

    print(f"\n=== {arm.name} ===")
    print(arm.description)
    print("total_steps:", arm.total_steps, "hidden_sweeps:", round(arm.hidden_sweeps, 3))
    print("initial acc:", initial_eval["acc"])

    for step in range(1, arm.total_steps + 1):
        spec = arm_step_spec(arm, step)
        active_key = (
            spec["stage"],
            spec["hidden_block"],
            spec["update_head"],
            spec["update_hidden"],
            spec["head_delta_scale"],
            spec["hidden_delta_scale"],
        )

        refresh_signal = step == 1 or (step - 1) % cfg.signal_refresh_steps == 0
        active_changed = active_key != current_key

        if refresh_signal:
            signal_seed += 1
            if cfg.use_balanced_signal_batch:
                signal_idx = make_balanced_indices(y_train, cfg.signal_batch_size, signal_seed)
            else:
                signal_idx = make_random_indices(y_train, cfg.signal_batch_size, signal_seed)

        if refresh_signal or active_changed:
            opt.reset_temporal_loss()

        current_key = active_key
        xb = X_train[signal_idx]
        yb = y_train[signal_idx]
        stat = opt.step(xb, yb, **{k: spec[k] for k in [
            "update_head",
            "update_hidden",
            "hidden_block",
            "head_delta_scale",
            "hidden_delta_scale",
        ]})

        should_log = step % cfg.log_every == 0 or step in checkpoint_steps
        should_eval = step % cfg.eval_every == 0 or step in checkpoint_steps

        if should_log:
            hb_norm = hidden_block_norm(model, spec["hidden_block"])
            row = {
                "arm": arm.name,
                "step": step,
                "stage": spec["stage"],
                "hidden_block": np.nan if spec["hidden_block"] is None else spec["hidden_block"],
                "update_head": spec["update_head"],
                "update_hidden": spec["update_hidden"],
                "head_delta_scale": spec["head_delta_scale"],
                "hidden_delta_scale": spec["hidden_delta_scale"],
                "seconds": time.time() - start_time,
                **stat,
                "weight_norm_l2": weight_norm(model),
                "head_norm_l2": head_norm(model),
                "hidden_norm_l2": hidden_norm(model),
                "hidden_block_norm_l2": hb_norm,
            }
            row["relative_step_norm"] = row["step_norm_l2"] / max(row["weight_norm_l2"], 1e-12)
            row["relative_head_step_norm"] = row["head_step_norm_l2"] / max(row["head_norm_l2"], 1e-12)
            row["relative_hidden_step_norm"] = row["hidden_step_norm_l2"] / max(row["hidden_norm_l2"], 1e-12)
            row["relative_hidden_block_step_norm"] = (
                row["hidden_step_norm_l2"] / max(row["hidden_block_norm_l2"], 1e-12)
                if not np.isnan(row["hidden_block_norm_l2"])
                else np.nan
            )

            if should_eval:
                ev = evaluate(model, X_test, y_test, kind=cfg.loss_kind, return_preds=True)
                add_eval_columns(row, ev)
                if step == arm.head_steps:
                    snapshots["head_phase_end"] = ev
                if step == 12000:
                    snapshots["step_12000"] = ev
                if step == arm.total_steps:
                    snapshots["final"] = ev
            else:
                blank_eval_columns(row)
            logs.append(row)

            if should_eval:
                block_txt = "-" if spec["hidden_block"] is None else f"{spec['hidden_block']:03d}"
                used = row["used_signal"] if not np.isnan(row["used_signal"]) else float("nan")
                pconf = (
                    row["mean_abs_p_minus_half_active"]
                    if not np.isnan(row["mean_abs_p_minus_half_active"])
                    else float("nan")
                )
                print(
                    f"step={step:6d} stage={spec['stage']:<7} block={block_txt} "
                    f"acc={row['test_acc']:.4f} test_loss={row['test_loss']:.4f} "
                    f"signal_loss={row['signal_loss']:.4f} used_signal={used:.3f} p_conf={pconf:.3f}"
                )

    hist = pd.DataFrame(logs)
    final_eval = snapshots.get("final")
    if final_eval is None:
        final_eval = evaluate(model, X_test, y_test, kind=cfg.loss_kind, return_preds=True)
        snapshots["final"] = final_eval
    return model, hist, snapshots


all_histories = []
all_snapshots = {}
trained_models = {}

for arm in ARMS:
    model, hist, snapshots = run_arm(arm, initial_state)
    trained_models[arm.name] = model
    all_histories.append(hist)
    all_snapshots[arm.name] = snapshots

history = pd.concat(all_histories, ignore_index=True)
history.tail(12)

# %% [markdown]
# ## Summary table

# %%
def snapshot_value(snapshots, key, field, default=np.nan):
    if key not in snapshots:
        return default
    return snapshots[key][field]


summary_rows = []
for arm in ARMS:
    snaps = all_snapshots[arm.name]
    final_ev = snaps["final"]
    best_row = history[(history["arm"] == arm.name) & history["test_acc"].notna()].sort_values(
        "test_acc", ascending=False
    ).iloc[0]
    step_12000 = snaps.get("step_12000")
    head_end = snaps.get("head_phase_end")
    row = {
        "arm": arm.name,
        "total_steps": arm.total_steps,
        "hidden_sweeps": arm.hidden_sweeps,
        "acc_12000": np.nan if step_12000 is None else step_12000["acc"],
        "loss_12000": np.nan if step_12000 is None else step_12000["loss"],
        "head_phase_end_acc": np.nan if head_end is None else head_end["acc"],
        "final_acc": final_ev["acc"],
        "final_loss": final_ev["loss"],
        "best_acc": float(best_row["test_acc"]),
        "best_step": int(best_row["step"]),
        "gain_from_12000": (
            np.nan if step_12000 is None else final_ev["acc"] - step_12000["acc"]
        ),
        "class5_acc_final": final_ev["class_acc"][5],
        "class8_acc_final": final_ev["class_acc"][8],
        "pred5_count_final": int(final_ev["pred_counts"][5]),
        "pred8_count_final": int(final_ev["pred_counts"][8]),
    }
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows).sort_values("final_acc", ascending=False)
summary

# %%
if cfg.save_results:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "alopex_b_mnist_v6_controlled_summary.csv"
    history_path = output_dir / "alopex_b_mnist_v6_controlled_history.csv"
    summary.to_csv(summary_path, index=False)
    history.to_csv(history_path, index=False)
    print("wrote", summary_path)
    print("wrote", history_path)

# %% [markdown]
# ## Accuracy and loss curves

# %%
plot_df = history.dropna(subset=["test_acc"]).copy()

plt.figure(figsize=(9, 5))
for arm in ARMS:
    d = plot_df[plot_df["arm"] == arm.name]
    plt.plot(d["step"], d["test_acc"], marker="o", markersize=2.5, label=arm.name)
    if arm.hidden_steps > 0:
        plt.axvline(arm.head_steps, color="black", linestyle="--", linewidth=0.8, alpha=0.35)
plt.xlabel("Step")
plt.ylabel("Test accuracy")
plt.title("Alopex-B MNIST v6 controlled benchmark")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

plt.figure(figsize=(9, 5))
for arm in ARMS:
    d = plot_df[plot_df["arm"] == arm.name]
    plt.plot(d["step"], d["test_loss"], marker="o", markersize=2.5, label=arm.name)
    if arm.hidden_steps > 0:
        plt.axvline(arm.head_steps, color="black", linestyle="--", linewidth=0.8, alpha=0.35)
plt.xlabel("Step")
plt.ylabel("Test loss")
plt.title("Loss curves")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# %%
plt.figure(figsize=(9, 5))
for arm in ARMS:
    d = history[history["arm"] == arm.name]
    plt.plot(d["step"], d["head_step_norm_l2"], label=f"{arm.name} head", alpha=0.9)
    if arm.hidden_steps > 0:
        plt.plot(d["step"], d["hidden_step_norm_l2"], label=f"{arm.name} hidden", alpha=0.65)
plt.xlabel("Step")
plt.ylabel("Update norm")
plt.title("Head and hidden update norms")
plt.legend(ncol=2, fontsize=8)
plt.grid(True, alpha=0.3)
plt.show()

plt.figure(figsize=(9, 5))
for arm in ARMS:
    d = history[history["arm"] == arm.name]
    plt.plot(d["step"], d["used_signal"], label=arm.name, alpha=0.75)
plt.xlabel("Step")
plt.ylabel("Normalized signal")
plt.title("Alopex-B signal: delta_E / D")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# ## Class diagnostics
#
# These plots answer whether the weak v5 classes, especially 5 and 8, recover
# under continued head-only training or under hidden-block representation search.

# %%
weak_digits = [2, 5, 8, 9]

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, digit in zip(axes.ravel(), weak_digits):
    for arm in ARMS:
        d = plot_df[plot_df["arm"] == arm.name]
        ax.plot(d["step"], d[f"class_acc_{digit}"], label=arm.name)
    ax.set_title(f"Digit {digit} accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
axes[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, digit in zip(axes.ravel(), weak_digits):
    for arm in ARMS:
        d = plot_df[plot_df["arm"] == arm.name]
        ax.plot(d["step"], d[f"pred_count_{digit}"], label=arm.name)
    ax.set_title(f"Digit {digit} prediction count")
    ax.grid(True, alpha=0.3)
axes[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Final confusion matrices

# %%
def plot_confusion(cm, title, normalize=False):
    if normalize:
        mat = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    else:
        mat = cm
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(mat, vmin=0 if normalize else None, vmax=1 if normalize else None)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            txt = f"{mat[i, j]:.2f}" if normalize else str(int(mat[i, j]))
            ax.text(j, i, txt, ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.show()


for arm in ARMS:
    final_cm = all_snapshots[arm.name]["final"]["cm"]
    plot_confusion(final_cm, f"{arm.name} final confusion - counts", normalize=False)
    plot_confusion(final_cm, f"{arm.name} final confusion - row-normalized", normalize=True)

# %% [markdown]
# ## Best-arm error examples

# %%
best_arm = summary.iloc[0]["arm"]
best_eval = all_snapshots[best_arm]["final"]
y_pred = best_eval["preds"]
y_true = y_test.detach().cpu().numpy()
wrong = np.where(y_pred != y_true)[0]
right = np.where(y_pred == y_true)[0]

print("best arm:", best_arm)
print("wrong:", len(wrong), "right:", len(right))

show_idx = wrong[:16] if len(wrong) >= 16 else np.arange(min(16, len(y_true)))
fig, axes = plt.subplots(4, 4, figsize=(7, 7))
for ax, idx in zip(axes.ravel(), show_idx):
    img = X_test_cpu[idx].view(28, 28).numpy()
    ax.imshow(img, cmap="gray")
    ax.set_title(f"true {y_true[idx]} / pred {y_pred[idx]}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Decision rule
#
# Interpret v6 with the head-only control first.
#
# | Outcome | Meaning |
# | --- | --- |
# | `head_only_20k` matches `v5_repro` | v5 did not isolate representation learning. |
# | `v5_repro` beats `head_only_20k` | Hidden-block updates add representation value. |
# | `reduced_head_hidden_3sweeps` beats both | Longer hidden search with limited head drift is the next scaling path. |
# | `reduced_head_hidden_3sweeps` improves 5/8 prediction counts | The hidden representation is fixing the class-specific bottleneck. |
