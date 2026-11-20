# Extracted verbatim from notebook definition cells; generated for audited execution.
# Optional install if your environment does not already have these:
# %pip install torch torchvision

import gc
import json
import math
import platform
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)


# Experiment configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEEDS = [1523, 1524, 1525]
WIDTH = 512
HIDDEN_STAGES = 7
RES_SCALE = 0.5
K_LIST = [64, 4, 4, 4, 4, 16, 40]
assert len(K_LIST) == HIDDEN_STAGES

BATCH_SIZE = 128
NUM_WORKERS = 4
LABEL_SMOOTHING = 0.05
WEIGHT_DECAY = 0.01
HFD_LR = 0.006
ADAMW_LR_CANDIDATES = [1e-4, 3e-4, 1e-3, 3e-3]

SMOKE_STEPS = 100
SMOKE_EPOCHS = 10
FULL_EPOCHS = 50

PARAM_DTYPE = torch.float32
TANGENT_DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

RESULT_DIR = Path("./hfd_cifar10_results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("K:", K_LIST, "directions/step:", sum(K_LIST))


# Reproducibility + CIFAR-10 loaders

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])


def make_loaders(seed, batch_size=BATCH_SIZE):
    g = torch.Generator().manual_seed(seed)

    train_ds = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_ds = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
        worker_init_fn=seed_worker,
        generator=g,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=512,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
    return train_loader, test_loader


# Residual MLP
class ResidualMLP(nn.Module):
    def __init__(self, width=WIDTH, hidden_stages=HIDDEN_STAGES, res_scale=RES_SCALE):
        super().__init__()
        self.width = width
        self.hidden_stages = hidden_stages
        self.res_scale = res_scale

        self.inp = nn.Linear(3072, width)
        self.blocks = nn.ModuleList([
            nn.Linear(width, width) for _ in range(hidden_stages - 1)
        ])
        self.head = nn.Linear(width, 10)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.inp.weight)
        nn.init.zeros_(self.inp.bias)
        for block in self.blocks:
            nn.init.xavier_uniform_(block.weight, gain=0.7)
            nn.init.zeros_(block.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, images):
        x = images.flatten(1)
        a = self.inp(x)
        h = F.gelu(a)
        for block in self.blocks:
            u = F.layer_norm(h, (self.width,))
            a = block(u)
            h = h + self.res_scale * F.gelu(a)
        uhead = F.layer_norm(h, (self.width,))
        return self.head(uhead)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

set_seed(1523)
_tmp = ResidualMLP().to(DEVICE)
print("Parameters:", f"{parameter_count(_tmp):,}")
del _tmp
if DEVICE == "cuda":
    torch.cuda.empty_cache()


# Manual forward-JVP primitives
SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def gelu_prime(x):
    return (
        0.5 * (1.0 + torch.erf(x / SQRT_2))
        + x * torch.exp(-0.5 * x * x) / SQRT_2PI
    )


def ln_cache(x, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    xc = x - mean
    var = (xc * xc).mean(dim=-1, keepdim=True)
    invstd = torch.rsqrt(var + eps)
    xhat = xc * invstd
    return xhat, invstd


def ln_jvp(dx, xhat, invstd):
    # dx [B,K,W], xhat [B,W], invstd [B,1]
    mean_dx = dx.mean(dim=-1, keepdim=True)
    mean_xhat_dx = (xhat[:, None, :] * dx).mean(dim=-1, keepdim=True)
    return invstd[:, None, :] * (
        dx - mean_dx - xhat[:, None, :] * mean_xhat_dx
    )


def linear_flat_jvp(x, weight):
    shape = x.shape
    out = x.reshape(-1, shape[-1]) @ weight.T
    return out.reshape(*shape[:-1], weight.shape[0])


# Strict primal cache
@torch.no_grad()
def primal_cache(model, images, targets):
    x = images.flatten(1)

    local_inputs = []
    preacts = []
    gelu_derivs = []
    ln_caches = []

    a = model.inp(x)
    h = F.gelu(a)
    local_inputs.append(x)
    preacts.append(a)
    gelu_derivs.append(gelu_prime(a))

    for block in model.blocks:
        xhat, invstd = ln_cache(h)
        ln_caches.append((xhat, invstd))
        a = block(xhat)
        h = h + model.res_scale * F.gelu(a)
        local_inputs.append(xhat)
        preacts.append(a)
        gelu_derivs.append(gelu_prime(a))

    xhat_head, invstd_head = ln_cache(h)
    logits = model.head(xhat_head)

    p = F.softmax(logits, dim=-1)
    q = torch.full_like(p, LABEL_SMOOTHING / 10.0)
    q[torch.arange(len(targets), device=targets.device), targets] += 1.0 - LABEL_SMOOTHING

    # Per-example dL/dlogits BEFORE minibatch averaging.
    lossgrad = p - q

    return {
        "local_inputs": local_inputs,
        "preacts": preacts,
        "gelu_derivs": gelu_derivs,
        "ln_caches": ln_caches,
        "head_ln": (xhat_head, invstd_head),
        "uhead": xhat_head,
        "logits": logits,
        "lossgrad": lossgrad,
    }


# Cyclic coordinate schedule
class CyclicCoordinateSchedule:
    def __init__(self, width, K_list, seed):
        self.width = width
        self.K_list = list(K_list)
        self.perms = []
        self.offsets = []
        for li, K in enumerate(self.K_list):
            g = torch.Generator(device="cpu").manual_seed(seed + 15000 + li)
            self.perms.append(torch.randperm(width, generator=g))
            self.offsets.append(0)

    def next(self, device):
        rows_list = []
        for li, K in enumerate(self.K_list):
            perm = self.perms[li]
            off = self.offsets[li]
            end = off + K
            if end <= self.width:
                rows = perm[off:end]
            else:
                rows = torch.cat((perm[off:], perm[: end - self.width]))
            self.offsets[li] = end % self.width
            rows_list.append(rows.to(device, non_blocking=True))
        return rows_list


# Strict forward coordinate JVP

def birth_coordinate_tangent(gelu_deriv, rows, scale=1.0):
    B, W = gelu_deriv.shape
    K = rows.numel()
    out = torch.zeros((B, K, W), device=gelu_deriv.device, dtype=TANGENT_DTYPE)
    vals = (gelu_deriv[:, rows] * scale).to(TANGENT_DTYPE)
    idx = rows.view(1, K, 1).expand(B, K, 1)
    return out.scatter(2, idx, vals.unsqueeze(-1))


@torch.no_grad()
def coordinate_directional_derivatives(model, cache, rows_list):
    """Return per-example dL/da along each selected coordinate direction."""
    L = model.hidden_stages
    K_list = [r.numel() for r in rows_list]

    active = birth_coordinate_tangent(cache["gelu_derivs"][0], rows_list[0], 1.0)
    spans = [(0, K_list[0])]
    total = K_list[0]

    for j in range(1, L):
        xhat, invstd = cache["ln_caches"][j - 1]

        # Keep LN algebra in FP32, cast to BF16 for the large GEMM on CUDA.
        du = ln_jvp(active.float(), xhat, invstd).to(TANGENT_DTYPE)
        da = linear_flat_jvp(du, model.blocks[j - 1].weight.to(TANGENT_DTYPE))

        active = (
            active
            + model.res_scale
            * cache["gelu_derivs"][j][:, None, :].to(TANGENT_DTYPE)
            * da
        )

        new = birth_coordinate_tangent(
            cache["gelu_derivs"][j], rows_list[j], model.res_scale
        )
        active = torch.cat((active, new), dim=1)

        spans.append((total, total + K_list[j]))
        total += K_list[j]

    xhat_head, invstd_head = cache["head_ln"]
    duhead = ln_jvp(active.float(), xhat_head, invstd_head).to(TANGENT_DTYPE)
    dz = linear_flat_jvp(duhead, model.head.weight.to(TANGENT_DTYPE))

    dl_all = (cache["lossgrad"][:, None, :].to(dz.dtype) * dz).sum(dim=-1).float()
    return [dl_all[:, lo:hi] for lo, hi in spans]


# Adam-style actuator for strict HFD
class CoordinateHFDAdam:
    def __init__(self, model, betas=(0.9, 0.999), eps=1e-8, weight_decay=WEIGHT_DECAY):
        self.model = model
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_num = 0

        self.params = []
        for layer in [model.inp] + list(model.blocks):
            self.params.extend((layer.weight, layer.bias))
        self.params.extend((model.head.weight, model.head.bias))

        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, grads, lr):
        self.step_num += 1
        t = self.step_num
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t

        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            if self.weight_decay and p.ndim > 1:
                p.mul_(1.0 - lr * self.weight_decay)

            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)

            p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(self.eps), value=-lr)


def cosine_lr(base_lr, step, total_steps):
    if total_steps <= 1:
        return base_lr
    frac = (step - 1) / (total_steps - 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * frac))


# Convert selected directional derivatives into parameter-gradient estimates
@torch.no_grad()
def hfd_parameter_gradients(model, cache, rows_list, dls):
    B = cache["logits"].shape[0]
    W = model.width
    grads = []

    for layer, inp, rows, dl in zip(
        [model.inp] + list(model.blocks),
        cache["local_inputs"],
        rows_list,
        dls,
    ):
        K = rows.numel()
        ghat = torch.zeros((B, W), device=inp.device, dtype=torch.float32)
        ghat[:, rows] = dl.float() * (W / K)

        gw = ghat.T @ inp.float() / B
        gb = ghat.mean(dim=0)
        grads.extend((gw, gb))

    # Exact local readout gradient; no backprop through hidden layers.
    gz = cache["lossgrad"].float()
    uhead = cache["uhead"].float()
    grads.extend((gz.T @ uhead / B, gz.mean(dim=0)))
    return grads


def forward_capture_for_audit(model, images):
    x = images.flatten(1)
    acts = []

    a = model.inp(x)
    a.retain_grad()
    acts.append(a)
    h = F.gelu(a)

    for block in model.blocks:
        u = F.layer_norm(h, (model.width,))
        a = block(u)
        a.retain_grad()
        acts.append(a)
        h = h + model.res_scale * F.gelu(a)

    uhead = F.layer_norm(h, (model.width,))
    return model.head(uhead), acts


def run_jvp_audit(model, images, targets, K_list=K_LIST, seed=999):
    schedule = CyclicCoordinateSchedule(model.width, K_list, seed)
    rows_list = schedule.next(images.device)

    with torch.no_grad():
        cache = primal_cache(model, images, targets)
        dls = coordinate_directional_derivatives(model, cache, rows_list)

    model.zero_grad(set_to_none=True)
    logits, acts = forward_capture_for_audit(model, images)
    loss = F.cross_entropy(logits, targets, label_smoothing=LABEL_SMOOTHING)
    loss.backward()  # AUDIT ONLY

    cosines, rel_errors = [], []
    B = images.shape[0]

    for li, (a, rows, dl) in enumerate(zip(acts, rows_list, dls)):
        exact = (a.grad * B)[:, rows].detach().float()
        est = dl.detach().float()
        cos = F.cosine_similarity(exact.flatten(), est.flatten(), dim=0).item()
        rel = ((est - exact).norm() / (exact.norm() + 1e-12)).item()
        cosines.append(cos)
        rel_errors.append(rel)
        print(f"layer {li}: K={rows.numel():3d} cos={cos:.8f} rel={rel:.6e}")

    model.zero_grad(set_to_none=True)
    return {
        "min_selected_jvp_cosine": min(cosines),
        "max_selected_jvp_relative_error": max(rel_errors),
        "all_cosines": cosines,
        "all_relative_errors": rel_errors,
    }


# Evaluation helper
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        n = targets.numel()
        total_loss += loss.item() * n
        total_correct += (logits.argmax(dim=-1) == targets).sum().item()
        total += n

    model.train()
    return {"loss": total_loss / total, "accuracy": total_correct / total}
