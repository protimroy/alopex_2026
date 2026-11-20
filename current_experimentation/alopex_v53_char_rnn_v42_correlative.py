from __future__ import annotations

import json
import math
import random
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


@dataclass
class RunConfig:
    seed: int = 1523
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir: str = "./data/tinyshakespeare"
    results_dir: str = "./results"
    batch_size: int = 64
    seq_len: int = 64
    train_frac: float = 0.90
    epochs: int = 20
    steps_per_epoch: int = 200
    eval_batches: int = 50
    eval_every: int = 1
    sample_len: int = 400


@dataclass(frozen=True)
class CharRNNConfig:
    vocab_size: int
    hidden_dim: int = 128
    init_scale: float = 0.02
    recurrent_scale: float = 0.90


@dataclass(frozen=True)
class AlopexCharSpec:
    name: str = "ALOPEX-v42-char-rnn-correlative-forward-only"
    optimizer: str = "correlative_forward_only"
    n_pairs: int = 128
    pair_chunk: int = 8
    sigma_rel: float = 0.03
    sigma_rel_final: float = 0.005
    sigma_head_rel: float = 0.03
    sigma_min: float = 1e-4
    rms_beta: float = 0.98
    schedule_horizon_epochs: int = 15
    lr_hidden: float = 8e-4
    lr_head: float = 8e-4
    lr_final_frac: float = 0.10
    beta1: float = 0.80
    beta2: float = 0.995
    adam_eps: float = 1e-8
    label_smoothing: float = 0.02
    max_signal_rms: float = 50.0


@dataclass(frozen=True)
class AdamWSpec:
    name: str = "ADAMW-BPTT-ref"
    optimizer: str = "adamw_bptt"
    lr: float = 2e-3
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: float = 1.0


@dataclass
class TextData:
    text: str
    chars: List[str]
    stoi: Dict[str, int]
    itos: Dict[int, str]
    train_data: torch.Tensor
    val_data: torch.Tensor

    @property
    def vocab_size(self) -> int:
        return len(self.chars)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_experiment_dir() -> Path:
    cwd = Path.cwd()
    if (cwd / "current_experimentation").is_dir():
        return cwd / "current_experimentation"
    return cwd


def json_ready(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    return obj


def download_tiny_shakespeare(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "input.txt"
    if not path.exists():
        print(f"Downloading Tiny Shakespeare to {path}")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    return path


def build_text_data(text: str, train_frac: float = 0.90) -> TextData:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encoded = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = max(1, min(encoded.numel() - 1, int(train_frac * encoded.numel())))
    return TextData(
        text=text,
        chars=chars,
        stoi=stoi,
        itos=itos,
        train_data=encoded[:split].contiguous(),
        val_data=encoded[split:].contiguous(),
    )


def load_tiny_shakespeare(run: RunConfig, experiment_dir: Optional[Path] = None) -> TextData:
    base = experiment_dir or resolve_experiment_dir()
    data_dir = Path(run.data_dir)
    if not data_dir.is_absolute():
        data_dir = base / data_dir
    path = download_tiny_shakespeare(data_dir)
    return build_text_data(path.read_text(encoding="utf-8"), train_frac=run.train_frac)


def make_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # ``torch.randint`` excludes its upper bound.  A start at
    # ``n - seq_len - 1`` is valid because its final target is ``data[n - 1]``.
    max_start_exclusive = int(data.numel()) - seq_len
    if max_start_exclusive <= 0:
        raise ValueError(f"Text split is too short for seq_len={seq_len}")
    ix = torch.randint(0, max_start_exclusive, (batch_size,), generator=generator)
    xs = torch.stack([data[int(i) : int(i) + seq_len] for i in ix])
    ys = torch.stack([data[int(i) + 1 : int(i) + seq_len + 1] for i in ix])
    return xs.to(device, non_blocking=True), ys.to(device, non_blocking=True)


def make_torch_generator(device: str, seed: int) -> torch.Generator:
    try:
        gen = torch.Generator(device=device)
    except Exception:
        gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


@torch.no_grad()
def rademacher(
    shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    u = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    return torch.where(
        u < 0.5,
        torch.full(shape, -1.0, device=device, dtype=dtype),
        torch.ones(shape, device=device, dtype=dtype),
    )


@torch.no_grad()
def sylvester_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return h


def sequence_loss_per_sample(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    if label_smoothing > 0.0:
        smooth = -logp.mean(dim=-1)
        nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    return nll.mean(dim=1)


def metrics_from_loss(loss: float) -> Dict[str, float]:
    return {
        "loss": float(loss),
        "bpc": float(loss / math.log(2.0)),
        "ppl": float(math.exp(min(20.0, loss))),
    }


class CharRNN(nn.Module):
    def __init__(self, cfg: CharRNNConfig):
        super().__init__()
        self.cfg = cfg
        v = cfg.vocab_size
        h = cfg.hidden_dim
        self.W_ih = nn.Parameter(torch.empty(h, v))
        self.W_hh = nn.Parameter(torch.empty(h, h))
        self.b_h = nn.Parameter(torch.empty(h))
        self.W_out = nn.Parameter(torch.empty(v, h))
        self.b_out = nn.Parameter(torch.empty(v))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.W_ih, mean=0.0, std=1.0 / math.sqrt(self.cfg.vocab_size))
        q, _ = torch.linalg.qr(torch.randn(self.cfg.hidden_dim, self.cfg.hidden_dim))
        self.W_hh.copy_(self.cfg.recurrent_scale * q.to(self.W_hh.device, self.W_hh.dtype))
        nn.init.zeros_(self.b_h)
        nn.init.normal_(self.W_out, mean=0.0, std=1.0 / math.sqrt(self.cfg.hidden_dim))
        nn.init.zeros_(self.b_out)

    def set_requires_grad(self, flag: bool) -> None:
        for p in self.parameters():
            p.requires_grad_(flag)

    def step(
        self,
        x_idx: torch.Tensor,
        h_prev: torch.Tensor,
        noise_a: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_oh = F.one_hot(x_idx, self.cfg.vocab_size).to(dtype=self.W_ih.dtype)
        a = F.linear(x_oh, self.W_ih) + F.linear(h_prev, self.W_hh) + self.b_h
        if noise_a is not None:
            a = a + noise_a
        h = torch.tanh(a)
        logits = F.linear(h, self.W_out, self.b_out)
        return a, h, logits

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        noise_a: Optional[torch.Tensor] = None,
        return_cache: bool = False,
    ) -> Any:
        batch, steps = x.shape
        if h0 is None:
            h = torch.zeros(batch, self.cfg.hidden_dim, device=x.device, dtype=self.W_ih.dtype)
        else:
            h = h0

        x_oh_all = F.one_hot(x, self.cfg.vocab_size).to(dtype=self.W_ih.dtype)
        h_prev_list: List[torch.Tensor] = []
        a_list: List[torch.Tensor] = []
        h_list: List[torch.Tensor] = []
        logits_list: List[torch.Tensor] = []

        for t in range(steps):
            h_prev = h
            a = (
                F.linear(x_oh_all[:, t, :], self.W_ih)
                + F.linear(h_prev, self.W_hh)
                + self.b_h
            )
            if noise_a is not None:
                a = a + noise_a[:, t, :]
            h = torch.tanh(a)
            logits = F.linear(h, self.W_out, self.b_out)
            h_prev_list.append(h_prev)
            a_list.append(a)
            h_list.append(h)
            logits_list.append(logits)

        logits_seq = torch.stack(logits_list, dim=1)
        if not return_cache:
            return logits_seq
        cache = {
            "x_onehot": x_oh_all.detach(),
            "h_prev": torch.stack(h_prev_list, dim=1).detach(),
            "a_seq": torch.stack(a_list, dim=1).detach(),
            "h_seq": torch.stack(h_list, dim=1).detach(),
            "logits": logits_seq.detach(),
        }
        return logits_seq, cache


def make_model(
    cfg: CharRNNConfig,
    device: torch.device,
    seed: int,
    requires_grad: bool,
    initial_state: Optional[Dict[str, torch.Tensor]] = None,
) -> CharRNN:
    set_seed(seed)
    model = CharRNN(cfg).to(device)
    if initial_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
    model.set_requires_grad(requires_grad)
    return model


def clone_cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def assert_alopex_gradient_free(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        if p.requires_grad:
            raise RuntimeError(f"Alopex parameter unexpectedly requires grad: {name}")
        if p.grad is not None:
            raise RuntimeError(f"Alopex parameter has a populated grad buffer: {name}")


class PrecondSlot:
    """Adam-style dynamics applied to a forward-only correlative signal."""

    def __init__(self, like: torch.Tensor):
        self.m = torch.zeros_like(like)
        self.v = torch.zeros_like(like)
        self.t = 0

    @torch.no_grad()
    def step(self, param: torch.Tensor, signal: torch.Tensor, lr: float, spec: AlopexCharSpec) -> None:
        rms = signal.pow(2).mean().sqrt()
        if torch.isfinite(rms) and float(rms.item()) > spec.max_signal_rms:
            signal = signal * (spec.max_signal_rms / (rms + 1e-12))
        self.t += 1
        self.m.mul_(spec.beta1).add_(signal, alpha=1.0 - spec.beta1)
        self.v.mul_(spec.beta2).addcmul_(signal, signal, value=1.0 - spec.beta2)
        mhat = self.m / (1.0 - spec.beta1**self.t)
        vhat = self.v / (1.0 - spec.beta2**self.t)
        param.add_(lr * mhat / (vhat.sqrt() + spec.adam_eps))


class AlopexState:
    def __init__(self, model: CharRNN, spec: AlopexCharSpec, seed: int):
        self.spec = spec
        self.device = next(model.parameters()).device
        self.gen = make_torch_generator(str(self.device), seed)
        self.hadamard = sylvester_hadamard(model.cfg.hidden_dim, self.device, torch.float32)
        self.slots = {
            "W_ih": PrecondSlot(model.W_ih),
            "W_hh": PrecondSlot(model.W_hh),
            "b_h": PrecondSlot(model.b_h),
            "W_out": PrecondSlot(model.W_out),
            "b_out": PrecondSlot(model.b_out),
        }
        self.rms_a: Optional[float] = None
        self.progress = 0.0
        self.global_step = 0

    def schedules(self) -> Tuple[float, float]:
        clipped = min(max(self.progress, 0.0), 1.0)
        cosw = 0.5 * (1.0 + math.cos(math.pi * clipped))
        sigma_rel_t = self.spec.sigma_rel_final + (
            self.spec.sigma_rel - self.spec.sigma_rel_final
        ) * cosw
        lr_scale_t = self.spec.lr_final_frac + (1.0 - self.spec.lr_final_frac) * cosw
        return sigma_rel_t, lr_scale_t

    def update_rms_a(self, a: torch.Tensor) -> float:
        r = float(a.pow(2).mean().sqrt().item())
        self.rms_a = r if self.rms_a is None else self.spec.rms_beta * self.rms_a + (1.0 - self.spec.rms_beta) * r
        return self.rms_a


def _coeff_stats(coeff: torch.Tensor) -> Dict[str, float]:
    flat = coeff.detach().float().reshape(-1)
    mean = float(flat.mean().item())
    var = float(torch.clamp((flat * flat).mean() - flat.mean() ** 2, min=0.0).item())
    abs_mean = float(flat.abs().mean().item())
    return {
        "coeff_mean": mean,
        "coeff_abs_mean": abs_mean,
        "coeff_snr": abs_mean / (math.sqrt(var) + 1e-12),
    }


@torch.no_grad()
def estimate_recurrent_activity_signal(
    model: CharRNN,
    state: AlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: AlopexCharSpec,
    sigma: float,
) -> Dict[str, Any]:
    batch, steps = x.shape
    hidden = model.cfg.hidden_dim
    k_total = min(int(spec.n_pairs), hidden)
    rows = torch.randperm(hidden, device=state.device, generator=state.gen)[:k_total]
    g_sum = torch.zeros(batch, steps, hidden, device=x.device, dtype=model.W_ih.dtype)
    score_sum = 0.0
    score_count = 0
    coeff_chunks: List[torch.Tensor] = []
    processed = 0

    while processed < k_total:
        k = min(int(spec.pair_chunk), k_total - processed)
        base = state.hadamard[rows[processed : processed + k]].to(dtype=model.W_ih.dtype)
        signs = rademacher((k, batch, 1, 1), x.device, model.W_ih.dtype, state.gen)
        xi = base[:, None, None, :] * signs
        xi_full = xi.expand(k, batch, steps, hidden)
        noise = (sigma * xi_full).reshape(k * batch, steps, hidden)
        x_rep = x.repeat(k, 1)
        y_rep = y.repeat(k, 1)

        logits = model(
            torch.cat([x_rep, x_rep], dim=0),
            noise_a=torch.cat([noise, -noise], dim=0),
            return_cache=False,
        )
        losses = sequence_loss_per_sample(
            logits,
            torch.cat([y_rep, y_rep], dim=0),
            label_smoothing=spec.label_smoothing,
        )
        plus = losses[: k * batch].view(k, batch)
        minus = losses[k * batch :].view(k, batch)
        coeff = (minus - plus) / (2.0 * sigma)

        g_sum.add_((coeff[:, :, None, None] * xi_full).sum(dim=0))
        coeff_chunks.append(coeff.detach())
        score_sum += float(losses.sum().item())
        score_count += int(losses.numel())
        processed += k

    coeff_all = torch.cat([c.reshape(-1) for c in coeff_chunks], dim=0)
    stats = _coeff_stats(coeff_all)
    return {
        "g_a": g_sum / max(1, processed),
        "loss_stream": score_sum / max(1, score_count),
        "effective_k": float(processed),
        "stream_row_mult": float(2 * processed),
        "hidden_coeff_mean": stats["coeff_mean"],
        "hidden_coeff_abs_mean": stats["coeff_abs_mean"],
        "hidden_coeff_snr": stats["coeff_snr"],
    }


@torch.no_grad()
def estimate_head_parameter_signal(
    model: CharRNN,
    state: AlopexState,
    h_seq: torch.Tensor,
    base_logits: torch.Tensor,
    y: torch.Tensor,
    spec: AlopexCharSpec,
    sigma: float,
) -> Dict[str, Any]:
    batch, steps, hidden = h_seq.shape
    vocab = model.cfg.vocab_size
    k_total = min(int(spec.n_pairs), hidden)
    rows = torch.randperm(hidden, device=state.device, generator=state.gen)[:k_total]
    G_W = torch.zeros_like(model.W_out)
    G_b = torch.zeros_like(model.b_out)
    score_sum = 0.0
    score_count = 0
    coeff_chunks: List[torch.Tensor] = []
    processed = 0

    while processed < k_total:
        k = min(int(spec.pair_chunk), k_total - processed)
        base = state.hadamard[rows[processed : processed + k]].to(dtype=model.W_out.dtype)
        out_signs = rademacher((k, vocab, 1), h_seq.device, model.W_out.dtype, state.gen)
        dW = out_signs * base[:, None, :]
        db = rademacher((k, vocab), h_seq.device, model.W_out.dtype, state.gen)
        delta_logits = torch.einsum("bth,kvh->kbtv", h_seq, dW) + db[:, None, None, :]

        plus_logits = (base_logits.unsqueeze(0) + sigma * delta_logits).reshape(k * batch, steps, vocab)
        minus_logits = (base_logits.unsqueeze(0) - sigma * delta_logits).reshape(k * batch, steps, vocab)
        y_rep = y.repeat(k, 1)
        losses = sequence_loss_per_sample(
            torch.cat([plus_logits, minus_logits], dim=0),
            torch.cat([y_rep, y_rep], dim=0),
            label_smoothing=spec.label_smoothing,
        )
        plus = losses[: k * batch].view(k, batch)
        minus = losses[k * batch :].view(k, batch)
        coeff = (minus.mean(dim=1) - plus.mean(dim=1)) / (2.0 * sigma)

        G_W.add_((coeff[:, None, None] * dW).sum(dim=0))
        G_b.add_((coeff[:, None] * db).sum(dim=0))
        coeff_chunks.append(coeff.detach())
        score_sum += float(losses.sum().item())
        score_count += int(losses.numel())
        processed += k

    coeff_all = torch.cat([c.reshape(-1) for c in coeff_chunks], dim=0)
    stats = _coeff_stats(coeff_all)
    return {
        "G_W_out": G_W / max(1, processed),
        "g_b_out": G_b / max(1, processed),
        "loss_stream": score_sum / max(1, score_count),
        "effective_k": float(processed),
        "stream_row_mult": float(2 * processed),
        "head_coeff_mean": stats["coeff_mean"],
        "head_coeff_abs_mean": stats["coeff_abs_mean"],
        "head_coeff_snr": stats["coeff_snr"],
    }


@torch.no_grad()
def alopex_train_step(
    model: CharRNN,
    state: AlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: AlopexCharSpec,
) -> Dict[str, float]:
    model.eval()
    assert_alopex_gradient_free(model)
    state.global_step += 1
    sigma_rel_t, lr_scale_t = state.schedules()
    lr_hidden = spec.lr_hidden * lr_scale_t
    lr_head = spec.lr_head * lr_scale_t

    logits, cache = model(x, return_cache=True)
    hard_loss = float(sequence_loss_per_sample(logits, y, 0.0).mean().item())
    objective_loss = float(sequence_loss_per_sample(logits, y, spec.label_smoothing).mean().item())
    rms_a = state.update_rms_a(cache["a_seq"])
    sigma_hidden = max(spec.sigma_min, sigma_rel_t * rms_a)
    sigma_head = max(
        spec.sigma_min,
        spec.sigma_head_rel * float(model.W_out.pow(2).mean().sqrt().item()),
    )

    hidden_est = estimate_recurrent_activity_signal(model, state, x, y, spec, sigma_hidden)
    g_a = hidden_est["g_a"]
    denom = max(1, x.shape[0] * x.shape[1])
    G_W_ih = torch.einsum("bth,btv->hv", g_a, cache["x_onehot"]) / denom
    G_W_hh = torch.einsum("bth,btj->hj", g_a, cache["h_prev"]) / denom
    g_b_h = g_a.mean(dim=(0, 1))

    head_est = estimate_head_parameter_signal(
        model,
        state,
        cache["h_seq"],
        cache["logits"],
        y,
        spec,
        sigma_head,
    )

    state.slots["W_ih"].step(model.W_ih, G_W_ih, lr_hidden, spec)
    state.slots["W_hh"].step(model.W_hh, G_W_hh, lr_hidden, spec)
    state.slots["b_h"].step(model.b_h, g_b_h, lr_hidden, spec)
    state.slots["W_out"].step(model.W_out, head_est["G_W_out"], lr_head, spec)
    state.slots["b_out"].step(model.b_out, head_est["g_b_out"], lr_head, spec)
    assert_alopex_gradient_free(model)

    return {
        "batch_hard_loss": hard_loss,
        "train_objective_loss": objective_loss,
        "sigma_hidden": float(sigma_hidden),
        "sigma_head": float(sigma_head),
        "lr_scale_t": float(lr_scale_t),
        "hidden_loss_stream": float(hidden_est["loss_stream"]),
        "head_loss_stream": float(head_est["loss_stream"]),
        "hidden_effective_k": float(hidden_est["effective_k"]),
        "head_effective_k": float(head_est["effective_k"]),
        "hidden_stream_row_mult": float(hidden_est["stream_row_mult"]),
        "head_stream_row_mult": float(head_est["stream_row_mult"]),
        "hidden_coeff_abs_mean": float(hidden_est["hidden_coeff_abs_mean"]),
        "hidden_coeff_snr": float(hidden_est["hidden_coeff_snr"]),
        "head_coeff_abs_mean": float(head_est["head_coeff_abs_mean"]),
        "head_coeff_snr": float(head_est["head_coeff_snr"]),
        "W_hh_rms": float(model.W_hh.pow(2).mean().sqrt().item()),
        "W_out_rms": float(model.W_out.pow(2).mean().sqrt().item()),
    }


@torch.no_grad()
def evaluate_lm(
    model: CharRNN,
    data: torch.Tensor,
    run: RunConfig,
    batches: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(run.seed + 9000 if seed is None else seed)
    total_loss = 0.0
    total_n = 0
    n_batches = batches if batches is not None else run.eval_batches
    for _ in range(n_batches):
        x, y = make_batch(data, run.batch_size, run.seq_len, device, gen)
        logits = model(x)
        loss = sequence_loss_per_sample(logits, y, 0.0)
        total_loss += float(loss.sum().item())
        total_n += int(loss.numel())
    return metrics_from_loss(total_loss / max(1, total_n))


@torch.no_grad()
def generate_text(
    model: CharRNN,
    stoi: Dict[str, int],
    itos: Dict[int, str],
    prompt: str = "\n",
    length: int = 400,
    temperature: float = 0.8,
) -> str:
    model.eval()
    device = next(model.parameters()).device
    h = torch.zeros(1, model.cfg.hidden_dim, device=device, dtype=model.W_ih.dtype)
    chars = list(prompt)
    if not chars:
        chars = [itos[0]]
    # Consume all but the final prompt token here.  The generation loop then
    # consumes the final token exactly once before drawing the next token.
    for ch in chars[:-1]:
        idx = torch.tensor([stoi.get(ch, 0)], device=device, dtype=torch.long)
        _, h, _ = model.step(idx, h)
    idx = torch.tensor([stoi.get(chars[-1], 0)], device=device, dtype=torch.long)
    for _ in range(length):
        _, h, logits = model.step(idx, h)
        probs = F.softmax(logits.squeeze(0) / max(1e-6, temperature), dim=-1)
        idx = torch.multinomial(probs, num_samples=1)
        chars.append(itos[int(idx.item())])
    return "".join(chars)


def _base_history_row(
    method: str,
    optimizer: str,
    model: CharRNN,
    text_data: TextData,
    run: RunConfig,
    epoch: int = 0,
) -> Dict[str, Any]:
    train_ev = evaluate_lm(model, text_data.train_data, run, seed=run.seed + 1200 + epoch)
    val_ev = evaluate_lm(model, text_data.val_data, run, seed=run.seed + 2200 + epoch)
    return {
        "method": method,
        "optimizer": optimizer,
        "epoch": epoch,
        "train_loss": train_ev["loss"],
        "train_bpc": train_ev["bpc"],
        "train_ppl": train_ev["ppl"],
        "val_loss": val_ev["loss"],
        "val_bpc": val_ev["bpc"],
        "val_ppl": val_ev["ppl"],
        "elapsed_sec": 0.0,
        "initial_row": epoch == 0,
    }


def train_alopex_char_rnn(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    text_data: TextData,
    run: RunConfig,
    spec: AlopexCharSpec,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    assert_alopex_gradient_free(model)
    state = AlopexState(model, spec, seed=run.seed)
    train_gen = torch.Generator().manual_seed(run.seed + 3100)
    history: List[Dict[str, Any]] = [
        _base_history_row(spec.name, spec.optimizer, model, text_data, run, epoch=0)
    ]
    best = {
        "epoch": 0,
        "val_loss": history[0]["val_loss"],
        "val_bpc": history[0]["val_bpc"],
        "state_dict": clone_cpu_state_dict(model),
    }
    t0 = time.time()

    for epoch in range(1, run.epochs + 1):
        epoch_t0 = time.time()
        horizon = max(1, int(spec.schedule_horizon_epochs) - 1)
        state.progress = min(1.0, (epoch - 1) / horizon)
        batch_metrics = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(text_data.train_data, run.batch_size, run.seq_len, device, train_gen)
            batch_metrics.append(alopex_train_step(model, state, x, y, spec))

        row: Dict[str, Any] = {"method": spec.name, "optimizer": spec.optimizer, "epoch": epoch}
        for key in batch_metrics[0]:
            row[key] = float(np.mean([bm[key] for bm in batch_metrics]))
        if epoch % run.eval_every == 0 or epoch == run.epochs:
            train_ev = evaluate_lm(model, text_data.train_data, run, seed=run.seed + 1200 + epoch)
            val_ev = evaluate_lm(model, text_data.val_data, run, seed=run.seed + 2200 + epoch)
            row.update({
                "train_loss": train_ev["loss"],
                "train_bpc": train_ev["bpc"],
                "train_ppl": train_ev["ppl"],
                "val_loss": val_ev["loss"],
                "val_bpc": val_ev["bpc"],
                "val_ppl": val_ev["ppl"],
            })
            if val_ev["loss"] < best["val_loss"]:
                best.update({
                    "epoch": epoch,
                    "val_loss": val_ev["loss"],
                    "val_bpc": val_ev["bpc"],
                    "state_dict": clone_cpu_state_dict(model),
                })
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(
            f"[{spec.name}] epoch={epoch:03d} "
            f"train_loss={row.get('train_loss', float('nan')):.4f} "
            f"val_bpc={row.get('val_bpc', float('nan')):.3f} "
            f"best={best['val_bpc']:.3f}@{best['epoch']} "
            f"K={row.get('hidden_effective_k', float('nan')):.0f}"
        )

    elapsed = time.time() - t0
    best_model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=best["state_dict"])
    sample = generate_text(best_model, text_data.stoi, text_data.itos, "\n", run.sample_len)
    return {
        "method": spec.name,
        "optimizer": spec.optimizer,
        "history": history,
        "best": {k: v for k, v in best.items() if k != "state_dict"},
        "elapsed_sec": elapsed,
        "sample": sample,
        "model": model,
    }


def train_adamw_char_rnn(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    text_data: TextData,
    run: RunConfig,
    spec: AdamWSpec,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=True, initial_state=initial_state)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=spec.lr,
        betas=spec.betas,
        eps=spec.eps,
        weight_decay=spec.weight_decay,
    )
    train_gen = torch.Generator().manual_seed(run.seed + 4100)
    history: List[Dict[str, Any]] = [
        _base_history_row(spec.name, spec.optimizer, model, text_data, run, epoch=0)
    ]
    best = {
        "epoch": 0,
        "val_loss": history[0]["val_loss"],
        "val_bpc": history[0]["val_bpc"],
        "state_dict": clone_cpu_state_dict(model),
    }
    t0 = time.time()

    for epoch in range(1, run.epochs + 1):
        epoch_t0 = time.time()
        losses = []
        model.train()
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(text_data.train_data, run.batch_size, run.seq_len, device, train_gen)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = sequence_loss_per_sample(logits, y, 0.0).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            opt.step()
            losses.append(float(loss.item()))

        row: Dict[str, Any] = {
            "method": spec.name,
            "optimizer": spec.optimizer,
            "epoch": epoch,
            "train_objective_loss": float(np.mean(losses)),
            "batch_hard_loss": float(np.mean(losses)),
        }
        if epoch % run.eval_every == 0 or epoch == run.epochs:
            train_ev = evaluate_lm(model, text_data.train_data, run, seed=run.seed + 1200 + epoch)
            val_ev = evaluate_lm(model, text_data.val_data, run, seed=run.seed + 2200 + epoch)
            row.update({
                "train_loss": train_ev["loss"],
                "train_bpc": train_ev["bpc"],
                "train_ppl": train_ev["ppl"],
                "val_loss": val_ev["loss"],
                "val_bpc": val_ev["bpc"],
                "val_ppl": val_ev["ppl"],
            })
            if val_ev["loss"] < best["val_loss"]:
                best.update({
                    "epoch": epoch,
                    "val_loss": val_ev["loss"],
                    "val_bpc": val_ev["bpc"],
                    "state_dict": clone_cpu_state_dict(model),
                })
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(
            f"[{spec.name}] epoch={epoch:03d} "
            f"train_loss={row.get('train_loss', float('nan')):.4f} "
            f"val_bpc={row.get('val_bpc', float('nan')):.3f} "
            f"best={best['val_bpc']:.3f}@{best['epoch']}"
        )

    elapsed = time.time() - t0
    best_model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=best["state_dict"])
    sample = generate_text(best_model, text_data.stoi, text_data.itos, "\n", run.sample_len)
    return {
        "method": spec.name,
        "optimizer": spec.optimizer,
        "history": history,
        "best": {k: v for k, v in best.items() if k != "state_dict"},
        "elapsed_sec": elapsed,
        "sample": sample,
        "model": model,
    }


def summarize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    hist = result["history"]
    final = hist[-1]
    best = result["best"]
    return {
        "method": result["method"],
        "optimizer": result["optimizer"],
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_bpc": float(best["val_bpc"]),
        "final_train_loss": float(final.get("train_loss", float("nan"))),
        "final_train_bpc": float(final.get("train_bpc", float("nan"))),
        "final_val_loss": float(final.get("val_loss", float("nan"))),
        "final_val_bpc": float(final.get("val_bpc", float("nan"))),
        "elapsed_sec": float(result["elapsed_sec"]),
    }


def strip_model(result: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in result.items() if k != "model"}


def save_results(
    results: List[Dict[str, Any]],
    run: RunConfig,
    model_cfg: CharRNNConfig,
    alopex_spec: AlopexCharSpec,
    adamw_spec: AdamWSpec,
    text_data: TextData,
    experiment_dir: Optional[Path] = None,
) -> Path:
    base = experiment_dir or resolve_experiment_dir()
    results_dir = Path(run.results_dir)
    if not results_dir.is_absolute():
        results_dir = base / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"alopex_v53_char_rnn_v42_correlative_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        "run_config": asdict(run),
        "model_config": asdict(model_cfg),
        "optimizer_specs": {
            alopex_spec.name: asdict(alopex_spec),
            adamw_spec.name: asdict(adamw_spec),
        },
        "vocab_size": text_data.vocab_size,
        "methods": [r["method"] for r in results],
        "summary_rows": [summarize_result(r) for r in results],
        "histories": [strip_model(r) for r in results],
    }
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    return path


def make_common_initial_state(model_cfg: CharRNNConfig, run: RunConfig) -> Dict[str, torch.Tensor]:
    model = make_model(model_cfg, torch.device(run.device), run.seed, requires_grad=False)
    return clone_cpu_state_dict(model)


def run_short_comparison(
    text_data: TextData,
    run: Optional[RunConfig] = None,
    alopex_spec: Optional[AlopexCharSpec] = None,
    adamw_spec: Optional[AdamWSpec] = None,
) -> Dict[str, Any]:
    run = run or RunConfig(epochs=2, steps_per_epoch=10, eval_batches=4, batch_size=16, seq_len=32)
    alopex_spec = alopex_spec or AlopexCharSpec(n_pairs=32, pair_chunk=4)
    adamw_spec = adamw_spec or AdamWSpec()
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=32)
    initial_state = make_common_initial_state(model_cfg, run)
    alopex = train_alopex_char_rnn(initial_state, model_cfg, text_data, run, alopex_spec)
    adamw = train_adamw_char_rnn(initial_state, model_cfg, text_data, run, adamw_spec)
    return {
        "model_config": model_cfg,
        "run_config": run,
        "results": [alopex, adamw],
        "summary_rows": [summarize_result(alopex), summarize_result(adamw)],
    }


def run_tiny_alopex_overfit_check() -> Dict[str, Any]:
    synthetic = ("abc abc abc abc\n" * 256)
    text_data = build_text_data(synthetic, train_frac=0.80)
    run = RunConfig(
        seed=21,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=8,
        seq_len=12,
        epochs=3,
        steps_per_epoch=20,
        eval_batches=8,
        sample_len=40,
    )
    spec = AlopexCharSpec(
        n_pairs=16,
        pair_chunk=4,
        lr_hidden=5e-3,
        lr_head=5e-3,
        schedule_horizon_epochs=3,
    )
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=16)
    initial_state = make_common_initial_state(model_cfg, run)
    result = train_alopex_char_rnn(initial_state, model_cfg, text_data, run, spec)
    initial_train = float(result["history"][0]["train_loss"])
    final_train = float(result["history"][-1]["train_loss"])
    initial_val = float(result["history"][0]["val_loss"])
    final_val = float(result["history"][-1]["val_loss"])
    if not (final_train < initial_train and final_val < initial_val):
        raise AssertionError(
            "Tiny Alopex overfit check did not improve: "
            f"train {initial_train:.4f}->{final_train:.4f}, "
            f"val {initial_val:.4f}->{final_val:.4f}"
        )
    return {
        "summary": summarize_result(result),
        "initial_train_loss": initial_train,
        "final_train_loss": final_train,
        "initial_val_loss": initial_val,
        "final_val_loss": final_val,
    }


def run_smoke_tests() -> Dict[str, Any]:
    synthetic = (
        "To be, or not to be, that is the question:\n"
        "Whether tis nobler in the mind to suffer\n"
    ) * 64
    text_data = build_text_data(synthetic, train_frac=0.80)
    run = RunConfig(
        seed=7,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=4,
        seq_len=12,
        epochs=1,
        steps_per_epoch=1,
        eval_batches=2,
        sample_len=40,
    )
    spec = AlopexCharSpec(n_pairs=8, pair_chunk=4, lr_hidden=2e-3, lr_head=2e-3)
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=16)
    initial_state = make_common_initial_state(model_cfg, run)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    state = AlopexState(model, spec, seed=run.seed)
    gen = torch.Generator().manual_seed(run.seed + 1)
    x, y = make_batch(text_data.train_data, run.batch_size, run.seq_len, device, gen)
    before = clone_cpu_state_dict(model)
    metrics = alopex_train_step(model, state, x, y, spec)
    after = clone_cpu_state_dict(model)
    changed = {name: not torch.allclose(before[name], after[name]) for name in before}
    if not all(changed.values()):
        raise AssertionError(f"Expected all Alopex tensors to change, got {changed}")
    assert_alopex_gradient_free(model)
    for key in ("hidden_coeff_abs_mean", "head_coeff_abs_mean", "hidden_coeff_snr", "head_coeff_snr"):
        val = metrics[key]
        if not math.isfinite(val) or val <= 0.0:
            raise AssertionError(f"Expected positive finite {key}, got {val}")

    short = run_short_comparison(
        text_data,
        run=RunConfig(
            seed=11,
            device=run.device,
            batch_size=4,
            seq_len=12,
            epochs=1,
            steps_per_epoch=2,
            eval_batches=2,
            sample_len=40,
        ),
        alopex_spec=AlopexCharSpec(n_pairs=8, pair_chunk=4, lr_hidden=2e-3, lr_head=2e-3),
        adamw_spec=AdamWSpec(lr=2e-3),
    )
    overfit = run_tiny_alopex_overfit_check()
    return {
        "one_step_metrics": metrics,
        "changed": changed,
        "short_summary_rows": short["summary_rows"],
        "overfit_check": overfit,
    }


if __name__ == "__main__":
    out = run_smoke_tests()
    print(json.dumps(json_ready(out), indent=2))
