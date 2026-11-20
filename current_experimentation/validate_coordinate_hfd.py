"""Fresh, reproducible validation of the notebook's frozen Coordinate-HFD v1.

Run from the repository root with current_experimentation/.venv/bin/python.
The extracted core preserves the notebook's forward credit and actuator exactly.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

import coordinate_hfd_v1_core as c

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hfd_cifar10_results"
DATA = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sync():
    torch.cuda.synchronize()


def loaders(seed, calibration=False, batch_size=128):
    train = datasets.CIFAR10(DATA, train=True, download=False, transform=c.train_transform)
    test = datasets.CIFAR10(DATA, train=False, download=False, transform=c.test_transform)
    if calibration:
        labels = torch.tensor(train.targets)
        g = torch.Generator().manual_seed(1519)
        val_idx, train_idx = [], []
        for label in range(10):
            idx = torch.where(labels == label)[0]
            idx = idx[torch.randperm(len(idx), generator=g)]
            val_idx.extend(idx[:500].tolist())
            train_idx.extend(idx[500:].tolist())
        test = Subset(datasets.CIFAR10(DATA, train=True, download=False,
                                      transform=c.test_transform), val_idx)
        train = Subset(train, train_idx)
        save("calibration_split.json", {"seed": 1519, "train_indices": train_idx,
                                         "validation_indices": val_idx})
    common = dict(num_workers=4, pin_memory=True, persistent_workers=True,
                  worker_init_fn=c.seed_worker)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(seed), **common)
    test_loader = DataLoader(test, batch_size=512, shuffle=False,
                             generator=torch.Generator().manual_seed(seed + 100000), **common)
    return train_loader, test_loader


@contextlib.contextmanager
def forbid_reverse_mode():
    """Fail closed if any HFD code attempts a reverse-mode or retained-gradient API."""
    def prohibited(*args, **kwargs):
        raise RuntimeError("Strict HFD invariant violated: reverse-mode API called")
    with contextlib.ExitStack() as stack:
        for obj, name in [(torch.Tensor, "backward"), (torch.autograd, "backward"),
                          (torch.autograd, "grad"), (torch.Tensor, "retain_grad"),
                          (torch.Tensor, "register_hook"),
                          (torch.nn.Module, "register_backward_hook"),
                          (torch.nn.Module, "register_full_backward_hook")]:
            stack.enter_context(patch.object(obj, name, prohibited))
        stack.enter_context(torch.no_grad())
        yield


def audit():
    c.set_seed(1523)
    train, _ = loaders(1523, batch_size=32)
    images, targets = next(iter(train))
    images, targets = images.cuda(), targets.cuda()
    c.set_seed(1523)
    model = c.ResidualMLP().cuda()
    rows = c.CyclicCoordinateSchedule(512, c.K_LIST, 999).next("cuda")
    cache = c.primal_cache(model, images, targets)
    estimates = {}
    for dtype in [torch.bfloat16, torch.float32]:
        c.TANGENT_DTYPE = dtype
        estimates[str(dtype)] = c.coordinate_directional_derivatives(model, cache, rows)
    c.TANGENT_DTYPE = torch.bfloat16
    logits, acts = c.forward_capture_for_audit(model, images)
    F.cross_entropy(logits, targets, label_smoothing=c.LABEL_SMOOTHING).backward()
    result = {"batch_size": 32, "seed": 1523, "coordinate_seed": 999,
              "reverse_mode_batches": 1, "precisions": {}}
    for dtype, dls in estimates.items():
        layers = []
        for i, (a, r, dl) in enumerate(zip(acts, rows, dls)):
            exact = (a.grad * len(targets))[:, r]
            layers.append({"layer": i, "K": len(r),
                           "cosine": F.cosine_similarity(exact.flatten(), dl.flatten(), dim=0).item(),
                           "relative_error": ((dl-exact).norm()/exact.norm()).item()})
        result["precisions"][dtype] = {"layers": layers,
            "min_selected_jvp_cosine": min(x["cosine"] for x in layers),
            "max_selected_jvp_relative_error": max(x["relative_error"] for x in layers)}
    fp32grads = c.hfd_parameter_gradients(model, cache, rows, estimates["torch.float32"])
    local = []
    for i, (layer, r, gw, gb) in enumerate(zip([model.inp]+list(model.blocks), rows,
                                              fp32grads[::2], fp32grads[1::2])):
        scale = 512 / len(r)
        exact = layer.weight.grad[r] * scale
        local.append({"layer": i,
                      "selected_weight_relative_error": ((gw[r]-exact).norm()/exact.norm()).item(),
                      "selected_bias_relative_error": ((gb[r]-layer.bias.grad[r]*scale).norm()/
                                                        (layer.bias.grad[r]*scale).norm()).item(),
                      "unselected_rows_zero": bool(torch.count_nonzero(gw).item() <= len(r)*gw.shape[1])})
    result["local_gradient_checks_fp32"] = local
    result["head_weight_relative_error"] = ((fp32grads[-2]-model.head.weight.grad).norm()/model.head.weight.grad.norm()).item()
    result["primal_logits_max_absolute_error"] = (cache["logits"]-logits.detach()).abs().max().item()
    bf = result["precisions"]["torch.bfloat16"]
    result.update(bf)
    result["passed"] = bf["min_selected_jvp_cosine"] > .999
    save("audit.json", result)
    print("AUDIT", json.dumps(result), flush=True)
    assert result["passed"], "BF16 audit failed; do not train"
    assert max(x["selected_weight_relative_error"] for x in local) < 1e-4
    return result


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    sums = torch.zeros(4, device="cuda", dtype=torch.float64)
    for images, targets in loader:
        images, targets = images.cuda(non_blocking=True), targets.cuda(non_blocking=True)
        logits = model(images)
        sums[0] += F.cross_entropy(logits, targets, reduction="sum")
        sums[1] += F.cross_entropy(logits, targets, reduction="sum", label_smoothing=.05)
        sums[2] += (logits.argmax(-1) == targets).sum()
        sums[3] += len(targets)
    loss, smooth, correct, n = sums.tolist()
    model.train()
    return {"loss": loss/n, "smoothed_loss": smooth/n, "accuracy": correct/n}


def train(method, seed, epochs, lr, name, calibration=False, max_steps=None,
          K_list=None, schedule_factory=None):
    K_list = list(c.K_LIST if K_list is None else K_list)
    if len(K_list) != 7 or any(not isinstance(k, int) or not 1 <= k <= 512 for k in K_list):
        raise ValueError("K_list must contain seven integer coordinate budgets in [1, 512]")
    c.set_seed(seed)
    c.gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_loader, test_loader = loaders(seed, calibration)
    model = c.ResidualMLP().cuda()
    init_hash = digest(model.parameters())
    if method == "hfd":
        model.requires_grad_(False)
        opt = c.CoordinateHFDAdam(model)
        schedule = (schedule_factory or c.CyclicCoordinateSchedule)(512, K_list, seed)
    else:
        # Match the frozen HFD actuator: decay matrices, do not decay biases.
        opt = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": .01},
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ], lr=lr, betas=(.9, .999), eps=1e-8)
    total_steps = min(epochs*len(train_loader), max_steps) if max_steps else epochs*len(train_loader)
    curve, step, examples = [], 0, 0
    first_batch_hash = None
    guard = forbid_reverse_mode() if method == "hfd" else contextlib.nullcontext()
    sync()
    started = time.perf_counter()
    with guard:
        for epoch in range(1, epochs+1):
            sync()
            t0 = time.perf_counter()
            loss_sum, correct, n = 0.0, 0, 0
            for images, targets in train_loader:
                if first_batch_hash is None:
                    first_batch_hash = digest([images, targets])
                images, targets = images.cuda(non_blocking=True), targets.cuda(non_blocking=True)
                step += 1
                step_lr = c.cosine_lr(lr, step, total_steps)
                if method == "hfd":
                    cache = c.primal_cache(model, images, targets)
                    rows = schedule.next("cuda")
                    dls = c.coordinate_directional_derivatives(model, cache, rows)
                    grads = c.hfd_parameter_gradients(model, cache, rows, dls)
                    opt.step(grads, step_lr)
                    logits = cache["logits"]
                    loss = F.cross_entropy(logits, targets, label_smoothing=.05)
                    assert all(p.grad is None for p in model.parameters())
                else:
                    logits = model(images)
                    loss = F.cross_entropy(logits, targets, label_smoothing=.05)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    for group in opt.param_groups:
                        group["lr"] = step_lr
                    opt.step()
                batch_loss = loss.item()
                if not math.isfinite(batch_loss):
                    save(name+"_failure.json", {"step": step, "epoch": epoch, "nan_or_divergence": True})
                    raise FloatingPointError(f"Nonfinite loss in {name}, step {step}")
                n += len(targets)
                examples += len(targets)
                loss_sum += batch_loss * len(targets)
                correct += (logits.argmax(-1) == targets).sum().item()
                if max_steps and step >= max_steps:
                    break
            sync()
            training_seconds = time.perf_counter() - t0
            tensors = list(model.parameters())
            if method == "hfd":
                tensors += opt.m + opt.v
            else:
                tensors += [v for state in opt.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
            assert all(bool(torch.isfinite(t).all()) for t in tensors), "Nonfinite parameters/moments"
            if method == "hfd":
                assert all(t.dtype == torch.float32 for t in tensors)
            eval_start = time.perf_counter()
            test = evaluate(model, test_loader)
            sync()
            eval_seconds = time.perf_counter() - eval_start
            assert math.isfinite(test["loss"])
            row = {"epoch": epoch, "train_loss": loss_sum/n, "train_accuracy": correct/n,
                   "test_loss": test["loss"], "test_smoothed_loss": test["smoothed_loss"],
                   "test_accuracy": test["accuracy"], "seconds": training_seconds,
                   "evaluation_seconds": eval_seconds, "examples": n, "last_lr": step_lr}
            curve.append(row)
            save(name+"_progress.json", {"method": method, "seed": seed, "curve": curve})
            print(f"{name} epoch={epoch:02d}/{epochs} train={row['train_accuracy']:.4f} "
                  f"eval={test['accuracy']:.4f} loss={loss_sum/n:.4f} sec={training_seconds:.2f}", flush=True)
            if max_steps and step >= max_steps:
                break
    sync()
    total_seconds = time.perf_counter() - started
    training_seconds = sum(x["seconds"] for x in curve)
    last, best = curve[-1], max(curve, key=lambda x: x["test_accuracy"])
    result = {"seed": seed, "method": method, "lr": lr, "epochs": len(curve), "steps": step,
              "K": K_list if method == "hfd" else None,
              "coordinate_schedule": type(schedule).__name__ if method == "hfd" else None,
              "evaluation_split": "held_out_training_validation" if calibration else "official_test",
              "final_train_loss": last["train_loss"], "final_train_accuracy": last["train_accuracy"],
              "final_test_loss": last["test_loss"], "final_test_accuracy": last["test_accuracy"],
              "best_test_accuracy": best["test_accuracy"], "best_test_epoch": best["epoch"],
              "total_seconds": total_seconds, "seconds_per_epoch": total_seconds/len(curve),
              "training_only_seconds": training_seconds,
              "training_only_seconds_per_epoch": training_seconds/len(curve),
              "examples_per_second": examples/total_seconds,
              "training_only_examples_per_second": examples/training_seconds,
              "mean_training_step_seconds": training_seconds/step,
              "peak_vram_mb": torch.cuda.max_memory_allocated()/1024**2,
              "peak_reserved_vram_mb": torch.cuda.max_memory_reserved()/1024**2,
              "nan_or_divergence": False, "initial_parameters_sha256": init_hash,
              "first_augmented_batch_sha256": first_batch_hash,
              "strict_forward_guard_active": method == "hfd", "curve": curve}
    save(name+".json", result)
    if not calibration and not max_steps:
        torch.save({"model": model.state_dict(), "seed": seed, "method": method,
                    "epochs": epochs}, OUT/(name+"_final.pt"))
    return result


def profile_hfd():
    c.set_seed(1523)
    loader, _ = loaders(1523)
    images, targets = next(iter(loader))
    images, targets = images.cuda(), targets.cuda()
    model = c.ResidualMLP().cuda().requires_grad_(False)
    opt = c.CoordinateHFDAdam(model)
    sched = c.CyclicCoordinateSchedule(512, c.K_LIST, 1523)
    def step(record=False):
        scope = torch.profiler.record_function if record else lambda name: contextlib.nullcontext()
        with scope("hfd_primal"):
            cache = c.primal_cache(model, images, targets)
        with scope("hfd_forward_jvp"):
            rows = sched.next("cuda")
            dls = c.coordinate_directional_derivatives(model, cache, rows)
        with scope("hfd_local_gradients"):
            grads = c.hfd_parameter_gradients(model, cache, rows, dls)
        with scope("hfd_adam_actuator"):
            opt.step(grads, .006)
    with forbid_reverse_mode():
        for _ in range(5): step()
        sync()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(10): step(True)
            sync()
    events = prof.key_averages()
    report = [{"name": x.key, "calls": x.count,
               "self_cuda_time_us": x.self_device_time_total,
               "total_cuda_time_us": x.device_time_total,
               "self_cpu_time_us": x.self_cpu_time_total} for x in events]
    report.sort(key=lambda x: x["self_cuda_time_us"], reverse=True)
    save("hfd_profile.json", {"steps": 10, "events": report,
                               "note": "Separate warmed-up profiling run; excluded from training timings."})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["audit", "initial", "full", "profile", "all"], default="all")
    parser.add_argument("--resume-completed", action="store_true",
                        help="Keep completed 50-epoch runs and restart any unfinished run from its seed")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required: CPU results do not satisfy this experiment"
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = {"gpu": torch.cuda.get_device_name(), "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "cuda": torch.version.cuda, "pytorch": torch.__version__, "python": platform.python_version(),
                "cpu_threads": torch.get_num_threads(), "tf32": False,
                "notebook_sha256": hashlib.sha256((Path(__file__).parent/"coordinate_hfd_v1_cifar10_rtx3080.ipynb").read_bytes()).hexdigest(),
                "core_sha256": hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not (OUT / "environment.json").exists():
        save("environment.json", metadata)
    save(f"environment_{args.phase}.json", metadata)
    if args.phase in ["audit", "initial", "all"]:
        audit()
    if args.phase in ["initial", "all"]:
        smoke = train("hfd", 1523, 1, .006, "smoke_100_steps", max_steps=100)
        assert smoke["final_test_accuracy"] > .2
        train("hfd", 1523, 10, .006, "hfd_10_epoch")
        calibration = []
        for lr in c.ADAMW_LR_CANDIDATES:
            calibration.append(train("adamw", 1519, 10, lr, f"calibration_adamw_{lr:g}", calibration=True))
        # Predeclared selection: final held-out validation accuracy; lower loss breaks a tie.
        selected = max(calibration, key=lambda x: (x["final_test_accuracy"], -x["final_test_loss"]))["lr"]
        save("selection.json", {"selected_lr": selected, "criterion": "final_epoch_validation_accuracy_then_lower_loss",
                                "test_set_used_for_selection": False})
        train("adamw", 1523, 10, selected, "adamw_10_epoch")
    if args.phase in ["full", "all"]:
        audit_result = json.loads((OUT/"audit.json").read_text())
        assert audit_result["passed"]
        hfd10 = json.loads((OUT/"hfd_10_epoch.json").read_text())
        assert hfd10["final_test_accuracy"] > .2
        selected = json.loads((OUT/"selection.json").read_text())["selected_lr"]
        for seed in c.SEEDS:
            for method, lr in [("hfd", .006), ("adamw", selected)]:
                name = f"{method}_seed_{seed}"
                if (OUT/(name+".json")).exists():
                    if not args.resume_completed:
                        raise FileExistsError(f"Refusing to overwrite completed run {name}; use --resume-completed")
                    existing = json.loads((OUT/(name+".json")).read_text())
                    assert existing["method"] == method and existing["seed"] == seed
                    assert existing["lr"] == lr and existing["epochs"] == 50
                    assert existing["steps"] == 19500 and len(existing["curve"]) == 50
                    assert not existing["nan_or_divergence"]
                    assert (OUT/(name+"_final.pt")).exists()
                    print(f"Keeping completed run {name}", flush=True)
                    continue
                progress = OUT/(name+"_progress.json")
                if progress.exists():
                    progress.rename(OUT/(name+f"_interrupted_progress_{int(time.time())}.json"))
                    print(f"Restarting unfinished run {name} from initialization", flush=True)
                train(method, seed, 50, lr, name)
    if args.phase in ["profile", "all"]:
        profile_hfd()


if __name__ == "__main__":
    main()
