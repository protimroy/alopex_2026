"""Build v46 from the validated v45 model and trainer cells."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path


ROOT = Path(__file__).parent
SOURCE = ROOT / "alopex_bia_v45_corrected_deep_mlp.ipynb"
TARGET = ROOT / "alopex_bia_v46_depth_scaling_law.ipynb"


def cell(kind: str, source: str) -> dict:
    out = {
        "cell_type": kind,
        "metadata": {},
        "source": textwrap.dedent(source).lstrip("\n").splitlines(keepends=True),
    }
    if kind == "code":
        out["execution_count"] = None
        out["outputs"] = []
    return out


def inherited(notebook: dict, index: int) -> dict:
    old = notebook["cells"][index]
    return {
        "cell_type": old["cell_type"],
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": old["source"],
    }


source_nb = json.loads(SOURCE.read_text())

config = "".join(source_nb["cells"][1]["source"])
config += """

# ============================================================
# v46 fixed-budget depth-law matrix
# ============================================================
DEPTHS = (1, 2, 4, 8)
SEEDS = (1523, 1701, 2027)
FORWARD_BUDGET = 600_000
MAX_BUDGET_EPOCHS = 80
CHECKPOINT_FRACTIONS = (0.25, 0.50, 0.75, 1.00)
RUN_HEADNAT = True
RUN_FULLCORR = True
RUN_ADAMW_CONTEXT = True
ADAMW_CONTEXT_EPOCHS = 32
RESULTS_V46_DIR = "./results_v46"
"""

cells = [
    cell(
        "markdown",
        """
        # Alopex-BIA v46: Fixed-Budget Residual Depth Scaling Law

        v46 estimates a scaling law rather than reporting a best single run.
        It measures depths 1, 2, 4, and 8 at one matched optimizer
        loss-evaluation budget across three common seeds.

        The Alopex depth law is the relationship between final and best accuracy
        and log2 depth at the fixed budget.  Every Alopex step updates exactly one
        residual branch.  The tracked system metric is model replay units, which
        counts the depth of every perturbed downstream replay in addition to the
        logical loss-evaluation budget.

        Headnat is a hybrid diagnostic.  Fullcorr is strictly end-to-end
        gradient-free: its hidden branches and its readout use antithetic forward
        loss comparisons and no backward call.

        AdamW is a contextual accuracy reference only.  It uses a fixed epoch
        count because an equal forward-loss budget would be uninformative for
        backpropagation.
        """,
    ),
    cell("code", config),
    inherited(source_nb, 2),
    inherited(source_nb, 3),
    inherited(source_nb, 4),
    inherited(source_nb, 6),
    cell(
        "code",
        """
        # 5. Fixed-budget depth-law launchers
        def seed_everything_v46(seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)


        def v46_loaders(seed):
            generator = torch.Generator().manual_seed(seed)
            train = DataLoader(
                train_ds,
                batch_size=BATCH_SIZE,
                shuffle=True,
                generator=generator,
                num_workers=NUM_WORKERS,
                pin_memory=(DEVICE == "cuda"),
            )
            test = DataLoader(
                test_ds,
                batch_size=TEST_BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=(DEVICE == "cuda"),
            )
            return train, test


        def v46_step_cost(depth, head_mode, global_step):
            layer_idx = depth - 1 - (global_step % depth)
            k = K_LAST if layer_idx == depth - 1 else K_EARLY
            logical_loss_evals = 1 + 2 * k + (2 * K_HEAD if head_mode == "full_corr" else 0)
            # Base full pass: every residual block and head.  Each paired hidden
            # probe replays the downstream suffix plus head.
            replay_units = (depth + 1) + 2 * k * (depth - layer_idx)
            return logical_loss_evals, replay_units


        def run_alopex_v46(seed, depth, head_mode):
            seed_everything_v46(seed)
            train_loader_v46, test_loader_v46 = v46_loaders(seed)
            model = ResidualTanhMLP([WIDTH] * depth).to(DEVICE)
            trainer = V45HadamardBIATrainer(
                model=model,
                name=f"v46_d{depth}_{head_mode}_s{seed}",
                hidden_mode="roundrobin",
                head_mode=head_mode,
                k_last=K_LAST,
                k_early=K_EARLY,
            )
            checkpoints = [int(FORWARD_BUDGET * fraction) for fraction in CHECKPOINT_FRACTIONS]
            checkpoint_index = 0
            rows, replay_units = [], 0
            global_step, epoch, done = 0, 0, False
            start = time.time()

            while not done and epoch < MAX_BUDGET_EPOCHS:
                for x, y in train_loader_v46:
                    next_loss_cost, next_replay = v46_step_cost(depth, head_mode, global_step)
                    if trainer.forward_evals + next_loss_cost > FORWARD_BUDGET:
                        done = True
                        break
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    train_loss, train_acc = trainer.step(
                        x, y, epoch + 1, MAX_BUDGET_EPOCHS, global_step
                    )
                    replay_units += next_replay
                    global_step += 1

                    while checkpoint_index < len(checkpoints) and trainer.forward_evals >= checkpoints[checkpoint_index]:
                        ev = evaluate_model(model, loader=test_loader_v46)
                        rows.append({
                            "kind": "alopex",
                            "seed": seed,
                            "depth": depth,
                            "head_mode": head_mode,
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "train_loss": train_loss,
                            "train_acc": train_acc,
                            "logical_forward_evals": trainer.forward_evals,
                            "model_replay_units": replay_units,
                            "budget_fraction": checkpoints[checkpoint_index] / FORWARD_BUDGET,
                            "elapsed_sec": time.time() - start,
                            **ev,
                        })
                        checkpoint_index += 1
                epoch += 1

            ev = evaluate_model(model, loader=test_loader_v46)
            if not rows or rows[-1]["logical_forward_evals"] != trainer.forward_evals:
                rows.append({
                    "kind": "alopex",
                    "seed": seed,
                    "depth": depth,
                    "head_mode": head_mode,
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": float("nan"),
                    "train_acc": float("nan"),
                    "logical_forward_evals": trainer.forward_evals,
                    "model_replay_units": replay_units,
                    "budget_fraction": trainer.forward_evals / FORWARD_BUDGET,
                    "elapsed_sec": time.time() - start,
                    **ev,
                })
            best = max(rows, key=lambda row: row["test_acc"])
            final = rows[-1]
            summary = {
                "kind": "alopex",
                "seed": seed,
                "depth": depth,
                "head_mode": head_mode,
                "best_acc": best["test_acc"],
                "best_budget_fraction": best["budget_fraction"],
                "final_acc": final["test_acc"],
                "final_loss": final["test_loss"],
                "logical_forward_evals": final["logical_forward_evals"],
                "model_replay_units": final["model_replay_units"],
                "epochs_completed": epoch,
                "steps_completed": global_step,
                "elapsed_sec": final["elapsed_sec"],
            }
            credit = [{**row, "seed": seed, "depth": depth, "head_mode": head_mode} for row in trainer.credit_log]
            print(
                f"alopex depth={depth} mode={head_mode} seed={seed} "
                f"best={summary['best_acc']:.4f} final={summary['final_acc']:.4f} "
                f"budget={summary['logical_forward_evals'] / FORWARD_BUDGET:.3f}"
            )
            return summary, rows, credit


        def run_adamw_context_v46(seed, depth):
            seed_everything_v46(seed)
            train_loader_v46, test_loader_v46 = v46_loaders(seed)
            model = ResidualTanhMLP([WIDTH] * depth).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            rows, start = [], time.time()
            for epoch in range(1, ADAMW_CONTEXT_EPOCHS + 1):
                model.train()
                for x, y in train_loader_v46:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = smoothed_ce_from_logits(model(x), y, LABEL_SMOOTHING)
                    loss.backward()
                    opt.step()
                ev = evaluate_model(model, loader=test_loader_v46)
                rows.append({
                    "kind": "adamw_context",
                    "seed": seed,
                    "depth": depth,
                    "head_mode": "adamw",
                    "epoch": epoch,
                    "global_step": epoch * len(train_loader_v46),
                    "logical_forward_evals": epoch * len(train_loader_v46),
                    "model_replay_units": float("nan"),
                    "budget_fraction": epoch / ADAMW_CONTEXT_EPOCHS,
                    "elapsed_sec": time.time() - start,
                    **ev,
                })
            best = max(rows, key=lambda row: row["test_acc"])
            final = rows[-1]
            summary = {
                "kind": "adamw_context",
                "seed": seed,
                "depth": depth,
                "head_mode": "adamw",
                "best_acc": best["test_acc"],
                "best_budget_fraction": best["budget_fraction"],
                "final_acc": final["test_acc"],
                "final_loss": final["test_loss"],
                "logical_forward_evals": final["logical_forward_evals"],
                "model_replay_units": float("nan"),
                "epochs_completed": ADAMW_CONTEXT_EPOCHS,
                "steps_completed": ADAMW_CONTEXT_EPOCHS * len(train_loader_v46),
                "elapsed_sec": final["elapsed_sec"],
            }
            print(f"adamw depth={depth} seed={seed} best={summary['best_acc']:.4f}")
            return summary, rows, []
        """,
    ),
    cell(
        "code",
        """
        # 6. Registered matrix: common seeds, depths, and fixed Alopex budget
        summary_rows, history_rows, credit_rows = [], [], []
        modes = []
        if RUN_HEADNAT:
            modes.append("headnat")
        if RUN_FULLCORR:
            modes.append("full_corr")

        for seed in SEEDS:
            for depth in DEPTHS:
                if RUN_ADAMW_CONTEXT:
                    summary, history, credit = run_adamw_context_v46(seed, depth)
                    summary_rows.append(summary)
                    history_rows.extend(history)
                    credit_rows.extend(credit)
                for head_mode in modes:
                    summary, history, credit = run_alopex_v46(seed, depth, head_mode)
                    summary_rows.append(summary)
                    history_rows.extend(history)
                    credit_rows.extend(credit)

        summary_df = pd.DataFrame(summary_rows)
        history_df = pd.DataFrame(history_rows)
        credit_df = pd.DataFrame(credit_rows)
        display(summary_df.sort_values(["kind", "head_mode", "depth", "seed"]))
        """,
    ),
    cell(
        "code",
        """
        # 7. Scaling-law fit and fixed-budget diagnostics
        alopex_df = summary_df.query("kind == 'alopex'").copy()
        law_rows, slope_rows = [], []

        for head_mode, by_mode in alopex_df.groupby("head_mode"):
            for depth, group in by_mode.groupby("depth"):
                law_rows.append({
                    "head_mode": head_mode,
                    "depth": depth,
                    "log2_depth": math.log2(depth),
                    "n_seeds": len(group),
                    "best_acc_mean": group["best_acc"].mean(),
                    "best_acc_std": group["best_acc"].std(ddof=1),
                    "final_acc_mean": group["final_acc"].mean(),
                    "final_acc_std": group["final_acc"].std(ddof=1),
                    "replay_units_mean": group["model_replay_units"].mean(),
                    "elapsed_sec_mean": group["elapsed_sec"].mean(),
                })
            for seed, group in by_mode.groupby("seed"):
                group = group.sort_values("depth")
                x = np.log2(group["depth"].to_numpy(dtype=float))
                for metric in ("best_acc", "final_acc"):
                    slope, intercept = np.polyfit(x, group[metric].to_numpy(dtype=float), 1)
                    slope_rows.append({
                        "head_mode": head_mode,
                        "seed": seed,
                        "metric": metric,
                        "accuracy_points_per_doubling": 100.0 * slope,
                        "intercept": intercept,
                    })

        law_df = pd.DataFrame(law_rows).sort_values(["head_mode", "depth"])
        slope_df = pd.DataFrame(slope_rows)
        slope_summary_df = (
            slope_df.groupby(["head_mode", "metric"])["accuracy_points_per_doubling"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        paired_df = (
            alopex_df.pivot(index=["seed", "depth"], columns="head_mode", values="final_acc")
            .reset_index()
        )
        if {"headnat", "full_corr"}.issubset(paired_df.columns):
            paired_df["fullcorr_minus_headnat_pp"] = 100.0 * (
                paired_df["full_corr"] - paired_df["headnat"]
            )

        print("Fixed-budget Alopex depth law")
        display(law_df)
        print("Accuracy points per depth doubling, fit separately per seed")
        display(slope_summary_df)
        if "fullcorr_minus_headnat_pp" in paired_df:
            print("Strict end-to-end penalty at matched depth and seed")
            display(paired_df[["seed", "depth", "fullcorr_minus_headnat_pp"]])
        """,
    ),
    cell(
        "code",
        """
        # 8. Plots and durable result files
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for head_mode, group in law_df.groupby("head_mode"):
            axes[0].errorbar(
                group["depth"],
                100.0 * group["final_acc_mean"],
                yerr=100.0 * group["final_acc_std"].fillna(0.0),
                marker="o",
                capsize=4,
                label=head_mode,
            )
        axes[0].set_xscale("log", base=2)
        axes[0].set_xticks(DEPTHS)
        axes[0].set_xticklabels(DEPTHS)
        axes[0].set_xlabel("Residual depth")
        axes[0].set_ylabel("Final test accuracy (%)")
        axes[0].set_title(f"Depth law at {FORWARD_BUDGET:,} logical loss evaluations")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        if len(credit_df):
            hidden_credit = (
                credit_df.query("site == 'hidden'")
                .groupby(["head_mode", "depth", "layer"])["eligibility"]
                .mean()
                .reset_index()
            )
            for (head_mode, depth), group in hidden_credit.groupby(["head_mode", "depth"]):
                axes[1].plot(group["layer"], group["eligibility"], marker="o", label=f"{head_mode}, d={depth}")
            axes[1].set_xlabel("Residual layer")
            axes[1].set_ylabel("Mean tanh eligibility")
            axes[1].set_title("Eligibility through depth")
            axes[1].grid(alpha=0.3)
            axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.show()

        results_dir = Path(RESULTS_V46_DIR)
        results_dir.mkdir(exist_ok=True)
        summary_df.to_csv(results_dir / "v46_summary.csv", index=False)
        history_df.to_csv(results_dir / "v46_history.csv", index=False)
        credit_df.to_csv(results_dir / "v46_credit.csv", index=False)
        law_df.to_csv(results_dir / "v46_depth_law.csv", index=False)
        slope_summary_df.to_csv(results_dir / "v46_slope_summary.csv", index=False)
        with open(results_dir / "v46_config.json", "w") as f:
            json.dump({
                "depths": DEPTHS,
                "seeds": SEEDS,
                "forward_budget": FORWARD_BUDGET,
                "modes": modes,
                "k_last": K_LAST,
                "k_early": K_EARLY,
                "max_relative_step": MAX_REL_STEP,
            }, f, indent=2)
        print("Saved v46 outputs to", results_dir)
        """,
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "alopex-2026", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"Wrote {TARGET}")
