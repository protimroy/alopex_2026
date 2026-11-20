"""Generate the standalone ALOPEX-U experiment notebooks.

The notebooks embed the implementation from ``src/alopex_u``. They do not
import the local package and can therefore be copied and run independently.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat as nbf


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src" / "alopex_u"
DESTINATION = PROJECT / "experiments" / "notebooks"

REGIMES = [
    ("null", "Null gap", "The paired residual must be zero and the verifier must never accept a correction."),
    ("small", "Small gap", "Measure sensitivity when the calibrated hidden gradient is only 5% of the known channel."),
    ("medium", "Medium gap", "Primary AdamW test with a calibrated representation gap at lambda=0.25."),
    ("strong", "Strong gap", "Stress stability when the hidden gradient has the same initial norm as the known gradient."),
    ("aligned", "Aligned gap", "Use a withheld copy of classification loss so the gap is exactly aligned with the known gradient."),
    ("orthogonal", "Orthogonal gap", "Use a parameter-space auxiliary objective calibrated orthogonal to the initial known gradient."),
    ("conflicting", "Conflicting gap", "Use a withheld negative classification term so the gap opposes the known gradient."),
    ("noisy", "Noisy gap", "Add independent observation noise to the scalar verifier/probe channel."),
    ("nondifferentiable", "Non-differentiable gap", "Use a quantized representation score; no exact hidden-gradient oracle exists."),
]

MODULES = [
    "protocol.py",
    "base_direction.py",
    "probe_basis.py",
    "residual_estimator.py",
    "correlation_memory.py",
    "gap_geometry.py",
    "verifier_gate.py",
    "experiment_support.py",
    "step_controller.py",
]


def standalone_source(names: list[str]) -> str:
    pieces: list[str] = []
    for name in names:
        source = (SOURCE / name).read_text(encoding="utf-8")
        source = re.sub(r"^from __future__ import annotations\n", "", source, flags=re.MULTILINE)
        source = re.sub(
            r"^from \.[^\n]+ import \([\s\S]*?^\)\n",
            "",
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(r"^from \.[^\n]+\n", "", source, flags=re.MULTILINE)
        pieces.append(f"# ---- embedded from {name} ----\n{source}")
    return "\n\n".join(pieces)


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def experiment_notebook(regime: str, title: str, purpose: str, optimizer: str = "adamw"):
    optimizer_title = "Muon" if optimizer == "muon" else "AdamW"
    methods = "tuple(m for m in METHODS if m != 'adamw_full')" if regime == "nondifferentiable" else "METHODS"
    notebook = nbf.v4.new_notebook()
    notebook.metadata.update(
        {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "alopex_u": {"version": "0.1", "regime": regime, "optimizer": optimizer, "standalone": True},
        }
    )
    notebook.cells = [
        markdown(
            f"""
# ALOPEX-U Phase A — {title} ({optimizer_title})

{purpose}

This is a **standalone notebook**: the complete model, estimator, memory,
gate, optimizer overlay, baseline runner, analytics and export logic are
embedded below. It uses MNIST classification as the known objective. The
hidden objective is visible to ALOPEX-U only through scalar evaluations;
its exact gradient is computed on a separate diagnostics path where it exists.

Set `QUICK_RUN = False` for the five-seed, 120-step evidence run. Quick mode
is an implementation smoke test and must not be used to make a scientific claim.
"""
        ),
        markdown(
            """
## Protocol and controls

Every applicable run starts from the same weights and minibatch schedule.
The suite includes incomplete-gradient AdamW, full-gradient oracle,
random movement, matched unused forward evaluations, memoryless residual,
ungated ALOPEX-U, full ALOPEX-U, and a pure low-rank BIA comparator.

Algorithmic forward-equivalent counts exclude exact hidden-gradient
diagnostics. Validation uses the noise-free complete objective. For the
non-differentiable experiment, the full-gradient oracle and gap cosine are
intentionally absent.
"""
        ),
        code(
            """
from pathlib import Path
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

print({"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available()})
"""
        ),
        code(standalone_source(MODULES)),
        markdown("## Configuration"),
        code(
            f"""
QUICK_RUN = True

CONFIG = ExperimentConfig(
    regime={regime!r},
    optimizer={optimizer!r},
    seeds=(11,) if QUICK_RUN else (11, 23, 37, 53, 71),
    steps=12 if QUICK_RUN else 120,
    batch_size=128,
    verify_batch_size=256,
    train_size=2_048 if QUICK_RUN else 12_000,
    validation_size=1_024 if QUICK_RUN else 5_000,
    hidden_width=16 if QUICK_RUN else 64,
    probes=6 if QUICK_RUN else 12,
    epsilon={0.05 if regime in {'noisy', 'nondifferentiable'} else 0.02},
    lr=2e-3,
    gap_alpha=0.5,
    max_gap_base_ratio=0.5,
    known_tolerance=2e-3,
    download=True,
)

RUN_METHODS = {methods}
EXPECTED_METHODS = tuple(
    method.replace("adamw_", "muon_", 1)
    if CONFIG.optimizer == "muon" and method.startswith("adamw_")
    else method
    for method in RUN_METHODS
)
BASE_METHOD = f"{{CONFIG.optimizer}}_known"
U_METHOD = f"{{CONFIG.optimizer}}_u"
CONFIG.as_dict(), RUN_METHODS
"""
        ),
        markdown("## Run the matched experiment"),
        code(
            """
results = run_experiment(CONFIG, methods=RUN_METHODS)
assert not results.empty
assert set(results["method"]) == set(EXPECTED_METHODS)
results.tail()
"""
        ),
        markdown("## Evidence table"),
        code(
            """
def bootstrap_mean_ci(values, seed=2026, draws=5_000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return (values.mean(), *np.quantile(means, [0.025, 0.975]))

final = (
    results.sort_values("step")
    .groupby(["regime", "optimizer", "method", "seed"], as_index=False)
    .tail(1)
)
summary = (
    final.groupby(["regime", "optimizer", "method"], as_index=False)
    .agg(
        seeds=("seed", "nunique"),
        complete_loss_mean=("complete_loss", "mean"),
        complete_loss_sd=("complete_loss", "std"),
        known_loss_mean=("known_loss", "mean"),
        hidden_loss_mean=("hidden_loss", "mean"),
        accuracy_mean=("accuracy", "mean"),
        gap_cosine_mean=("gap_cosine", "mean"),
        acceptance_rate_mean=("acceptance_rate", "mean"),
        false_accept_rate=("false_accept", "mean"),
        forward_equiv_mean=("algorithm_forward_equiv", "mean"),
        wall_seconds_mean=("wall_seconds", "mean"),
    )
    .sort_values("complete_loss_mean")
)

u = results[results.method == U_METHOD]
seed_alignment = u.groupby("seed")["gap_cosine"].mean()
alignment_mean, alignment_lo, alignment_hi = bootstrap_mean_ci(seed_alignment)
paired = final[final.method.isin([BASE_METHOD, U_METHOD])].pivot(
    index="seed", columns="method", values="complete_loss"
).dropna()
paired_improvement = paired.get(BASE_METHOD, pd.Series(dtype=float)) - paired.get(
    U_METHOD, pd.Series(dtype=float)
)
improvement_mean, improvement_lo, improvement_hi = bootstrap_mean_ci(paired_improvement)
evidence = pd.DataFrame(
    {
        "criterion": ["gap alignment", "U improvement over known", "null false-accept rate"],
        "mean": [alignment_mean, improvement_mean, float(u.false_accept.mean())],
        "bootstrap_95_low": [alignment_lo, improvement_lo, np.nan],
        "bootstrap_95_high": [alignment_hi, improvement_hi, np.nan],
    }
)
oracle_method = f"{CONFIG.optimizer}_full"
reference_method = oracle_method if oracle_method in set(results.method) else BASE_METHOD
reference_curve = (
    results[results.method == reference_method]
    .groupby("step", as_index=False)["complete_loss"]
    .mean()
    .sort_values("step")
)
start_objective = float(reference_curve.complete_loss.iloc[0])
final_objective = float(reference_curve.complete_loss.iloc[-1])
OBJECTIVE_THRESHOLD = start_objective - 0.8 * (start_objective - final_objective)
threshold_hits = (
    results[results.complete_loss <= OBJECTIVE_THRESHOLD]
    .sort_values("step")
    .groupby(["method", "seed"], as_index=False)
    .first()
)
threshold_summary = threshold_hits.groupby("method", as_index=False).agg(
    seeds_reaching_threshold=("seed", "nunique"),
    steps_to_threshold=("step", "mean"),
    forwards_to_threshold=("algorithm_forward_equiv", "mean"),
    wall_seconds_to_threshold=("wall_seconds", "mean"),
)
print(f"80% reference-progress objective threshold: {OBJECTIVE_THRESHOLD:.6f}")
display(summary)
display(evidence)
display(threshold_summary)
"""
        ),
        markdown("## Optimization, alignment, gate and compute diagnostics"),
        code(
            """
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for method, group in results.groupby("method"):
    curve = group.groupby("step", as_index=False).mean(numeric_only=True)
    axes[0, 0].plot(curve.step, curve.complete_loss, label=method)
    axes[0, 1].plot(curve.step, curve.hidden_loss, label=method)

u_curve = u.groupby("step", as_index=False).mean(numeric_only=True)
axes[1, 0].plot(u_curve.step, u_curve.gap_cosine, label="gap cosine")
axes[1, 0].plot(u_curve.step, u_curve.acceptance_rate, label="acceptance rate")
for method, group in results.groupby("method"):
    curve = group.groupby("algorithm_forward_equiv", as_index=False).mean(numeric_only=True)
    axes[1, 1].plot(curve.algorithm_forward_equiv, curve.complete_loss, label=method)

axes[0, 0].set(title="Complete validation objective", xlabel="step")
axes[0, 1].set(title="Hidden validation objective", xlabel="step")
axes[1, 0].set(title="ALOPEX-U direction and gate", xlabel="step", ylim=(-1.05, 1.05))
axes[1, 1].set(title="Compute-adjusted objective", xlabel="forward-equivalent evaluations")
for axis in axes.flat:
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7)
fig.tight_layout()
plt.show()
"""
        ),
        markdown("## Parquet export and DuckDB verification"),
        code(
            f"""
try:
    import duckdb
except ImportError as error:
    raise ImportError("Run `uv sync` in alopex-u to install DuckDB and PyArrow.") from error

output_dir = Path(CONFIG.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
stem = "{optimizer}_{regime}_mnist"
parquet_path = output_dir / f"{{stem}}.parquet"
metadata_path = output_dir / f"{{stem}}.json"
def write_parquet(frame, destination):
    # Safe after an in-session PyArrow/Pandas upgrade or a repeated notebook run.
    import pyarrow as pa
    for extension_name in ("pandas.period", "pandas.interval"):
        try:
            pa.unregister_extension_type(extension_name)
        except KeyError:
            pass
    frame.to_parquet(destination, index=False)

write_parquet(results, parquet_path)
metadata_path.write_text(json.dumps(CONFIG.as_dict(), indent=2), encoding="utf-8")

duckdb_summary = duckdb.sql(
    '''
    SELECT method,
           avg(complete_loss) FILTER (step = max_step) AS final_complete_loss,
           avg(gap_cosine) AS mean_gap_cosine,
           avg(CAST(accepted AS INTEGER)) AS acceptance_rate,
           max(algorithm_forward_equiv) AS forward_equiv
    FROM (
      SELECT *, max(step) OVER (PARTITION BY method, seed) AS max_step
      FROM read_parquet(?)
    )
    GROUP BY method ORDER BY final_complete_loss
    ''',
    params=[str(parquet_path)],
).df()
print(f"Saved {{parquet_path}} and {{metadata_path}}")
duckdb_summary
"""
        ),
        markdown(
            """
## Interpretation rule

Do not declare success from a quick run. This preserved Phase-A diagnostic
requires a positive confidence interval for gap alignment, a positive paired
improvement of `adamw_u` over `adamw_known`, zero (or tightly bounded) null-gap
false acceptance, and a favorable complete objective at matched
forward-equivalent cost. Report negative results unchanged.
"""
        ),
    ]
    return notebook


def quadratic_notebook():
    support = standalone_source(
        [
            "base_direction.py",
            "probe_basis.py",
            "residual_estimator.py",
            "correlation_memory.py",
            "gap_geometry.py",
            "verifier_gate.py",
        ]
    )
    notebook = nbf.v4.new_notebook()
    notebook.metadata.update(
        {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "alopex_u": {"version": "0.1", "experiment": "quadratic", "standalone": True},
        }
    )
    notebook.cells = [
        markdown(
            """
# ALOPEX-U Phase A — Quadratic mathematical validation

This standalone Phase A notebook validates paired subtraction, low-rank
reconstruction, persistent coefficient memory, the verifier gate, and
parallel/orthogonal geometry against an exact missing-gradient oracle.
It covers null, aligned, orthogonal, conflicting, and generic medium gaps.
"""
        ),
        code("import matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\nimport torch"),
        code(support),
        code(
            """
DTYPE = torch.float64
DIMENSION = 128
PROBES = 12
STEPS = 60
EPSILON = 1e-4
LAMBDA = 0.35
SEEDS = (11, 23, 37)
CASES = ("null", "aligned", "orthogonal", "conflicting", "medium")
"""
        ),
        code(
            """
def run_quadratic(case, seed):
    generator = torch.Generator().manual_seed(seed)
    diagonal_a = torch.linspace(0.5, 2.0, DIMENSION, dtype=DTYPE)
    diagonal_b = torch.linspace(0.2, 1.0, DIMENSION, dtype=DTYPE)
    theta = torch.randn(DIMENSION, generator=generator, dtype=DTYPE)
    initial_known = diagonal_a * theta
    random_gap = torch.randn(DIMENSION, generator=generator, dtype=DTYPE)
    random_gap -= torch.dot(random_gap, initial_known) / initial_known.square().sum() * initial_known
    random_gap = random_gap / random_gap.norm() * initial_known.norm()

    def values(candidate):
        known = 0.5 * torch.dot(diagonal_a * candidate, candidate)
        if case == "null":
            hidden = candidate.new_zeros(())
        elif case == "aligned":
            hidden = 0.5 * torch.dot(diagonal_a * candidate, candidate)
        elif case == "conflicting":
            hidden = -0.5 * torch.dot(diagonal_a * candidate, candidate)
        elif case == "orthogonal":
            hidden = torch.dot(random_gap, candidate)
        else:
            hidden = 0.5 * torch.dot(diagonal_b * candidate, candidate)
        return known, hidden, known + LAMBDA * hidden

    def exact_gap(candidate):
        if case == "null":
            return torch.zeros_like(candidate)
        if case == "aligned":
            return LAMBDA * diagonal_a * candidate
        if case == "conflicting":
            return -LAMBDA * diagonal_a * candidate
        if case == "orthogonal":
            return LAMBDA * random_gap
        return LAMBDA * diagonal_b * candidate

    optimizer = AdamWDirection(
        DIMENSION, lr=0.03, weight_decay=0.0, device="cpu", dtype=DTYPE
    )
    memory = CoefficientMemory(PROBES, rho=0.9, beta=0.95, delta=1e-9, dtype=DTYPE)
    recent, accepted_count, rows = [], 0, []
    for step in range(STEPS):
        known_gradient = diagonal_a * theta
        truth_before = exact_gap(theta)
        base_delta = optimizer.propose(theta, known_gradient)
        basis = structured_probe_basis(known_gradient, optimizer.m, PROBES, generator, recent)
        coefficients, forwards = paired_residual_coefficients(
            theta,
            basis,
            EPSILON,
            lambda candidate: (values(candidate)[2], values(candidate)[0]),
        )
        estimate = reconstruct_gap(basis, coefficients)
        normalized = memory.update(coefficients)
        raw_gap_delta = -(basis @ normalized)
        gap_delta = (
            torch.zeros_like(theta)
            if raw_gap_delta.norm() < 1e-12
            else raw_gap_delta / raw_gap_delta.norm() * 0.5 * base_delta.norm()
        )
        base_theta = theta + base_delta
        candidate_theta = base_theta + 0.5 * gap_delta
        base_known, _, base_complete = values(base_theta)
        candidate_known, _, candidate_complete = values(candidate_theta)
        decision = verifier_gate(
            float(candidate_complete), float(base_complete),
            float(candidate_known), float(base_known),
            margin=0.0, known_tolerance=1e-3,
        )
        theta = candidate_theta if decision.accepted else base_theta
        accepted_count += int(decision.accepted)
        if decision.accepted and gap_delta.norm() > 1e-12:
            recent = (recent + [unit(gap_delta)])[-4:]
        known, hidden, complete = values(theta)
        geometry = decompose_gap(base_delta, 0.5 * gap_delta)
        rows.append({
            "case": case, "seed": seed, "step": step + 1,
            "known_loss": float(known), "hidden_loss": float(hidden),
            "complete_loss": float(complete),
            "gap_cosine": cosine(estimate, truth_before),
            "directional_max_error": float((coefficients - basis.T @ truth_before).abs().max()),
            "accepted": decision.accepted,
            "acceptance_rate": accepted_count / (step + 1),
            "forward_equiv": (2 * PROBES + 3) * (step + 1),
            **geometry,
        })
    return pd.DataFrame(rows)

results = pd.concat(
    [run_quadratic(case, seed) for case in CASES for seed in SEEDS],
    ignore_index=True,
)
results.tail()
"""
        ),
        code(
            """
final = results.sort_values("step").groupby(["case", "seed"], as_index=False).tail(1)
summary = final.groupby("case", as_index=False).agg(
    complete_loss_mean=("complete_loss", "mean"),
    gap_cosine_mean=("gap_cosine", "mean"),
    max_directional_error=("directional_max_error", "max"),
    acceptance_rate=("acceptance_rate", "mean"),
)
display(summary)
assert final.loc[final.case == "null", "acceptance_rate"].max() == 0.0
assert results.directional_max_error.max() < 2e-3
"""
        ),
        code(
            """
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for case, group in results.groupby("case"):
    curve = group.groupby("step", as_index=False).mean(numeric_only=True)
    axes[0].plot(curve.step, curve.complete_loss, label=case)
    axes[1].plot(curve.step, curve.gap_cosine, label=case)
    axes[2].plot(curve.step, curve.acceptance_rate, label=case)
for axis, title in zip(axes, ["Complete objective", "Gap cosine", "Gate acceptance"]):
    axis.set(title=title, xlabel="step")
    axis.grid(alpha=0.25)
    axis.legend()
plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
from pathlib import Path
import pyarrow as pa
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)
path = output_dir / "quadratic_validation.parquet"
for extension_name in ("pandas.period", "pandas.interval"):
    try:
        pa.unregister_extension_type(extension_name)
    except KeyError:
        pass
results.to_parquet(path, index=False)
print(f"Saved {path}")
"""
        ),
    ]
    return notebook


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    outputs = []
    quadratic_path = DESTINATION / "00_quadratic_validation.ipynb"
    nbf.write(quadratic_notebook(), quadratic_path)
    outputs.append(quadratic_path.name)
    for index, (regime, title, purpose) in enumerate(REGIMES, start=1):
        path = DESTINATION / f"{index:02d}_{regime}_gap_mnist.ipynb"
        nbf.write(experiment_notebook(regime, title, purpose), path)
        outputs.append(path.name)
    muon_path = DESTINATION / "10_muon_overlay_medium_gap_mnist.ipynb"
    nbf.write(
        experiment_notebook(
            "medium",
            "Medium gap Muon overlay",
            "Phase D applies ALOPEX-U to a Muon matrix-parameter base direction while biases retain AdamW.",
            optimizer="muon",
        ),
        muon_path,
    )
    outputs.append(muon_path.name)
    manifest = {"notebooks": outputs, "count": len(outputs), "standalone": True}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(outputs)} notebooks in {DESTINATION}")


if __name__ == "__main__":
    main()
