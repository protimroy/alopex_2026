"""Generate the ten standalone ALOPEX-U Phase-B notebooks.

The generated notebooks embed their implementation directly from ``src`` and
never import the local :mod:`alopex_u` package.  The manifest records the exact
SHA-256 of every embedded source module so stale notebooks are detectable in
CI and during later evidence audits.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src" / "alopex_u"
DESTINATION = PROJECT / "experiments" / "phase_b" / "notebooks"
MANIFEST = DESTINATION.parent / "manifest.json"
PROTOCOL_ID = "phase_b_1"
SCHEMA_ID = "phase_b_1"

# experiment_id, display title, regime, optimizer, predeclared status
EXPERIMENTS = (
    ("adamw_null", "AdamW null", "null", "adamw", "negative control"),
    ("adamw_small", "AdamW small", "small", "adamw", "supporting"),
    ("adamw_medium", "AdamW medium", "medium", "adamw", "secondary"),
    ("adamw_strong", "AdamW strong", "strong", "adamw", "supporting"),
    ("adamw_orthogonal", "AdamW orthogonal", "orthogonal", "adamw", "primary"),
    ("adamw_conflict", "AdamW genuine conflict", "conflict", "adamw", "secondary"),
    ("adamw_noisy", "AdamW noisy evaluator", "noisy", "adamw", "robustness"),
    (
        "adamw_nondifferentiable",
        "AdamW non-differentiable evaluator",
        "nondifferentiable",
        "adamw",
        "robustness",
    ),
    ("muon_medium", "Muon medium", "medium", "muon", "secondary"),
    ("muon_orthogonal", "Muon orthogonal", "orthogonal", "muon", "replication"),
)

# Dependency order matters after package-relative imports are removed.
MODULES = (
    "base_direction.py",
    "probe_basis.py",
    "residual_estimator.py",
    "gap_geometry.py",
    "experiment_support.py",
    "phase_b_protocol.py",
    "phase_b_compute.py",
    "phase_b_memory.py",
    "phase_b_gate.py",
    "phase_b_support.py",
    "phase_b_analytics.py",
    "phase_b_controller.py",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_package_imports(source: str) -> str:
    """Remove imports satisfied by earlier embedded module sections."""

    source = re.sub(
        r"^from __future__ import annotations\s*\n",
        "",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(
        r"^from \.\w+ import \([\s\S]*?^\)\s*\n",
        "",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(
        r"^from \.\w+ import [^\n]+\n",
        "",
        source,
        flags=re.MULTILINE,
    )
    return source


def standalone_source() -> str:
    missing = [name for name in MODULES if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Phase-B implementation is incomplete; missing embedded module(s): "
            + ", ".join(missing)
        )
    pieces = ["from __future__ import annotations"]
    for name in MODULES:
        source = _strip_package_imports((SOURCE / name).read_text(encoding="utf-8"))
        pieces.append(f"# ---- embedded verbatim from src/alopex_u/{name} ----\n{source.rstrip()}")
    return "\n\n".join(pieces) + "\n"


def code(source: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip(),
    }


def markdown(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip()}


def experiment_notebook(
    experiment_id: str,
    title: str,
    regime: str,
    optimizer: str,
    status: str,
):
    embedded = standalone_source().strip()
    embedded_digest = hashlib.sha256(embedded.encode("utf-8")).hexdigest()
    methods = (
        "tuple(method for method in PHASE_B_METHODS if method != 'full_gradient')"
        if regime == "nondifferentiable"
        else "PHASE_B_METHODS"
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
            "alopex_u": {
                "protocol_id": PROTOCOL_ID,
                "schema_id": SCHEMA_ID,
                "package_version": "0.0.1",
                "phase": "B",
                "experiment": experiment_id,
                "regime": regime,
                "optimizer": optimizer,
                "standalone": True,
                "evidence_default": False,
            },
        },
        "cells": [
        markdown(
            f"""
# ALOPEX-U Phase B — {title}

This is the **{status}** experiment under protocol/schema `{PROTOCOL_ID}`. It
tests compute-matched residual recovery with fixed `K=8` probing, fresh paired
verification, and seed-level inference.

This notebook is standalone: the implementation used to run and export the
experiment is embedded below. It defaults to a short smoke run. Change only
`EVIDENCE_RUN` to select the untouched five-seed qualifying configuration.

Phase-B evidence is not an ALOPEX-U v0.1 release declaration. That designation
is reserved for a campaign that passes the predeclared definition of done.
"""
        ),
        markdown(
            """
## Evidence contract

The seven primary methods share initialization, optimization batches,
verification batches, data partitions, and named RNG streams. ALOPEX-U and
matched controls run 120 base steps for exactly 480 PE; known-gradient and
full-gradient continuations run 240 steps for the same 480 PE. Validation and
oracle-only diagnostics are reported separately from algorithm compute.

The non-differentiable experiment omits the full-gradient oracle. All other
method choices and evidence defaults are predeclared by the protocol.
"""
        ),
        code(
            """
from pathlib import Path
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

print({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
})
"""
        ),
        markdown("## Embedded Phase-B implementation"),
        code(embedded),
        markdown("## Select smoke or evidence configuration"),
        code(
            f"""
EVIDENCE_RUN = False
NOTEBOOK_SOURCE_SHA256 = {embedded_digest!r}

# A copied standalone notebook has no src/ tree to hash. The bundle must hash
# the implementation embedded above, not an empty or unrelated directory.
def _source_hash(_project_root):
    return NOTEBOOK_SOURCE_SHA256

# Do not edit the evidence branch: this one flag is the mode selector.
CONFIG = (
    PhaseBConfig(regime={regime!r}, optimizer={optimizer!r})
    if EVIDENCE_RUN
    else PhaseBConfig.smoke(regime={regime!r}, optimizer={optimizer!r})
)
RUN_METHODS = {methods}
EXPERIMENT = {experiment_id!r}
BUNDLE_CONFIG = {{
    **CONFIG.as_dict(),
    "notebook_source_sha256": NOTEBOOK_SOURCE_SHA256,
    "notebook_experiment": EXPERIMENT,
}}

protocol_table = pd.Series(CONFIG.as_dict(), name="value").to_frame()
display(protocol_table)
print("methods:", RUN_METHODS)
assert CONFIG.protocol_id == "phase_b_1"
assert CONFIG.schema_id == "phase_b_1"
assert (CONFIG.seeds == (11, 23, 37, 53, 71)) == EVIDENCE_RUN
"""
        ),
        markdown("## Run the compute-matched experiment"),
        code(
            """
# The smoke run is intended for implementation checks. The five-seed evidence
# campaign is deliberately never launched by notebook generation or tests.
result = run_phase_b_experiment(CONFIG, methods=RUN_METHODS, progress=True)
assert isinstance(result, PhaseBResult)
assert not result.runs.empty
display(result.runs)
"""
        ),
        markdown("## Compute checkpoints and probe/gate telemetry"),
        code(
            """
checkpoints = result.checkpoints.copy()
events = result.events.copy()
seed_summary = result.seed_summary.copy()
inference_summary = result.inference_summary.copy()

checkpoint_columns = [
    column for column in (
        "method", "seed", "requested_pass_equiv", "actual_pass_equiv",
        "base_step", "algorithm_fe", "algorithm_be", "pass_equiv", "known_loss",
        "raw_hidden_loss", "weighted_hidden_loss", "complete_loss", "accuracy",
    ) if column in checkpoints.columns
]
event_columns = [
    column for column in (
        "method", "seed", "base_step", "probe_performed", "gate_passed",
        "correction_applied", "oracle_useful", "false_accept", "false_reject",
        "estimator_gap_cosine", "correction_negative_gap_cosine",
        "proposed_total_full_gradient_cosine", "applied_total_full_gradient_cosine",
    ) if column in events.columns
]
display(checkpoints[checkpoint_columns])
display(events[event_columns])
"""
        ),
        markdown("## Seed-level inference (the replication unit is seed)"),
        code(
            """
display(seed_summary)
display(inference_summary)

effect_fields = [
    "compute_endpoint_effect",
    "compute_relative_degradation",
    "compute_auc_effect",
    "same_step_effect",
    "same_step_gap_closure",
    "oracle_gap_closure",
    "median_estimator_gap_cosine",
    "median_correction_negative_gap_cosine",
    "median_proposed_total_full_gradient_cosine",
    "median_applied_total_full_gradient_cosine",
    "true_improvement_yield",
    "u_vs_random_true_improvement_yield",
    "u_vs_shuffled_true_improvement_yield",
]
# Retain all paired seed values. Steps and probe events are diagnostics, not
# independent replicates and are never substituted into the sign test.
paired_fields = ["seed"] + [field for field in effect_fields if field in seed_summary]
display(seed_summary[paired_fields])
"""
        ),
        markdown("## Objective/compute and gate diagnostics"),
        code(
            """
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

if not checkpoints.empty and "complete_loss" in checkpoints:
    x_column = (
        "requested_pass_equiv"
        if "requested_pass_equiv" in checkpoints
        else "pass_equiv"
    )
    for method, group in checkpoints.groupby("method"):
        curve = group.groupby(x_column, as_index=False)["complete_loss"].mean()
        axes[0].plot(curve[x_column], curve["complete_loss"], marker="o", label=method)
    axes[0].set(title="Complete objective at common checkpoints", xlabel="PE", ylabel="loss")

if not events.empty:
    cosine_columns = [
        column for column in (
            "estimator_gap_cosine",
            "correction_negative_gap_cosine",
            "proposed_total_full_gradient_cosine",
            "applied_total_full_gradient_cosine",
        ) if column in events
    ]
    u_name = f"{CONFIG.optimizer}_u"
    u_events = events[events.method == u_name] if "method" in events else events
    for column in cosine_columns:
        curve = u_events.groupby("base_step", as_index=False)[column].mean()
        axes[1].plot(curve.base_step, curve[column], marker="o", label=column)
    axes[1].set(title="Directional recovery diagnostics", xlabel="base step", ylabel="cosine", ylim=(-1.05, 1.05))

    gate_fields = [
        column for column in (
            "gate_passed", "correction_applied", "oracle_useful",
            "false_accept", "false_reject",
        ) if column in events
    ]
    if gate_fields:
        rates = events.groupby("method")[gate_fields].mean(numeric_only=True)
        rates.plot.bar(ax=axes[2])
    axes[2].set(title="Probe/gate rates", xlabel="method", ylabel="rate", ylim=(0, 1))

for axis in axes:
    axis.grid(alpha=0.25)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize=7)
fig.tight_layout()
plt.show()
"""
        ),
        markdown("## Non-overwriting result bundle"),
        code(
            """
# This handles the PyArrow extension registry left behind by a prior in-kernel
# Pandas/PyArrow import or upgrade, the source of a common ArrowKeyError.
try:
    import pyarrow as pa
    for extension_name in ("pandas.period", "pandas.interval"):
        try:
            pa.unregister_extension_type(extension_name)
        except KeyError:
            pass
except ImportError as error:
    raise ImportError("Install the notebook dependencies with `uv sync`.") from error

bundle_path = save_phase_b_bundle(
    result,
    output_root=Path("results"),
    experiment=EXPERIMENT,
    config=BUNDLE_CONFIG,
    project_root=Path.cwd(),
)
print(f"Saved unique Phase-B bundle: {bundle_path}")
"""
        ),
        markdown(
            """
## Interpretation

Smoke output demonstrates only that the implementation executes. Evidence is
evaluated using all five paired seed values, descriptive paired 95% intervals,
and the exact one-sided sign test. A result is not promoted to ALOPEX-U v0.1
unless the complete predeclared Phase-B definition of done passes.
"""
        ),
        ],
    }
    return notebook


def build() -> dict[str, object]:
    embedded_source = standalone_source()  # validates the complete module set first
    embedded_hashes = {name: sha256(SOURCE / name) for name in MODULES}
    embedded_digest = hashlib.sha256(
        embedded_source.strip().encode("utf-8")
    ).hexdigest()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for index, experiment in enumerate(EXPERIMENTS, start=1):
        experiment_id, title, regime, optimizer, status = experiment
        filename = f"{index:02d}_{experiment_id}.ipynb"
        path = DESTINATION / filename
        path.write_text(
            json.dumps(
                experiment_notebook(experiment_id, title, regime, optimizer, status),
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
        entries.append(
            {
                "experiment": experiment_id,
                "title": title,
                "regime": regime,
                "optimizer": optimizer,
                "status": status,
                "notebook": f"notebooks/{filename}",
                "notebook_sha256": sha256(path),
            }
        )
    manifest: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "schema_id": SCHEMA_ID,
        "package_version": "0.0.1",
        "phase": "B",
        "standalone": True,
        "evidence_default": False,
        "count": len(entries),
        "embedded_modules": list(MODULES),
        "embedded_source_sha256": embedded_hashes,
        "standalone_source_sha256": embedded_digest,
        "experiments": entries,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build()
    print(f"Generated {manifest['count']} Phase-B notebooks in {DESTINATION}")


if __name__ == "__main__":
    main()
