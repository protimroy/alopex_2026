"""One-shot feature rotation diagnostic. Requires NumPy; see protocol.md."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

DIM, WIDTH, FACTS = 16, 64, 32
SEEDS = range(50620, 50644)
ANGLES = (.10, .80)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def fit(keys, values, rng):
    incoming = rng.normal(size=(DIM, WIDTH))
    outgoing = rng.normal(scale=.05, size=(WIDTH, DIM))
    parameters = incoming, outgoing
    first = [np.zeros_like(w) for w in parameters]
    second = [np.zeros_like(w) for w in parameters]
    for step in range(1, 601):
        hidden = np.tanh(keys @ incoming)
        residual = hidden @ outgoing - values
        output_gradient = 2 * residual / FACTS
        gradients = (
            keys.T @ ((output_gradient @ outgoing.T) * (1 - hidden**2)),
            hidden.T @ output_gradient,
        )
        for idx, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            first[idx] = .9 * first[idx] + .1 * gradient
            second[idx] = .999 * second[idx] + .001 * gradient**2
            numerator = first[idx] / (1 - .9**step)
            denominator = np.sqrt(second[idx] / (1 - .999**step)) + 1e-8
            parameter -= .015 * numerator / denominator
    mse = np.mean(np.sum((np.tanh(keys @ incoming) @ outgoing - values)**2, axis=1))
    assert mse < .002, mse
    return incoming, outgoing, float(mse)


def orthogonal(x, rng):
    directions = rng.normal(size=x.shape)
    return unit(directions - (directions * x).sum(axis=-1, keepdims=True) * x)


def make_queries(keys, per_key, rng):
    base = keys.repeat(per_key, axis=0)
    labels = np.arange(FACTS).repeat(per_key)
    directions = orthogonal(base, rng)
    return np.cos(.55) * base + np.sin(.55) * directions, labels


def candidate_losses(hidden_change, residual, outgoing):
    """Loss difference for changing one hidden column at a time."""
    outgoing_norm_sq = (outgoing**2).sum(axis=1)
    residual_projection = residual @ outgoing.T
    return (2 * residual_projection * hidden_change
            + outgoing_norm_sq * hidden_change**2).mean(axis=0)


def analytic_scores(queries, targets, incoming, outgoing, displacement):
    activation_input = queries @ incoming
    hidden = np.tanh(activation_input)
    residual = hidden @ outgoing - targets
    delta_input = queries @ displacement
    delta_hidden = np.tanh(activation_input + delta_input) - hidden
    hidden_derivative = 1 - hidden**2
    tangent = hidden_derivative * delta_input
    curvature = -2 * hidden * hidden_derivative * delta_input**2
    residual_projection = residual @ outgoing.T
    first = (2 * residual_projection * tangent).mean(axis=0)
    second = first + (
        residual_projection * curvature + (outgoing**2).sum(axis=1) * tangent**2
    ).mean(axis=0)
    return {
        "taylor1": first,
        "taylor2": second,
        "ablation": candidate_losses(-hidden, residual, outgoing),
        "finite": candidate_losses(delta_hidden, residual, outgoing),
    }


def check_derivatives(queries, targets, incoming, outgoing, displacement, scores):
    h = .001
    positive = analytic_scores(queries, targets, incoming, outgoing, h * displacement)["finite"]
    negative = analytic_scores(queries, targets, incoming, outgoing, -h * displacement)["finite"]
    first = (positive - negative) / (2 * h)
    second = first + (positive + negative) / (2 * h**2)
    error = max(np.max(abs(first - scores["taylor1"])), np.max(abs(second - scores["taylor2"])))
    assert error < 1e-6, error
    return float(error)


def candidate_predictions(queries, incoming, outgoing, displacement):
    activation_input = queries @ incoming
    hidden = np.tanh(activation_input)
    base = hidden @ outgoing
    difference = np.tanh(activation_input + queries @ displacement) - hidden
    candidate = base[None, :, :] + difference.T[:, :, None] * outgoing[:, None, :]
    return np.concatenate([candidate, base[None, :, :]])


def evaluate(predictions, values, labels):
    similarity = unit(predictions) @ values.T
    query_index = np.arange(len(labels))
    correct_similarity = similarity[:, query_index, labels].copy()
    similarity[:, query_index, labels] = -np.inf
    margin = correct_similarity - similarity.max(axis=-1)
    return {
        "mse": ((predictions - values[labels])**2).sum(axis=-1).mean(axis=-1),
        "margin": margin.mean(axis=-1),
        "accuracy": (margin > 0).mean(axis=-1),
    }


def study(seed):
    model_rng, selection_rng, test_rng, rotation_rng = (
        np.random.default_rng(seq) for seq in np.random.SeedSequence(seed).spawn(4)
    )
    keys = unit(model_rng.normal(size=(FACTS, DIM)))
    values = unit(model_rng.normal(size=(FACTS, DIM)))
    incoming, outgoing, train_mse = fit(keys, values, model_rng)
    selection, selection_labels = make_queries(keys, 16, selection_rng)
    test, test_labels = make_queries(keys, 128, test_rng)
    directions = orthogonal(unit(incoming.T), rotation_rng).T
    for angle in ANGLES:
        rotated = np.cos(angle) * incoming + np.sin(angle) * directions * np.linalg.norm(incoming, axis=0)
        assert np.allclose(np.linalg.norm(rotated, axis=0), np.linalg.norm(incoming, axis=0))
        displacement = rotated - incoming
        scoring = analytic_scores(selection, values[selection_labels], incoming, outgoing, displacement)
        derivative_error = check_derivatives(selection, values[selection_labels], incoming, outgoing,
                                             displacement, scoring)
        predictions = candidate_predictions(test, incoming, outgoing, displacement)
        feature = int(scoring["finite"].argmin())
        direct = incoming.copy()
        direct[:, feature] = rotated[:, feature]
        prediction_error = float(np.max(abs(predictions[feature] - np.tanh(test @ direct) @ outgoing)))
        assert prediction_error < 1e-12, prediction_error
        metrics = evaluate(predictions, values, test_labels)
        heldout_losses = analytic_scores(test, values[test_labels], incoming, outgoing, displacement)["finite"]
        loss_error = float(np.max(abs(heldout_losses - (metrics["mse"][:-1] - metrics["mse"][-1]))))
        assert loss_error < 1e-12, loss_error
        selection_base = candidate_predictions(selection, incoming, outgoing, displacement)[-1]
        base_hidden = np.tanh(selection @ incoming)
        ablated = selection_base[None, :, :] - base_hidden.T[:, :, None] * outgoing[:, None, :]
        ablation_mse = evaluate(ablated, values, selection_labels)["mse"]
        selection_mse = np.mean(np.sum((selection_base - values[selection_labels])**2, axis=1))
        ablation_error = float(np.max(abs(ablation_mse - selection_mse - scoring["ablation"])))
        assert ablation_error < 1e-12, ablation_error

        candidates = {name: int(score.argmin()) for name, score in scoring.items()}
        candidates["no_move"] = WIDTH
        damage_scale = float(np.mean(abs(metrics["mse"][:-1] - metrics["mse"][-1])))
        assert damage_scale > 1e-8
        common = dict(seed=seed, angle=angle, train_mse=train_mse, damage_scale=damage_scale,
                      derivative_error=derivative_error, prediction_error=prediction_error,
                      loss_error=loss_error, ablation_error=ablation_error)
        for method, chosen in candidates.items():
            yield dict(**common, method=method, candidate=chosen,
                       **{name: float(scores[chosen]) for name, scores in metrics.items()})
        yield dict(**common, method="uniform_mean", candidate=-1,
                   **{name: float(scores[:-1].mean()) for name, scores in metrics.items()})


def paired_summary(rows):
    records = []
    for angle in ANGLES:
        pairs = {(r["seed"], r["method"]): r for r in rows if r["angle"] == angle}
        boot = np.random.default_rng(9351).integers(0, len(SEEDS), size=(10_000, len(SEEDS)))
        for control in ("taylor1", "taylor2", "ablation", "uniform_mean", "no_move"):
            finite = [pairs[(seed, "finite")] for seed in SEEDS]
            other = [pairs[(seed, control)] for seed in SEEDS]
            improvements = {
                "mse_reduction": np.array([b["mse"] - a["mse"] for a, b in zip(finite, other)]),
                "margin_gain": np.array([a["margin"] - b["margin"] for a, b in zip(finite, other)]),
                "accuracy_gain": np.array([a["accuracy"] - b["accuracy"] for a, b in zip(finite, other)]),
            }
            improvements["scaled_mse_reduction"] = improvements["mse_reduction"] / [
                r["damage_scale"] for r in finite
            ]
            matching = sum(a["candidate"] == b["candidate"] for a, b in zip(finite, other))
            for metric, differences in improvements.items():
                lo, hi = np.quantile(np.median(differences[boot], axis=1), [.025, .975])
                records.append(dict(angle=angle, control=control, metric=metric,
                                    median=float(np.median(differences)), lo=float(lo), hi=float(hi),
                                    positive=int((differences > 0).sum()), tied=int((differences == 0).sum()),
                                    matching_choices=matching))
    return records


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [row for seed in SEEDS for row in study(seed)]
    paired = paired_summary(rows)
    write_csv(args.out / "results.csv", rows)
    write_csv(args.out / "paired.csv", paired)
    primary = {r["metric"]: r for r in paired if r["angle"] == .80 and r["control"] == "taylor2"}
    manifest = {
        "python": platform.python_version(), "numpy": np.__version__,
        "seeds": list(SEEDS), "result_rows": len(rows), "paired_rows": len(paired),
        "max_train_mse": max(row["train_mse"] for row in rows),
        "max_derivative_error": max(row["derivative_error"] for row in rows),
        "max_prediction_error": max(row["prediction_error"] for row in rows),
        "max_loss_error": max(row["loss_error"] for row in rows),
        "max_ablation_error": max(row["ablation_error"] for row in rows),
        "primary": primary,
        "passed": (
            primary["mse_reduction"]["positive"] >= 18
            and primary["scaled_mse_reduction"]["median"] >= .10
            and primary["margin_gain"]["median"] >= .002
        ),
        "sha256": {
            name: sha256(path) for name, path in {
                "run.py": Path(__file__), "protocol.md": Path(__file__).with_name("protocol.md"),
                "results.csv": args.out / "results.csv", "paired.csv": args.out / "paired.csv",
            }.items()
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
