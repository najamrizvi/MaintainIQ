
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path("artifacts/fd004")
RESULTS = ROOT / "candidate_experiment/results"
OUTPUT = ROOT / "paired_bootstrap"
METRICS_FILE = RESULTS / "fd004_validation_metrics.json"
PREDICTIONS_FILE = RESULTS / "fd004_validation_predictions.csv"
PROPOSAL_FILE = ROOT / "candidate_experiment/model_configuration_proposal.json"

EXPECTED_TRAIN_HASH = "8f93b9ae5ed17ba74caf371fc160013735311fe954823d1d66622febd0aa06a6"
EXPECTED_VALIDATION_HASH = "05a106d5110c6fd1309ae6dee2a1967dbb2cffd5d2df7898e518e2537aa6b9ec"
EXPECTED_CANDIDATES = [
    "median_baseline",
    "cycle_only_baseline",
    "linear_regression",
    "random_forest",
    "gradient_boosting",
]
REPLICATIONS = 5000
SEED = 42
CONFIDENCE = 0.95


def nasa_scores(actual, predicted):
    error = predicted - actual
    exponent = np.where(error < 0, -error / 13.0, error / 10.0)
    if not np.isfinite(exponent).all() or np.max(exponent) >= 700:
        raise ValueError("NASA score exponent is invalid or too large.")
    return np.expm1(exponent)


def calculate_metrics(actual, predicted):
    scores = nasa_scores(actual, predicted)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "nasa_score_mean": float(scores.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bootstrap-approved",
        action="store_true",
        help="Required explicit authorization gate.",
    )
    args = parser.parse_args()

    if not args.bootstrap_approved:
        raise RuntimeError(
            "Bootstrap blocked: explicit --bootstrap-approved flag is required."
        )

    print("FD004 paired bootstrap input verification: START")

    for path in (METRICS_FILE, PREDICTIONS_FILE, PROPOSAL_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    proposal = json.loads(PROPOSAL_FILE.read_text(encoding="utf-8"))

    if metrics["candidate_order"] != EXPECTED_CANDIDATES:
        raise ValueError("Candidate order does not match frozen experiment.")

    if metrics["dataset_sha256"]["training"] != EXPECTED_TRAIN_HASH:
        raise ValueError("Training dataset hash mismatch.")

    if metrics["dataset_sha256"]["validation"] != EXPECTED_VALIDATION_HASH:
        raise ValueError("Validation dataset hash mismatch.")

    if proposal["prepared_training_dataset"]["sha256"] != EXPECTED_TRAIN_HASH:
        raise ValueError("Proposal training hash mismatch.")

    if proposal["prepared_validation_dataset"]["sha256"] != EXPECTED_VALIDATION_HASH:
        raise ValueError("Proposal validation hash mismatch.")

    config = proposal["paired_bootstrap"]
    if (
        config["replications"] != REPLICATIONS
        or config["random_seed"] != SEED
        or config["sampling_unit"] != "validation_engine"
        or config["sample_size"] != 50
        or config["confidence_interval"] != "95% percentile"
        or config["same_resampled_engine_indices_for_each_model_pair"] is not True
    ):
        raise ValueError("Frozen bootstrap protocol mismatch.")

    if metrics["official_test_accessed"] is not False:
        raise ValueError("Unexpected official-test access status.")

    predictions = pd.read_csv(PREDICTIONS_FILE)

    required = ["unit", "actual_rul"] + [
        f"{name}_prediction" for name in EXPECTED_CANDIDATES
    ]
    if list(predictions.columns) != required:
        raise ValueError(
            f"Prediction schema mismatch. Expected exactly: {required}"
        )

    if len(predictions) != 50 or predictions["unit"].nunique() != 50:
        raise ValueError("Expected exactly 50 unique validation engines.")

    numeric = predictions[required].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite prediction or actual value detected.")

    actual = predictions["actual_rul"].to_numpy(dtype=float)
    if (actual < 0).any():
        raise ValueError("Negative actual RUL detected.")

    observed = {}
    prediction_arrays = {}

    for name in EXPECTED_CANDIDATES:
        predicted = predictions[f"{name}_prediction"].to_numpy(dtype=float)
        prediction_arrays[name] = predicted
        observed[name] = calculate_metrics(actual, predicted)

        for key, value in observed[name].items():
            if not np.isclose(
                value, metrics["metrics"][name][key],
                rtol=1e-9, atol=1e-9
            ):
                raise ValueError(
                    f"Recorded metric mismatch: {name}.{key}"
                )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    json_output = OUTPUT / "fd004_paired_bootstrap_results.json"
    csv_output = OUTPUT / "fd004_paired_bootstrap_comparisons.csv"

    if json_output.exists() or csv_output.exists():
        raise FileExistsError(
            "Bootstrap output already exists; refusing to overwrite."
        )

    print("FD004 paired bootstrap input verification: PASS")
    print("Validation engines:", len(actual))
    print("Candidates:", len(EXPECTED_CANDIDATES))
    print("Replications:", REPLICATIONS)
    print("Seed:", SEED)

    rng = np.random.default_rng(SEED)
    n = len(actual)
    metric_names = ["mae", "rmse", "nasa_score_mean"]

    distributions = {
        name: {
            metric: np.empty(REPLICATIONS, dtype=float)
            for metric in metric_names
        }
        for name in EXPECTED_CANDIDATES
    }

    for replication in range(REPLICATIONS):
        # One shared set of engine indices for every candidate.
        indices = rng.integers(0, n, size=n)
        sample_actual = actual[indices]

        for name in EXPECTED_CANDIDATES:
            sample_prediction = prediction_arrays[name][indices]
            values = calculate_metrics(sample_actual, sample_prediction)
            for metric in metric_names:
                distributions[name][metric][replication] = values[metric]

        if (replication + 1) % 1000 == 0:
            print(f"Completed replications: {replication + 1}/{REPLICATIONS}")

    alpha = 1.0 - CONFIDENCE
    model_intervals = {}

    for name in EXPECTED_CANDIDATES:
        model_intervals[name] = {}
        for metric in metric_names:
            values = distributions[name][metric]
            model_intervals[name][metric] = {
                "observed": observed[name][metric],
                "bootstrap_mean": float(values.mean()),
                "ci_95_percentile": [
                    float(np.quantile(values, alpha / 2)),
                    float(np.quantile(values, 1 - alpha / 2)),
                ],
            }

    comparisons = []
    for model_a, model_b in itertools.combinations(EXPECTED_CANDIDATES, 2):
        for metric in metric_names:
            # Difference is A minus B; negative favors model A.
            delta_distribution = (
                distributions[model_a][metric]
                - distributions[model_b][metric]
            )
            observed_delta = (
                observed[model_a][metric] - observed[model_b][metric]
            )

            lower, upper = np.quantile(
                delta_distribution, [alpha / 2, 1 - alpha / 2]
            )

            comparisons.append({
                "model_a": model_a,
                "model_b": model_b,
                "metric": metric,
                "difference_definition": "model_a_minus_model_b",
                "observed_difference": float(observed_delta),
                "bootstrap_mean_difference": float(
                    delta_distribution.mean()
                ),
                "ci_95_percentile": [
                    float(lower),
                    float(upper),
                ],
                "ci_excludes_zero": bool(lower > 0 or upper < 0),
                "interpretation": (
                    "model_a_lower" if upper < 0
                    else "model_b_lower" if lower > 0
                    else "inconclusive"
                ),
            })

    payload = {
        "experiment": "MaintainIQ FD004",
        "status": "PAIRED_BOOTSTRAP_COMPLETED",
        "authorization_source": "Explicit user approval in conversation",
        "replications": REPLICATIONS,
        "random_seed": SEED,
        "sampling_unit": "validation_engine",
        "sample_size": n,
        "confidence_interval": "95% percentile",
        "same_resampled_engine_indices_for_all_candidates": True,
        "candidate_order": EXPECTED_CANDIDATES,
        "metrics": metric_names,
        "observed_metrics": observed,
        "model_metric_bootstrap_intervals": model_intervals,
        "pairwise_comparisons": comparisons,
        "comparison_count": len(comparisons),
        "official_test_accessed": False,
        "model_selection_performed": False,
        "model_artifacts_saved": False,
        "selection_requires_user_approval": True,
    }

    json_output.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    pd.DataFrame(comparisons).to_csv(csv_output, index=False)

    print("\nFD004 PAIRED BOOTSTRAP COMPLETED")
    print("Pairwise comparisons:", len(comparisons))
    print("JSON:", json_output.resolve())
    print("CSV:", csv_output.resolve())
    print("Model selection performed: NO")
    print("Official test accessed: NO")
    print("Model artifacts saved: NO")


if __name__ == "__main__":
    main()
