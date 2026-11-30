from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "artifacts" / "fd002" / "candidate_experiment" / "results"
BASELINES = ROOT / "artifacts" / "fd002" / "baselines"
PREPARED = ROOT / "artifacts" / "fd002" / "prepared"
OUTPUT = ROOT / "artifacts" / "fd002" / "paired_bootstrap"
STAGING = OUTPUT.with_name(".paired_bootstrap_staging")

REPETITIONS = 10_000
SEED = 42
EXPECTED_ENGINES = 52

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

require(not OUTPUT.exists(), f"Output already exists; refusing overwrite: {OUTPUT}")
require(not STAGING.exists(), f"Staging directory already exists; inspect before proceeding: {STAGING}")

candidate_path = RESULTS / "candidate_predictions.csv"
baseline_path = BASELINES / "baseline_predictions.csv"
target_path = PREPARED / "validation_targets.csv"
metrics_path = RESULTS / "candidate_metrics.json"
baseline_metrics_path = BASELINES / "baseline_metrics.json"

for path in [candidate_path, baseline_path, target_path, metrics_path, baseline_metrics_path]:
    require(path.is_file(), f"Missing required input: {path}")

metrics_record = json.loads(metrics_path.read_text(encoding="utf-8"))
require(metrics_record.get("status") == "CANDIDATES_EVALUATED",
        "Candidate metrics status is not CANDIDATES_EVALUATED")
require(metrics_record.get("official_test_accessed") is False,
        "Candidate record does not confirm official test remained untouched")
require(metrics_record.get("hyperparameter_tuning_performed") is False,
        "Unexpected hyperparameter tuning record")

expected_candidate_hash = metrics_record["outputs"]["candidate_predictions.csv"]
require(sha256(candidate_path) == expected_candidate_hash,
        "Candidate prediction hash does not match metrics record")

baseline_metrics_record = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
require(baseline_metrics_record.get("status") == "BASELINES_EVALUATED",
        "Baseline metrics status is not BASELINES_EVALUATED")
require(baseline_metrics_record.get("official_test_accessed") is False,
        "Baseline record does not confirm official test remained untouched")
expected_baseline_hash = baseline_metrics_record["outputs"]["baseline_predictions.csv"]
require(sha256(baseline_path) == expected_baseline_hash,
        "Baseline prediction hash does not match baseline metrics record")

candidate = pd.read_csv(candidate_path)
baseline = pd.read_csv(baseline_path)
targets = pd.read_csv(target_path)

require(len(candidate) == EXPECTED_ENGINES, "Unexpected candidate row count")
require(len(baseline) == EXPECTED_ENGINES, "Unexpected baseline row count")
require(len(targets) == EXPECTED_ENGINES, "Unexpected validation target row count")

for frame_name, frame in [
    ("candidate", candidate), ("baseline", baseline), ("targets", targets)
]:
    require(frame["unit"].is_unique, f"{frame_name} has duplicate engine IDs")

for col in ["unit", "cutoff_cycle", "ground_truth_rul"]:
    reference = targets[col].to_numpy()
    require(np.array_equal(candidate[col].to_numpy(), reference),
            f"Candidate {col} alignment failure")
    require(np.array_equal(baseline[col].to_numpy(), reference),
            f"Baseline {col} alignment failure")

y = targets["ground_truth_rul"].to_numpy(dtype=float)

prediction_columns = {
    "Linear Regression": (candidate, "linear_regression_prediction"),
    "Random Forest": (candidate, "random_forest_prediction"),
    "Gradient Boosting": (candidate, "gradient_boosting_prediction"),
    "Constant Median": (baseline, "constant_median_prediction"),
    "Cycle-age Baseline": (baseline, "cycle_age_prediction"),
}

predictions = {}
for name, (frame, column) in prediction_columns.items():
    values = frame[column].to_numpy(dtype=float)
    require(np.isfinite(values).all(), f"Non-finite predictions: {name}")
    predictions[name] = values

# Per-engine losses. Every bootstrap draw resamples engines, not rows.
losses = {}
for name, pred in predictions.items():
    error = pred - y
    nasa = np.where(error < 0, np.exp(-error / 13.0) - 1,
                    np.exp(error / 10.0) - 1)
    losses[name] = {
        "absolute": np.abs(error),
        "squared": error ** 2,
        "nasa": nasa,
    }

model_names = list(predictions)
rng = np.random.default_rng(SEED)
indices = rng.integers(0, EXPECTED_ENGINES,
                       size=(REPETITIONS, EXPECTED_ENGINES))

# One shared resampling matrix is used for every model and every comparison.
bootstrap_metrics = {}
for name in model_names:
    bootstrap_metrics[name] = {
        "MAE": losses[name]["absolute"][indices].mean(axis=1),
        "RMSE": np.sqrt(losses[name]["squared"][indices].mean(axis=1)),
        "NASA_score_mean": losses[name]["nasa"][indices].mean(axis=1),
    }

def observed_metric(name, metric):
    if metric == "MAE":
        return float(losses[name]["absolute"].mean())
    if metric == "RMSE":
        return float(np.sqrt(losses[name]["squared"].mean()))
    return float(losses[name]["nasa"].mean())

rows = []
for i, model_a in enumerate(model_names):
    for model_b in model_names[i + 1:]:
        for metric in ["MAE", "RMSE", "NASA_score_mean"]:
            observed_difference = (
                observed_metric(model_a, metric) -
                observed_metric(model_b, metric)
            )
            differences = (
                bootstrap_metrics[model_a][metric] -
                bootstrap_metrics[model_b][metric]
            )
            lower, upper = np.quantile(differences, [0.025, 0.975])

            rows.append({
                "model_A": model_a,
                "model_B": model_b,
                "metric": metric,
                "observed_A_minus_B": observed_difference,
                "ci_95_percentile_lower": float(lower),
                "ci_95_percentile_upper": float(upper),
                "bootstrap_proportion_A_lower": float(np.mean(differences < 0)),
                "valid_repetitions": int(np.isfinite(differences).sum()),
                "ci_includes_zero": bool(lower <= 0 <= upper),
            })

comparison = pd.DataFrame(rows)
require(len(comparison) == 30, "Unexpected number of pairwise comparisons")
require((comparison["valid_repetitions"] == REPETITIONS).all(),
        "One or more comparisons have invalid bootstrap repetitions")

observed = {}
for name in model_names:
    observed[name] = {
        "MAE": observed_metric(name, "MAE"),
        "RMSE": observed_metric(name, "RMSE"),
        "NASA_score_mean": observed_metric(name, "NASA_score_mean"),
        "NASA_score_sum": observed_metric(name, "NASA_score_mean") * EXPECTED_ENGINES,
    }

STAGING.mkdir(parents=True, exist_ok=False)
comparison_path = STAGING / "paired_bootstrap_comparisons.csv"
summary_path = STAGING / "paired_bootstrap_summary.json"

comparison.to_csv(comparison_path, index=False)

summary = {
    "experiment": "MaintainIQ FD002",
    "status": "PAIRED_BOOTSTRAP_COMPLETED",
    "method": "Paired nonparametric bootstrap resampling validation engines",
    "resampling_unit": "engine",
    "validation_engines": EXPECTED_ENGINES,
    "repetitions": REPETITIONS,
    "seed": SEED,
    "confidence_interval": "95% percentile interval",
    "pairing": "Identical resampled engine indices used for every model",
    "metric_direction": "Lower is better for MAE, RMSE, and NASA score",
    "difference_direction": "model_A minus model_B; negative favors model_A",
    "bootstrap_proportion_note": (
        "Descriptive fraction of bootstrap replicates where model_A has a "
        "lower metric than model_B; not a posterior probability."
    ),
    "engine_ids": [int(x) for x in targets["unit"].tolist()],
    "observed_metrics": observed,
    "input_sha256": {
        "candidate_predictions.csv": sha256(candidate_path),
        "baseline_predictions.csv": sha256(baseline_path),
        "validation_targets.csv": sha256(target_path),
        "candidate_metrics.json": sha256(metrics_path),
    },
    "official_test_accessed": False,
    "models_retrained": False,
    "hyperparameter_tuning_performed": False,
    "comparison_rows": len(comparison),
    "outputs": {
        comparison_path.name: sha256(comparison_path),
    },
}
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
STAGING.replace(OUTPUT)
comparison_path = OUTPUT / comparison_path.name
summary_path = OUTPUT / summary_path.name

print("FD002 PAIRED BOOTSTRAP ANALYSIS COMPLETED")
print(f"Models compared: {len(model_names)}")
print(f"Pairwise comparisons: {len(model_names) * (len(model_names)-1) // 2}")
print(f"Metric comparison rows: {len(comparison)}")
print(f"Repetitions: {REPETITIONS}")
print(f"Seed: {SEED}")
print("Resampling unit: validation engine")
print("Shared paired resamples: Yes")
print("Official test accessed: False")
print(f"Comparison CSV: {comparison_path.relative_to(ROOT)}")
print(f"Summary JSON: {summary_path.relative_to(ROOT)}")
