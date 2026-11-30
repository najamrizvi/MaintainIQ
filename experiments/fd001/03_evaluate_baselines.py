import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
DATA_DIR = ROOT / "artifacts/fd001/prepared"
OUTPUT_DIR = ROOT / "artifacts/fd001/baselines"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

training_features = pd.read_csv(DATA_DIR / "training_features.csv")
training_targets = pd.read_csv(DATA_DIR / "training_targets.csv")
validation_features = pd.read_csv(DATA_DIR / "validation_features.csv")
validation_targets = pd.read_csv(DATA_DIR / "validation_targets.csv")

for frame in (
    training_features, training_targets,
    validation_features, validation_targets
):
    frame["unit"] = frame["unit"].astype(int)

# Training-only baseline statistics.
constant_prediction = float(training_targets["RUL"].median())

final_cycles = (
    training_features.groupby("unit")["cycle"].max()
)
median_failure_cycle = float(final_cycles.median())

# Align the 20 validation observations and their separate labels.
validation = validation_features[["unit", "cycle"]].merge(
    validation_targets[["unit", "ground_truth_rul"]],
    on="unit",
    validate="one_to_one"
).sort_values("unit").reset_index(drop=True)

actual = validation["ground_truth_rul"].to_numpy(dtype=float)

predictions = pd.DataFrame({
    "unit": validation["unit"],
    "cutoff_cycle": validation["cycle"],
    "actual_rul": actual,
    "constant_median_prediction": constant_prediction,
    "cycle_age_prediction": np.maximum(
        0,
        median_failure_cycle - validation["cycle"].to_numpy(dtype=float)
    )
})

def calculate_metrics(y_true, y_pred):
    errors = y_pred - y_true
    nasa_penalties = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0
    )

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "NASA_score_sum": float(np.sum(nasa_penalties)),
        "NASA_score_mean": float(np.mean(nasa_penalties))
    }

constant_metrics = calculate_metrics(
    actual,
    predictions["constant_median_prediction"].to_numpy()
)

cycle_age_metrics = calculate_metrics(
    actual,
    predictions["cycle_age_prediction"].to_numpy()
)

results = {
    "experiment": "MaintainIQ FD001",
    "status": "BASELINES_EVALUATED_CANDIDATES_NOT_TRAINED",
    "validation_engine_count": len(validation),
    "validation_prediction_count": len(actual),
    "training_row_median_rul": constant_prediction,
    "median_training_engine_final_cycle": median_failure_cycle,
    "baselines": {
        "constant_median": constant_metrics,
        "cycle_age": cycle_age_metrics
    },
    "metric_direction": "Lower is better",
    "nasa_score_definition": {
        "error": "prediction - actual",
        "underprediction": "exp(-error / 13) - 1",
        "overprediction": "exp(error / 10) - 1"
    },
    "validation_cohort": "Frozen 20-engine pre-failure cohort",
    "official_test_data_accessed": False,
    "candidate_models_trained": False
}

predictions_path = OUTPUT_DIR / "baseline_predictions.csv"
results_path = OUTPUT_DIR / "baseline_metrics.json"

predictions.to_csv(predictions_path, index=False)
results_path.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("FD001 baseline evaluation completed.")
print("\nValidation predictions:", len(predictions))
print("Training median RUL:", round(constant_prediction, 4))
print("Median training final cycle:", round(median_failure_cycle, 4))

for name, metrics in results["baselines"].items():
    print(f"\n{name.upper()}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

print("\nSaved predictions:", predictions_path)
print("Saved metrics:", results_path)
print("Predictions SHA-256:",
      hashlib.sha256(predictions_path.read_bytes()).hexdigest())
print("Metrics SHA-256:",
      hashlib.sha256(results_path.read_bytes()).hexdigest())
print("\nOfficial test accessed: False")
print("Candidate models trained: False")
