import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[2]
PREPARED_DIR = ROOT / "artifacts/fd002/prepared"
OUTPUT_DIR = ROOT / "artifacts/fd002/baselines"

MANIFEST_FILE = PREPARED_DIR / "preparation_manifest.json"

FILES = {
    "training_features": PREPARED_DIR / "training_features.csv",
    "training_targets": PREPARED_DIR / "training_targets.csv",
    "validation_features": PREPARED_DIR / "validation_features.csv",
    "validation_targets": PREPARED_DIR / "validation_targets.csv",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nasa_score(actual, predicted):
    differences = predicted - actual
    scores = np.where(
        differences < 0,
        np.exp(-differences / 13.0) - 1.0,
        np.exp(differences / 10.0) - 1.0
    )
    return float(np.sum(scores)), float(np.mean(scores))


def calculate_metrics(actual, predicted):
    score_sum, score_mean = nasa_score(actual, predicted)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "NASA_score_sum": score_sum,
        "NASA_score_mean": score_mean,
    }


def main():
    parser = argparse.ArgumentParser(
        description="MaintainIQ FD002 baseline evaluation"
    )
    parser.add_argument(
        "--confirm-training-authorized",
        action="store_true",
        help="Explicitly authorize baseline fitting and evaluation."
    )
    args = parser.parse_args()

    if not args.confirm_training_authorized:
        raise SystemExit(
            "STOP: Baseline fitting is not authorized. "
            "Obtain explicit approval before using "
            "--confirm-training-authorized."
        )

    print("MAINTAINIQ FD002 BASELINE EVALUATION")
    print("=" * 55)

    manifest = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8")
    )

    require(
        manifest["status"] == "DATASETS_PREPARED_NOT_TRAINED",
        "Prepared dataset manifest status is invalid."
    )
    require(
        manifest["official_test_accessed"] is False,
        "Official test access is not permitted."
    )
    require(
        manifest["model_training_performed"] is False,
        "Unexpected prepared-data training status."
    )

    for name, path in FILES.items():
        require(path.is_file(), f"Missing input: {name}")

        filename = path.name
        expected_hash = manifest["outputs"][filename]["sha256"]

        require(
            sha256(path) == expected_hash,
            f"Prepared input hash mismatch: {filename}"
        )

    training_x = pd.read_csv(FILES["training_features"])
    training_y = pd.read_csv(FILES["training_targets"])
    validation_x = pd.read_csv(FILES["validation_features"])
    validation_y = pd.read_csv(FILES["validation_targets"])

    predictors = manifest["predictor_columns"]

    expected_predictors = (
        ["cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    require(
        predictors == expected_predictors,
        "Predictor columns do not match the approved 25-column feature set."
    )
    require("unit" not in predictors, "Engine ID cannot be a predictor.")

    require(
        training_x[["unit", "cycle"]].equals(
            training_y[["unit", "cycle"]]
        ),
        "Training feature-target alignment failed."
    )

    require(
        validation_x["unit"].equals(validation_y["unit"]),
        "Validation feature-target alignment failed."
    )

    require(
        validation_x["cycle"].equals(validation_y["cutoff_cycle"]),
        "Validation cutoff-cycle alignment failed."
    )

    require(
        set(training_x["unit"]).isdisjoint(set(validation_x["unit"])),
        "Training-validation engine leakage detected."
    )

    require(
        len(training_x) == 43083 and len(validation_x) == 52,
        "Unexpected prepared dataset dimensions."
    )

    X_train = training_x[predictors]
    y_train = training_y["RUL"].to_numpy(dtype=float)

    X_valid = validation_x[predictors]
    y_valid = validation_y["ground_truth_rul"].to_numpy(dtype=float)

    require(
        np.isfinite(X_train.to_numpy(dtype=float)).all()
        and np.isfinite(X_valid.to_numpy(dtype=float)).all()
        and np.isfinite(y_train).all()
        and np.isfinite(y_valid).all(),
        "Non-finite model inputs or targets detected."
    )

    # Baseline 1: training-observation median.
    median_prediction = float(np.median(y_train))
    median_predictions = np.full(len(y_valid), median_prediction)

    # Baseline 2: cycle-age-only linear regression.
    cycle_model = LinearRegression()
    cycle_model.fit(X_train[["cycle"]], y_train)

    cycle_predictions = cycle_model.predict(X_valid[["cycle"]])

    require(
        np.isfinite(median_predictions).all()
        and np.isfinite(cycle_predictions).all(),
        "Non-finite baseline predictions detected."
    )

    predictions = pd.DataFrame({
        "unit": validation_x["unit"],
        "cutoff_cycle": validation_y["cutoff_cycle"],
        "ground_truth_rul": y_valid,
        "constant_median_prediction": median_predictions,
        "cycle_age_prediction": cycle_predictions,
    })

    for name in ["constant_median", "cycle_age"]:
        column = f"{name}_prediction"
        predictions[f"{name}_signed_error"] = (
            predictions[column] - predictions["ground_truth_rul"]
        )
        predictions[f"{name}_absolute_error"] = (
            predictions[f"{name}_signed_error"].abs()
        )

    metrics = {
        "experiment": "MaintainIQ FD002",
        "status": "BASELINES_EVALUATED",
        "training_engines": 208,
        "training_observations": 43083,
        "validation_engines": 52,
        "predictor_columns": predictors,
        "training_weighting": "observation-weighted",
        "validation_weighting": "one equally weighted prediction per engine",
        "baselines": {
            "constant_median": {
                "prediction_value": median_prediction,
                **calculate_metrics(y_valid, median_predictions)
            },
            "cycle_age_linear_regression": {
                "predictor": "cycle only",
                "fit_intercept": bool(cycle_model.fit_intercept),
                "coefficient": float(cycle_model.coef_[0]),
                "intercept": float(cycle_model.intercept_),
                **calculate_metrics(y_valid, cycle_predictions)
            }
        },
        "baseline_model_fitting_performed": True,
        "candidate_models_trained": False,
        "official_test_accessed": False
    }

    require(
        not OUTPUT_DIR.exists(),
        "Baseline output directory exists; refusing to overwrite."
    )

    OUTPUT_DIR.mkdir(parents=True)

    predictions_path = OUTPUT_DIR / "baseline_predictions.csv"
    metrics_path = OUTPUT_DIR / "baseline_metrics.json"

    predictions.to_csv(predictions_path, index=False)

    metrics["input_sha256"] = {
        name: sha256(path)
        for name, path in FILES.items()
    }
    metrics["outputs"] = {
        predictions_path.name: sha256(predictions_path)
    }

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("\nBASELINE EVALUATION COMPLETED")
    print("Validation engines:", len(predictions))
    print("Constant median MAE:", metrics["baselines"]["constant_median"]["MAE"])
    print("Cycle-age MAE:", metrics["baselines"]["cycle_age_linear_regression"]["MAE"])
    print("Predictions:", predictions_path.relative_to(ROOT))
    print("Metrics:", metrics_path.relative_to(ROOT))
    print("Official test accessed: False")
    print("Candidate models trained: False")


if __name__ == "__main__":
    main()
