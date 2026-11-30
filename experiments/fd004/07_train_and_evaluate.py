from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "fd004"
PREPARED = ARTIFACTS / "prepared"
PROPOSAL_PATH = ARTIFACTS / "candidate_experiment" / "model_configuration_proposal.json"
RESULTS = ARTIFACTS / "candidate_experiment" / "results"

TRAIN_PATH = PREPARED / "train_observations.csv.gz"
VALIDATION_PATH = PREPARED / "validation_cutoff.csv.gz"

EXPECTED_TRAIN_SHA256 = (
    "8f93b9ae5ed17ba74caf371fc160013735311fe954823d1d66622febd0aa06a6"
)
EXPECTED_VALIDATION_SHA256 = (
    "05a106d5110c6fd1309ae6dee2a1967dbb2cffd5d2df7898e518e2537aa6b9ec"
)

EXPECTED_CANDIDATES = [
    "median_baseline",
    "cycle_only_baseline",
    "linear_regression",
    "random_forest",
    "gradient_boosting",
]

EXPECTED_PREDICTORS = [
    "cycle", "setting_1", "setting_2", "setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4",
    "sensor_5", "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_10", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16",
    "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def verify_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    require(TRAIN_PATH.is_file(), "Prepared training dataset is missing.")
    require(VALIDATION_PATH.is_file(), "Prepared validation dataset is missing.")
    require(PROPOSAL_PATH.is_file(), "Frozen model proposal is missing.")

    require(
        sha256(TRAIN_PATH) == EXPECTED_TRAIN_SHA256,
        "Training dataset SHA-256 mismatch.",
    )
    require(
        sha256(VALIDATION_PATH) == EXPECTED_VALIDATION_SHA256,
        "Validation dataset SHA-256 mismatch.",
    )

    proposal = load_json(PROPOSAL_PATH)
    require(proposal.get("experiment") == "MaintainIQ FD004",
            "Unexpected experiment in proposal.")
    require(proposal.get("specification_status") == "APPROVED",
            "Experiment specification is not approved.")
    require(proposal.get("prepared_data_status") == "INDEPENDENTLY_VERIFIED",
            "Prepared data is not independently verified.")

    candidates = proposal.get("candidates", [])
    require(
        [item.get("name") for item in candidates] == EXPECTED_CANDIDATES,
        "Frozen candidate list or order has changed.",
    )

    expected_parameters = {
        "median_baseline": {"strategy": "median"},
        "cycle_only_baseline": {
            "scaler": "StandardScaler",
            "regressor": "LinearRegression",
            "fit_intercept": True,
        },
        "linear_regression": {
            "scaler": "StandardScaler",
            "regressor": "LinearRegression",
            "fit_intercept": True,
        },
        "random_forest": {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": 0.8,
            "random_state": 42,
            "n_jobs": 1,
        },
        "gradient_boosting": {
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "loss": "squared_error",
            "random_state": 42,
        },
    }

    for candidate in candidates:
        name = candidate["name"]
        require(
            candidate.get("parameters") == expected_parameters[name],
            f"Frozen parameters changed for {name}.",
        )
    require(proposal.get("predictors") == EXPECTED_PREDICTORS,
            "Frozen predictor list has changed.")
    require(proposal.get("predictor_count") == 25,
            "Unexpected predictor count.")

    train = pd.read_csv(TRAIN_PATH, compression="gzip")
    validation = pd.read_csv(VALIDATION_PATH, compression="gzip")

    expected_columns = ["unit", *EXPECTED_PREDICTORS, "rul"]
    require(train.columns.tolist() == expected_columns,
            "Training dataset columns do not match the frozen schema.")
    require(validation.columns.tolist() == expected_columns,
            "Validation dataset columns do not match the frozen schema.")

    require(train.shape == (48731, 27), "Unexpected training dimensions.")
    require(validation.shape == (50, 27), "Unexpected validation dimensions.")
    require(train["unit"].nunique() == 199, "Unexpected training engine count.")
    require(validation["unit"].nunique() == 50,
            "Unexpected validation engine count.")
    require(set(train["unit"]) .isdisjoint(set(validation["unit"])),
            "Training and validation engine IDs overlap.")
    require(validation["unit"].is_unique,
            "Validation must contain one cutoff row per engine.")

    require(np.isfinite(train[EXPECTED_PREDICTORS + ["rul"]].to_numpy()).all(),
            "Non-finite values in training data.")
    require(np.isfinite(validation[EXPECTED_PREDICTORS + ["rul"]].to_numpy()).all(),
            "Non-finite values in validation data.")
    require((train["rul"] >= 0).all(), "Negative training RUL found.")
    require((validation["rul"] >= 0).all(), "Negative validation RUL found.")

    return train, validation, proposal


def make_models() -> dict:
    return {
        "median_baseline": None,
        "cycle_only_baseline": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression(fit_intercept=True)),
        ]),
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression(fit_intercept=True)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=5,
            loss="squared_error",
            random_state=42,
        ),
    }


def nasa_scores(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    error = predicted - actual
    exponents = np.where(error < 0, -error / 13.0, error / 10.0)
    require(np.isfinite(exponents).all(), "Non-finite NASA score exponent.")
    require((exponents < 700).all(),
            "NASA score exponent exceeds safe numerical range.")
    return np.expm1(exponents)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MaintainIQ FD004 authorized validation training."
    )
    parser.add_argument(
        "--training-approved",
        action="store_true",
        help="Confirm the user's explicit authorization to train the five candidates.",
    )
    args = parser.parse_args()

    require(args.training_approved,
            "Training blocked: explicit --training-approved flag is required.")

    require(RESULTS.is_dir(), "Candidate results directory is missing.")
    require(not any(RESULTS.iterdir()),
            "Results directory is not empty; refusing to overwrite files.")

    free_bytes = shutil.disk_usage(ROOT.anchor).free
    require(free_bytes >= 2 * 1024**3,
            "Less than 2 GB free on the project drive; training blocked.")

    print("FD004 input verification: START", flush=True)
    train, validation, proposal = verify_inputs()
    print("FD004 input verification: PASS", flush=True)

    predictors = EXPECTED_PREDICTORS
    X_train = train[predictors]
    y_train = train["rul"].to_numpy(dtype=float)
    X_validation = validation[predictors]
    y_validation = validation["rul"].to_numpy(dtype=float)

    models = make_models()
    metric_results = {}
    prediction_frame = pd.DataFrame({
        "unit": validation["unit"].astype(int),
        "actual_rul": y_validation,
    })

    for name in EXPECTED_CANDIDATES:
        print(f"Training and evaluating: {name}", flush=True)

        if name == "median_baseline":
            predicted = np.full(
                len(validation), float(np.median(y_train)), dtype=float
            )
        else:
            model = models[name]
            selected_predictors = (
                ["cycle"] if name == "cycle_only_baseline" else predictors
            )
            model.fit(X_train[selected_predictors], y_train)
            predicted = np.asarray(
                model.predict(X_validation[selected_predictors]),
                dtype=float,
            )

        require(predicted.shape == y_validation.shape,
                f"Unexpected prediction dimensions for {name}.")
        require(np.isfinite(predicted).all(),
                f"Non-finite predictions for {name}.")

        scores = nasa_scores(y_validation, predicted)
        metrics = {
            "mae": float(mean_absolute_error(y_validation, predicted)),
            "rmse": float(math.sqrt(mean_squared_error(y_validation, predicted))),
            "nasa_score_sum": float(np.sum(scores)),
            "nasa_score_mean": float(np.mean(scores)),
        }
        require(all(math.isfinite(value) for value in metrics.values()),
                f"Non-finite metric for {name}.")

        metric_results[name] = metrics
        prediction_frame[f"{name}_prediction"] = predicted

        print(
            f"  MAE={metrics['mae']:.6f}  "
            f"RMSE={metrics['rmse']:.6f}  "
            f"NASA mean={metrics['nasa_score_mean']:.6f}",
            flush=True,
        )

    result_payload = {
        "experiment": "MaintainIQ FD004",
        "status": "VALIDATION_TRAINING_AND_EVALUATION_COMPLETED",
        "training_authorization_source": "Explicit user approval in conversation",
        "training_rows": int(len(train)),
        "training_engines": int(train["unit"].nunique()),
        "validation_rows": int(len(validation)),
        "validation_engines": int(validation["unit"].nunique()),
        "predictor_count": len(predictors),
        "candidate_order": EXPECTED_CANDIDATES,
        "metrics": metric_results,
        "dataset_sha256": {
            "training": EXPECTED_TRAIN_SHA256,
            "validation": EXPECTED_VALIDATION_SHA256,
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "paired_bootstrap_performed": False,
        "paired_bootstrap_authorized": False,
        "official_test_accessed": False,
        "official_test_evaluation_performed": False,
        "model_selection_performed": False,
        "model_artifacts_saved": False,
    }

    metrics_path = RESULTS / "fd004_validation_metrics.json"
    predictions_path = RESULTS / "fd004_validation_predictions.csv"

    with metrics_path.open("x", encoding="utf-8") as handle:
        json.dump(result_payload, handle, indent=2, allow_nan=False)
        handle.write("\n")

    prediction_frame.to_csv(
        predictions_path, index=False, encoding="utf-8"
    )

    print("\nFD004 VALIDATION EXPERIMENT COMPLETED", flush=True)
    print(f"Metrics: {metrics_path}", flush=True)
    print(f"Predictions: {predictions_path}", flush=True)
    print("Five candidates evaluated: YES", flush=True)
    print("Paired bootstrap: NOT PERFORMED", flush=True)
    print("Model selection: NOT PERFORMED", flush=True)
    print("Official test accessed: NO", flush=True)
    print("Model artifacts saved: NO", flush=True)


if __name__ == "__main__":
    main()

