import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "artifacts/fd002/prepared"
EXPERIMENT = ROOT / "artifacts/fd002/candidate_experiment"
CONFIG_FILE = EXPERIMENT / "candidate_config.json"
OUTPUT = EXPERIMENT / "results"
STAGING = EXPERIMENT / ".results_staging"

FILES = {
    "training_features.csv": PREPARED / "training_features.csv",
    "training_targets.csv": PREPARED / "training_targets.csv",
    "validation_features.csv": PREPARED / "validation_features.csv",
    "validation_targets.csv": PREPARED / "validation_targets.csv",
}

EXPECTED_PREDICTORS = (
    ["cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nasa_score(actual, predicted):
    differences = predicted - actual

    with np.errstate(over="raise", invalid="raise"):
        scores = np.where(
            differences < 0,
            np.exp(-differences / 13.0) - 1.0,
            np.exp(differences / 10.0) - 1.0,
        )

    require(np.isfinite(scores).all(), "Non-finite NASA scores.")
    return float(scores.sum()), float(scores.mean())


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
        description="MaintainIQ FD002 candidate model evaluation"
    )
    parser.add_argument(
        "--confirm-candidate-training-authorized",
        action="store_true",
        help="Confirm explicit approval for the three frozen candidate models.",
    )
    args = parser.parse_args()

    if not args.confirm_candidate_training_authorized:
        raise SystemExit(
            "STOP: Candidate model fitting is not authorized for this run. "
            "Use the confirmation flag only after explicit approval."
        )

    require(CONFIG_FILE.is_file(), "Frozen candidate configuration is missing.")
    require(not OUTPUT.exists(), "Results directory exists; refusing to overwrite.")

    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    require(
        config["status"] == "CONFIGURATION_FROZEN_NOT_EXECUTED",
        "Candidate configuration status is invalid.",
    )
    require(config["training_authorized"] is True, "Training authorization missing.")
    require(config["evaluation"]["hyperparameter_tuning"] is False,
            "Hyperparameter tuning must remain disabled.")
    require(config["evaluation"]["official_test_access"] is False,
            "Official test access must remain disabled.")
    require(config["evaluation"]["training_engines"] == 208,
            "Unexpected training engine count.")
    require(config["evaluation"]["validation_engines"] == 52,
            "Unexpected validation engine count.")

    models_config = config["models"]

    require(
        models_config["linear_regression"]["predictors"]
            == "all 25 approved predictors"
        and models_config["linear_regression"]["fit_intercept"] is True
        and models_config["linear_regression"]["preprocessing"]["method"] == "StandardScaler"
        and models_config["linear_regression"]["preprocessing"]["fit_data"]
            == "training data only",
        "Linear Regression configuration mismatch.",
    )

    rf_config = models_config["random_forest"]
    require(
        rf_config == {
            "predictors": "all 25 approved predictors",
            "n_estimators": 300,
            "max_features": 1.0,
            "min_samples_leaf": 1,
            "random_state": 42,
        },
        "Random Forest configuration mismatch.",
    )

    gb_config = models_config["gradient_boosting"]
    require(
        gb_config == {
            "predictors": "all 25 approved predictors",
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "loss": "squared_error",
            "random_state": 42,
        },
        "Gradient Boosting configuration mismatch.",
    )

    manifest_file = PREPARED / "preparation_manifest.json"
    require(manifest_file.is_file(), "Prepared-data manifest is missing.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    require(
        manifest["status"] == "DATASETS_PREPARED_NOT_TRAINED",
        "Prepared-data manifest status mismatch.",
    )
    require(manifest["official_test_accessed"] is False,
            "Prepared-data manifest reports official test access.")
    require(manifest["model_training_performed"] is False,
            "Prepared-data manifest is not in its original prepared state.")

    for filename, path in FILES.items():
        require(path.is_file(), f"Missing prepared input: {filename}")
        expected_hash = manifest["outputs"][filename]["sha256"]
        require(sha256(path) == expected_hash,
                f"Prepared input hash mismatch: {filename}")

    baseline_dir = ROOT / "artifacts/fd002/baselines"
    baseline_metrics_file = baseline_dir / "baseline_metrics.json"
    baseline_predictions_file = baseline_dir / "baseline_predictions.csv"

    require(baseline_metrics_file.is_file(), "Verified baseline metrics are missing.")
    require(baseline_predictions_file.is_file(), "Baseline predictions are missing.")

    baseline_metrics = json.loads(
        baseline_metrics_file.read_text(encoding="utf-8")
    )
    require(
        baseline_metrics["outputs"]["baseline_predictions.csv"]
        == sha256(baseline_predictions_file),
        "Baseline prediction artifact hash mismatch.",
    )
    require(baseline_metrics["validation_engines"] == 52,
            "Baseline validation count mismatch.")
    require(baseline_metrics["official_test_accessed"] is False,
            "Baseline record reports official test access.")

    training_x = pd.read_csv(FILES["training_features.csv"])
    training_y = pd.read_csv(FILES["training_targets.csv"])
    validation_x = pd.read_csv(FILES["validation_features.csv"])
    validation_y = pd.read_csv(FILES["validation_targets.csv"])

    predictors = manifest["predictor_columns"]

    require(predictors == EXPECTED_PREDICTORS,
            "Prepared predictor list differs from approved 25 predictors.")
    require("unit" not in predictors, "Engine identifier cannot be a predictor.")

    require(
        training_x[["unit", "cycle"]].equals(training_y[["unit", "cycle"]]),
        "Training feature-target alignment failed.",
    )
    require(
        validation_x["unit"].equals(validation_y["unit"]),
        "Validation feature-target alignment failed.",
    )
    require(
        validation_x["cycle"].equals(validation_y["cutoff_cycle"]),
        "Validation cutoff alignment failed.",
    )

    baseline_predictions = pd.read_csv(baseline_predictions_file)
    require(
        np.array_equal(
            baseline_predictions["unit"].to_numpy(),
            validation_x["unit"].to_numpy(),
        ),
        "Baseline and candidate validation engine IDs differ.",
    )
    require(
        np.array_equal(
            baseline_predictions["cutoff_cycle"].to_numpy(dtype=float),
            validation_y["cutoff_cycle"].to_numpy(dtype=float),
        ),
        "Baseline and candidate validation cutoffs differ.",
    )
    require(
        np.array_equal(
            baseline_predictions["ground_truth_rul"].to_numpy(dtype=float),
            validation_y["ground_truth_rul"].to_numpy(dtype=float),
        ),
        "Baseline and candidate validation targets differ.",
    )

    train_units = set(training_x["unit"])
    valid_units = set(validation_x["unit"])

    require(len(training_x) == 43083, "Unexpected training row count.")
    require(len(validation_x) == 52, "Unexpected validation row count.")
    require(len(train_units) == 208, "Expected 208 unique training engines.")
    require(len(valid_units) == 52, "Expected 52 unique validation engines.")
    require(train_units.isdisjoint(valid_units), "Engine leakage detected.")
    require(validation_x["unit"].is_unique, "Duplicate validation engine.")

    X_train = training_x[predictors]
    X_valid = validation_x[predictors]
    y_train = training_y["RUL"].to_numpy(dtype=float)
    y_valid = validation_y["ground_truth_rul"].to_numpy(dtype=float)

    require(
        np.isfinite(X_train.to_numpy(dtype=float)).all()
        and np.isfinite(X_valid.to_numpy(dtype=float)).all()
        and np.isfinite(y_train).all()
        and np.isfinite(y_valid).all(),
        "Non-finite training or validation data detected.",
    )
    require((y_train >= 0).all() and (y_valid >= 0).all(),
            "Negative RUL target detected.")

    estimators = {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression(fit_intercept=True)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=rf_config["n_estimators"],
            max_features=rf_config["max_features"],
            min_samples_leaf=rf_config["min_samples_leaf"],
            random_state=rf_config["random_state"],
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=gb_config["n_estimators"],
            learning_rate=gb_config["learning_rate"],
            max_depth=gb_config["max_depth"],
            min_samples_leaf=gb_config["min_samples_leaf"],
            loss=gb_config["loss"],
            random_state=gb_config["random_state"],
        ),
    }

    print("MAINTAINIQ FD002 CANDIDATE EVALUATION")
    print("=" * 55)
    print("Training engines:", len(train_units))
    print("Training observations:", len(training_x))
    print("Validation engines:", len(valid_units))
    print("Predictors:", len(predictors))
    print("Hyperparameter tuning: Disabled")
    print("Official test access: Disabled")

    predictions = pd.DataFrame({
        "unit": validation_x["unit"],
        "cutoff_cycle": validation_y["cutoff_cycle"],
        "ground_truth_rul": y_valid,
    })

    model_metrics = {}
    fitted_models = {}

    for name, estimator in estimators.items():
        print(f"\nFitting {name}...")
        estimator.fit(X_train, y_train)

        predicted = np.asarray(estimator.predict(X_valid), dtype=float)
        require(predicted.shape == (52,), f"{name}: unexpected prediction shape.")
        require(np.isfinite(predicted).all(), f"{name}: non-finite predictions.")

        predictions[f"{name}_prediction"] = predicted
        predictions[f"{name}_signed_error"] = predicted - y_valid
        predictions[f"{name}_absolute_error"] = np.abs(predicted - y_valid)

        model_metrics[name] = calculate_metrics(y_valid, predicted)
        fitted_models[name] = estimator

        print("  MAE:", model_metrics[name]["MAE"])
        print("  RMSE:", model_metrics[name]["RMSE"])
        print("  NASA score:", model_metrics[name]["NASA_score_sum"])

    require(not OUTPUT.exists(), "Results directory appeared during evaluation.")
    require(not STAGING.exists(), "Staging directory exists; inspect before proceeding.")
    STAGING.mkdir(parents=True)

    predictions_path = STAGING / "candidate_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    model_paths = {}
    for name, estimator in fitted_models.items():
        model_path = STAGING / f"{name}.joblib"
        joblib.dump(estimator, model_path)
        model_paths[name] = model_path

    metrics = {
        "experiment": "MaintainIQ FD002",
        "status": "CANDIDATES_EVALUATED",
        "configuration_sha256": sha256(CONFIG_FILE),
        "training_engines": 208,
        "training_observations": 43083,
        "validation_engines": 52,
        "predictor_columns": predictors,
        "training_weighting": "observation-weighted",
        "validation_weighting": "one equally weighted prediction per engine",
        "preprocessing": "StandardScaler fitted within Linear Regression pipeline on training data only",
        "candidate_models": model_metrics,
        "baseline_reference": baseline_metrics["baselines"],
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "input_sha256": {
            filename: sha256(path) for filename, path in FILES.items()
        },
        "official_test_accessed": False,
        "hyperparameter_tuning_performed": False,
        "candidate_models_trained": True,
    }

    metrics["outputs"] = {
        predictions_path.name: sha256(predictions_path),
        **{path.name: sha256(path) for path in model_paths.values()},
    }

    metrics_path = STAGING / "candidate_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    STAGING.replace(OUTPUT)

    print("\nCANDIDATE EVALUATION COMPLETED")
    print("Predictions:", (OUTPUT / predictions_path.name).relative_to(ROOT))
    print("Metrics:", (OUTPUT / metrics_path.name).relative_to(ROOT))
    print("Model artifacts:", len(model_paths))
    print("Official test accessed: False")
    print("Hyperparameter tuning performed: False")


if __name__ == "__main__":
    main()
