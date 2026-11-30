from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "fd003"
CONFIG_PATH = ARTIFACTS / "candidate_experiment" / "model_configuration_frozen.json"
PREP_PATH = ARTIFACTS / "prepared" / "preparation_manifest.json"
TRAIN_PATH = ARTIFACTS / "prepared" / "train_observations.csv.gz"
VALID_PATH = ARTIFACTS / "prepared" / "validation_cutoff.csv.gz"
OUTPUT_DIR = ARTIFACTS / "candidate_experiment" / "results"

EXPECTED_FEATURES = [
    "cycle", "setting_1", "setting_2", "sensor_2", "sensor_3",
    "sensor_4", "sensor_6", "sensor_7", "sensor_8", "sensor_9",
    "sensor_10", "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def nasa_scores(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    residual = predicted - actual
    result = np.empty_like(residual, dtype=float)
    early = residual < 0
    result[early] = np.expm1(-residual[early] / 13.0)
    result[~early] = np.expm1(residual[~early] / 10.0)
    require(np.isfinite(result).all(), "NASA score calculation produced non-finite values.")
    return result


def build_models(config: dict) -> dict:
    models = {}
    definitions = config["models"]

    models["median_baseline"] = None

    models["cycle_only_baseline"] = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression(**definitions["cycle_only_baseline"]["steps"][1]["parameters"])),
    ])

    models["linear_regression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression(**definitions["linear_regression"]["steps"][1]["parameters"])),
    ])

    models["random_forest"] = RandomForestRegressor(
        **definitions["random_forest"]["parameters"]
    )

    models["gradient_boosting"] = GradientBoostingRegressor(
        **definitions["gradient_boosting"]["parameters"]
    )
    return models


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MaintainIQ FD003 approved candidate-model experiment."
    )
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="Explicitly authorize model fitting for this run.",
    )
    args = parser.parse_args()

    require(CONFIG_PATH.is_file(), "Frozen model configuration is missing.")
    require(PREP_PATH.is_file(), "Preparation manifest is missing.")
    require(TRAIN_PATH.is_file() and VALID_PATH.is_file(), "Prepared datasets are missing.")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    prep = json.loads(PREP_PATH.read_text(encoding="utf-8"))

    require(config["status"] == "FROZEN_MODEL_CONFIGURATION", "Configuration is not frozen.")
    require(config["approval"]["user_approval"] == "Approved", "User approval is missing.")
    require(config["approval"]["freeze_status"] == "Frozen", "Freeze status is invalid.")
    require(prep["status"] == "PREPARED_DATASETS", "Prepared dataset status is invalid.")
    require(config["predictor_count"] == 19, "Frozen predictor count is not 19.")
    require(prep["feature_policy"]["predictors"] == EXPECTED_FEATURES, "Feature policy mismatch.")
    require(config["models"]["linear_regression"]["predictors"] == EXPECTED_FEATURES,
            "Linear regression feature mismatch.")
    require(config["models"]["random_forest"]["predictors"] == EXPECTED_FEATURES,
            "Random forest feature mismatch.")
    require(config["models"]["gradient_boosting"]["predictors"] == EXPECTED_FEATURES,
            "Gradient boosting feature mismatch.")

    require(sha256(TRAIN_PATH).upper() == prep["training_dataset"]["sha256"].upper(),
            "Training dataset hash mismatch.")
    require(sha256(VALID_PATH).upper() == prep["validation_dataset"]["sha256"].upper(),
            "Validation dataset hash mismatch.")

    train = pd.read_csv(TRAIN_PATH)
    valid = pd.read_csv(VALID_PATH)

    require(len(train) == 20074 and train["unit"].nunique() == 80,
            "Training dataset dimensions do not match the frozen manifest.")
    require(len(valid) == 20 and valid["unit"].nunique() == 20,
            "Validation dataset dimensions do not match the frozen manifest.")
    require(train["unit"].nunique() == 80, "Unexpected training engine count.")
    require(set(train["unit"]).isdisjoint(set(valid["unit"])),
            "Training/validation engine overlap detected.")
    require(train["unit"].nunique() + valid["unit"].nunique() == 100,
            "Engine partition does not cover 100 engines.")
    require(valid["unit"].is_unique, "Validation must contain one row per engine.")
    require(list(train.columns) == ["unit"] + EXPECTED_FEATURES + ["rul"],
            "Unexpected training columns or column order.")
    require(list(valid.columns) == ["unit"] + EXPECTED_FEATURES + ["rul"],
            "Unexpected validation columns or column order.")
    require(np.isfinite(train[EXPECTED_FEATURES + ["rul"]].to_numpy()).all(),
            "Training data contains non-finite values.")
    require(np.isfinite(valid[EXPECTED_FEATURES + ["rul"]].to_numpy()).all(),
            "Validation data contains non-finite values.")
    require((train["rul"] >= 0).all(), "Negative training target detected.")
    require((valid["rul"] >= 0).all(), "Negative validation target detected.")

    if not args.authorize_training:
        print("PRE-FLIGHT VALIDATION: PASSED")
        print("Configuration: FROZEN_MODEL_CONFIGURATION")
        print("Training rows/engines:", len(train), train["unit"].nunique())
        print("Validation rows/engines:", len(valid), valid["unit"].nunique())
        print("Predictors:", len(EXPECTED_FEATURES))
        print("Training authorized for this run: NO")
        print("No model fitting or evaluation was performed.")
        print("To execute after explicit authorization, use --authorize-training.")
        return

    require(config["approval"]["training_authorized"] is False,
            "Unexpected configuration authorization state.")
    require(not OUTPUT_DIR.exists() or not any(OUTPUT_DIR.iterdir()),
            "Results directory already contains files; refusing to overwrite.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train = train[EXPECTED_FEATURES]
    y_train = train["rul"].to_numpy(dtype=float)
    X_valid = valid[EXPECTED_FEATURES]
    y_valid = valid["rul"].to_numpy(dtype=float)
    engine_ids = valid["unit"].to_numpy(dtype=int)

    models = build_models(config)
    predictions = {}

    for name, model in models.items():
        if name == "median_baseline":
            prediction = np.full(len(valid), float(np.median(y_train)))
        else:
            model.fit(
                X_train[["cycle"]] if name == "cycle_only_baseline" else X_train,
                y_train,
            )
            prediction = model.predict(
                X_valid[["cycle"]] if name == "cycle_only_baseline" else X_valid
            )

        require(prediction.shape == (20,), f"{name}: expected 20 predictions.")
        require(np.isfinite(prediction).all(), f"{name}: non-finite predictions.")
        predictions[name] = prediction.astype(float)

    metrics = {}
    score_vectors = {}

    for name, prediction in predictions.items():
        errors = prediction - y_valid
        nasa = nasa_scores(y_valid, prediction)
        score_vectors[name] = {
            "mae": np.abs(errors),
            "squared_error": errors ** 2,
            "nasa_score": nasa,
        }
        metrics[name] = {
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "nasa_score_sum": float(np.sum(nasa)),
            "nasa_score_mean": float(np.mean(nasa)),
            "prediction_count": int(len(prediction)),
        }

    bootstrap_config = config["paired_bootstrap"]
    repetitions = int(bootstrap_config["repetitions"])
    seed = int(bootstrap_config["random_seed"])
    rng = np.random.default_rng(seed)
    model_names = list(predictions)
    metric_names = ["mae", "rmse", "nasa_score"]
    bootstrap_values = {
        metric: {
            (a, b): np.empty(repetitions, dtype=float)
            for a, b in itertools.combinations(model_names, 2)
        }
        for metric in metric_names
    }

    for repetition in range(repetitions):
        indices = rng.integers(0, len(y_valid), size=len(y_valid))
        for a, b in itertools.combinations(model_names, 2):
            for metric in metric_names:
                if metric == "mae":
                    value_a = np.mean(score_vectors[a]["mae"][indices])
                    value_b = np.mean(score_vectors[b]["mae"][indices])
                elif metric == "rmse":
                    value_a = np.sqrt(np.mean(score_vectors[a]["squared_error"][indices]))
                    value_b = np.sqrt(np.mean(score_vectors[b]["squared_error"][indices]))
                else:
                    value_a = np.mean(score_vectors[a]["nasa_score"][indices])
                    value_b = np.mean(score_vectors[b]["nasa_score"][indices])
                bootstrap_values[metric][(a, b)][repetition] = value_a - value_b

    bootstrap_results = {}
    for metric in metric_names:
        bootstrap_results[metric] = {}
        for (a, b), differences in bootstrap_values[metric].items():
            bootstrap_results[metric][f"{a}_minus_{b}"] = {
                "observed_difference": (
                    metrics[a]["mae"] - metrics[b]["mae"] if metric == "mae"
                    else metrics[a]["rmse"] - metrics[b]["rmse"] if metric == "rmse"
                    else metrics[a]["nasa_score_mean"] - metrics[b]["nasa_score_mean"]
                ),
                "confidence_interval_95_percent": [
                    float(np.percentile(differences, 2.5)),
                    float(np.percentile(differences, 97.5)),
                ],
                "bootstrap_proportion_first_model_lower": float(np.mean(differences < 0)),
                "valid_replicates": int(np.isfinite(differences).sum()),
            }

    prediction_frame = pd.DataFrame({
        "unit": engine_ids,
        "actual_rul": y_valid,
    })
    for name, prediction in predictions.items():
        prediction_frame[f"{name}_prediction"] = prediction
    prediction_frame.to_csv(OUTPUT_DIR / "validation_predictions.csv", index=False)

    result = {
        "experiment": "MaintainIQ FD003",
        "status": "VALIDATION_EVALUATION_COMPLETED",
        "configuration_status": config["status"],
        "training_rows": int(len(train)),
        "training_engines": int(train["unit"].nunique()),
        "validation_engines": int(len(valid)),
        "predictors": EXPECTED_FEATURES,
        "metrics": metrics,
        "bootstrap": {
            "repetitions": repetitions,
            "seed": seed,
            "confidence_level": 0.95,
            "unit": "Validation engine",
            "comparison_results": bootstrap_results,
            "interpretation": "Bootstrap proportions are descriptive, not posterior probabilities.",
        },
        "software_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "training_dataset_sha256": sha256(TRAIN_PATH),
        "validation_dataset_sha256": sha256(VALID_PATH),
        "official_test_evaluation": "NOT PERFORMED",
    }

    with (OUTPUT_DIR / "validation_metrics_and_bootstrap.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    print("FD003 VALIDATION EXPERIMENT COMPLETED")
    print("Models evaluated:", len(metrics))
    print("Validation engines:", len(valid))
    print("Bootstrap repetitions:", repetitions)
    print("Results directory:", OUTPUT_DIR)
    print("Official test evaluation: NOT PERFORMED")


if __name__ == "__main__":
    main()
