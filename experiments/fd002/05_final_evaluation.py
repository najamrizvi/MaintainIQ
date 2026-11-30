import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path.cwd()

TRAIN_PATH = ROOT / "data/raw/extracted/train_FD002.txt"
TEST_PATH = ROOT / "data/raw/extracted/test_FD002.txt"
RUL_PATH = ROOT / "data/raw/extracted/RUL_FD002.txt"

BASE = ROOT / "artifacts/fd002"
PREPARED_DIR = BASE / "prepared"
DESIGN_DIR = BASE / "validation_design"
CANDIDATE_DIR = BASE / "candidate_experiment"
RESULTS_DIR = CANDIDATE_DIR / "results"

MANIFEST_PATH = PREPARED_DIR / "preparation_manifest.json"
SPLIT_PATH = DESIGN_DIR / "engine_split.json"
CUTOFF_PATH = DESIGN_DIR / "validation_cutoffs.json"
COVERAGE_PATH = DESIGN_DIR / "operating_condition_coverage.json"
CONFIG_PATH = CANDIDATE_DIR / "candidate_config.json"
CANDIDATE_METRICS_PATH = CANDIDATE_DIR / "results/candidate_metrics.json"
DECISION_PATH = CANDIDATE_DIR / "fd002_model_selection_decision.json"

OUTPUT_DIR = BASE / "final_evaluation"

COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

FEATURE_COLUMNS = COLUMNS[1:]

MODEL_CONFIG = {
    "estimator": "GradientBoostingRegressor",
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 5,
    "loss": "squared_error",
    "random_state": 42
}

EXPECTED_TRAIN_HASH = (
    "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8"
    )


def calculate_metrics(actual, predicted):
    errors = predicted - actual

    with np.errstate(over="raise", invalid="raise"):
        penalties = np.where(
            errors < 0,
            np.exp(-errors / 13.0) - 1.0,
            np.exp(errors / 10.0) - 1.0
        )

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "NASA_score_sum": float(np.sum(penalties)),
        "NASA_score_mean": float(np.mean(penalties))
    }


def verify_hash(path, expected, description):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")

    actual = sha256_file(path)

    if actual != expected:
        raise ValueError(f"{description} SHA-256 mismatch.")

    return actual


def load_and_verify_training_data():
    required = [
        TRAIN_PATH,
        MANIFEST_PATH,
        SPLIT_PATH,
        CUTOFF_PATH,
        COVERAGE_PATH,
        CONFIG_PATH,
        CANDIDATE_METRICS_PATH,
        DECISION_PATH,
        PREPARED_DIR / "training_features.csv",
        PREPARED_DIR / "training_targets.csv",
        PREPARED_DIR / "training_engine_row_counts.csv",
        PREPARED_DIR / "validation_features.csv",
        PREPARED_DIR / "validation_targets.csv",
        RESULTS_DIR / "candidate_predictions.csv",
        RESULTS_DIR / "gradient_boosting.joblib"
    ]

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required evidence files missing:\n" + "\n".join(missing)
        )

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    candidate = json.loads(
        CANDIDATE_METRICS_PATH.read_text(encoding="utf-8")
    )
    decision = json.loads(DECISION_PATH.read_text(encoding="utf-8-sig"))

    train_hash = verify_hash(
        TRAIN_PATH, EXPECTED_TRAIN_HASH, "Raw FD002 training source"
    )

    if manifest["source_sha256"] != train_hash:
        raise ValueError("Preparation manifest source hash mismatch.")

    for path, key in [
        (SPLIT_PATH, "split_artifact_sha256"),
        (CUTOFF_PATH, "cutoff_artifact_sha256"),
        (COVERAGE_PATH, "coverage_artifact_sha256")
    ]:
        verify_hash(path, manifest[key], path.name)

    if manifest["status"] != "DATASETS_PREPARED_NOT_TRAINED":
        raise ValueError("Unexpected preparation manifest status.")

    if manifest["training_engine_count"] != 208:
        raise ValueError("Unexpected prepared training-engine count.")

    if manifest["validation_engine_count"] != 52:
        raise ValueError("Unexpected prepared validation-engine count.")

    if manifest["training_observation_count"] != 43083:
        raise ValueError("Unexpected prepared training-observation count.")

    if manifest["predictor_columns"] != FEATURE_COLUMNS:
        raise ValueError("Prepared predictor list mismatch.")

    if split["status"] != "FROZEN_ENGINE_SPLIT":
        raise ValueError("Frozen engine split status mismatch.")

    train_ids = split["training_engine_ids"]
    validation_ids = split["validation_engine_ids"]

    if len(train_ids) != 208 or len(validation_ids) != 52:
        raise ValueError("Frozen split engine counts are invalid.")

    if set(train_ids) & set(validation_ids):
        raise ValueError("Frozen training and validation engines overlap.")

    if set(train_ids) | set(validation_ids) != set(range(1, 261)):
        raise ValueError("Frozen split does not cover all 260 engines.")

    if config["models"]["gradient_boosting"] != {
        "predictors": "all 25 approved predictors",
        "n_estimators": 150,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_samples_leaf": 5,
        "loss": "squared_error",
        "random_state": 42
    }:
        raise ValueError("Frozen candidate configuration mismatch.")

    if config["evaluation"]["hyperparameter_tuning"] is not False:
        raise ValueError("Unexpected tuning authorization in candidate config.")

    if config["evaluation"]["official_test_access"] is not False:
        raise ValueError("Candidate config does not preserve test protection.")

    if candidate["status"] != "CANDIDATES_EVALUATED":
        raise ValueError("Candidate evaluation status mismatch.")

    if candidate["official_test_accessed"] is not False:
        raise ValueError("Candidate evidence reports official test access.")

    if candidate["hyperparameter_tuning_performed"] is not False:
        raise ValueError("Candidate evidence reports hyperparameter tuning.")

    if candidate["predictor_columns"] != FEATURE_COLUMNS:
        raise ValueError("Candidate predictor list mismatch.")

    if candidate["outputs"]["gradient_boosting.joblib"] != sha256_file(
        RESULTS_DIR / "gradient_boosting.joblib"
    ):
        raise ValueError("Gradient Boosting candidate artifact hash mismatch.")

    if candidate["outputs"]["candidate_predictions.csv"] != sha256_file(
        RESULTS_DIR / "candidate_predictions.csv"
    ):
        raise ValueError("Candidate prediction artifact hash mismatch.")

    for name, metadata in manifest["outputs"].items():
        path = PREPARED_DIR / name
        verify_hash(path, metadata["sha256"], name)

    if decision["status"] != "FINAL_MODEL_SELECTED_TEST_EVALUATION_AUTHORIZED":
        raise ValueError("Final model-selection decision status mismatch.")

    if decision["selected_model"] != "Gradient Boosting":
        raise ValueError("Approved final model is not Gradient Boosting.")

    if decision["official_test_evaluation"] != "AUTHORIZED_ONCE":
        raise ValueError("One-time official test authorization missing.")

    if decision["official_test_accessed_at_decision"] is not False:
        raise ValueError("Decision record reports prior official test access.")

    if decision["hyperparameter_tuning_authorized"] is not False:
        raise ValueError("Unexpected hyperparameter-tuning authorization.")

    if decision["further_test_based_selection_authorized"] is not False:
        raise ValueError("Further test-based selection is not permitted.")

    if decision["configuration"] != {
        "n_estimators": 150,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_samples_leaf": 5,
        "loss": "squared_error",
        "random_state": 42
    }:
        raise ValueError("Decision configuration mismatch.")

    data = pd.read_csv(
        TRAIN_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    if data.shape != (53759, 26):
        raise ValueError("Unexpected raw FD002 training shape.")

    if data.isna().any().any():
        raise ValueError("Raw FD002 training data contains missing values.")

    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Raw FD002 training data contains non-finite values.")

    if data.duplicated(subset=["unit", "cycle"]).any():
        raise ValueError("Duplicate training engine-cycle pairs detected.")

    engine_ids = sorted(data["unit"].astype(int).unique().tolist())

    if engine_ids != list(range(1, 261)):
        raise ValueError("Raw training engine IDs are not exactly 1 through 260.")

    if data.groupby("unit")["cycle"].apply(
        lambda values: values.min() != 1
        or not np.array_equal(
            np.sort(values.to_numpy()),
            np.arange(1, len(values) + 1)
        )
    ).any():
        raise ValueError("Training engine cycles are not continuous from 1.")

    data["RUL"] = (
        data.groupby("unit")["cycle"].transform("max") - data["cycle"]
    )

    X_train = data[FEATURE_COLUMNS].copy()
    y_train = data["RUL"].to_numpy(dtype=float)

    if len(FEATURE_COLUMNS) != 25:
        raise ValueError("Expected exactly 25 predictors.")

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training predictors contain non-finite values.")

    if not np.isfinite(y_train).all() or (y_train < 0).any():
        raise ValueError("Training RUL targets are invalid.")

    return X_train, y_train, train_hash


def preflight():
    required = [TEST_PATH, RUL_PATH]

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required official test files missing:\n" + "\n".join(missing)
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite final evaluation directory: {OUTPUT_DIR}"
        )

    X_train, y_train, train_hash = load_and_verify_training_data()

    print("FD002 final evaluation preflight: PASS")
    print("Training observations:", len(X_train))
    print("Training engines:", X_train.shape[0] and 260)
    print("Predictor count:", len(FEATURE_COLUMNS))
    print("Training RUL range:", int(y_train.min()), "to", int(y_train.max()))
    print("Selected model:", MODEL_CONFIG["estimator"])
    print("Frozen configuration verified: YES")
    print("Preparation, split, cutoff and coverage hashes verified: YES")
    print("Candidate evidence and decision verified: YES")
    print("Training source SHA-256:", train_hash)
    print("Official test and RUL contents read: NO")
    print("Model fitted: NO")
    print("Final evaluation executed: NO")


def execute_final_test():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite final evaluation directory: {OUTPUT_DIR}"
        )

    X_train, y_train, train_hash = load_and_verify_training_data()

    print("Fitting final Gradient Boosting model on all 260 FD002 engines...")

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        loss="squared_error",
        random_state=42
    )

    model.fit(X_train, y_train)
    print("Final model fitted successfully.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    execution_marker = OUTPUT_DIR / "execution_started.json"
    marker = {
        "experiment": "MaintainIQ FD002 final evaluation",
        "status": "OFFICIAL_TEST_ACCESS_LOCKED",
        "model": MODEL_CONFIG["estimator"],
        "model_configuration": MODEL_CONFIG,
        "training_source_sha256": train_hash,
        "official_test_read_started": False,
        "one_time_execution": True
    }
    write_json(execution_marker, marker)

    print("One-time execution lock created.")

    marker["official_test_read_started"] = True
    marker["status"] = "OFFICIAL_TEST_READ_STARTED"
    write_json(execution_marker, marker)

    # Official test observations are first read only after model fitting
    # and durable one-time execution lock creation.
    test = pd.read_csv(
        TEST_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    if test.shape != (33991, 26):
        raise ValueError("Unexpected official FD002 test shape.")

    if test.isna().any().any():
        raise ValueError("Official test data contains missing values.")

    if not np.isfinite(test.to_numpy(dtype=float)).all():
        raise ValueError("Official test data contains non-finite values.")

    if (test["cycle"] <= 0).any():
        raise ValueError("Official test contains non-positive cycle values.")

    if test.duplicated(subset=["unit", "cycle"]).any():
        raise ValueError("Duplicate official test engine-cycle pairs detected.")

    test_ids = sorted(test["unit"].astype(int).unique().tolist())

    if test_ids != list(range(1, 260)):
        raise ValueError("Official test engine IDs are not exactly 1 through 259.")

    if test.groupby("unit")["cycle"].apply(
        lambda values: values.min() != 1
        or not np.array_equal(
            np.sort(values.to_numpy()),
            np.arange(1, len(values) + 1)
        )
    ).any():
        raise ValueError("Official test engine cycles are not continuous from 1.")

    final_rows = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit", as_index=False)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    if len(final_rows) != 259:
        raise ValueError("Expected exactly one final observation per test engine.")

    if final_rows["unit"].astype(int).tolist() != list(range(1, 260)):
        raise ValueError("Final test rows are not aligned to engine IDs 1 through 259.")

    X_test = final_rows[FEATURE_COLUMNS].copy()

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("Official test predictors contain non-finite values.")

    predictions = model.predict(X_test)

    if len(predictions) != 259 or not np.isfinite(predictions).all():
        raise ValueError("Final predictions are invalid.")

    # Official RUL labels are positional and correspond to test engines
    # in ascending unit-ID order.
    actual_rul = pd.read_csv(
        RUL_PATH,
        sep=r"\s+",
        header=None,
        names=["actual_rul"]
    )["actual_rul"].to_numpy(dtype=float)

    if len(actual_rul) != 259:
        raise ValueError("Expected exactly 259 official RUL labels.")

    if not np.isfinite(actual_rul).all() or (actual_rul < 0).any():
        raise ValueError("Official RUL labels are invalid.")

    if final_rows["unit"].astype(int).tolist() != list(range(1, 260)):
        raise ValueError("Cannot establish official RUL label-to-engine alignment.")

    metrics = calculate_metrics(actual_rul, predictions)

    prediction_frame = pd.DataFrame({
        "unit": final_rows["unit"].astype(int),
        "last_observed_cycle": final_rows["cycle"].astype(int),
        "actual_rul": actual_rul,
        "predicted_rul": predictions
    })

    prediction_path = OUTPUT_DIR / "fd002_test_predictions.csv"
    prediction_frame.to_csv(prediction_path, index=False)

    model_path = OUTPUT_DIR / "gradient_boosting_final.joblib"

    # Compression reduces storage without changing the fitted estimator.
    joblib.dump(model, model_path, compress=3)

    metadata = {
        "experiment": "MaintainIQ FD002 final evaluation",
        "status": "FINAL_TEST_EVALUATION_COMPLETED",
        "primary_model": "GradientBoostingRegressor",
        "model_selection": "Gradient Boosting selected for deployment practicality after inconclusive RF-vs-GB paired bootstrap",
        "model_configuration": MODEL_CONFIG,
        "predictor_columns": FEATURE_COLUMNS,
        "training_engine_count": 260,
        "training_observation_count": len(X_train),
        "test_engine_count": 259,
        "test_observation_count": len(test),
        "test_prediction_count": len(predictions),
        "training_target": "Uncapped per-engine maximum cycle minus current cycle",
        "test_row_policy": "One final observed row per engine",
        "official_rul_alignment": (
            "Positional order: RUL row 1 maps to test unit 1, "
            "through RUL row 259 mapping to test unit 259"
        ),
        "training_source_sha256": train_hash,
        "test_source_sha256": sha256_file(TEST_PATH),
        "official_rul_source_sha256": sha256_file(RUL_PATH),
        "metrics": metrics,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__
        },
        "random_state": 42,
        "hyperparameter_tuning_performed": False,
        "official_test_evaluated_once": True,
        "test_results_used_for_model_selection_or_tuning": False,
        "model_compression": "joblib compress=3",
        "prediction_file": prediction_path.name,
        "prediction_file_sha256": sha256_file(prediction_path),
        "model_file": model_path.name,
        "model_file_sha256": sha256_file(model_path),
        "model_file_size_bytes": model_path.stat().st_size
    }

    metadata_path = OUTPUT_DIR / "final_evaluation_metrics.json"
    write_json(metadata_path, metadata)

    marker["status"] = "FINAL_TEST_EVALUATION_COMPLETED"
    marker["official_test_read_started"] = True
    marker["prediction_file_sha256"] = metadata["prediction_file_sha256"]
    marker["model_file_sha256"] = metadata["model_file_sha256"]
    write_json(execution_marker, marker)

    print("\nFinal FD002 evaluation completed.")
    print("Training engines:", 260)
    print("Test engines:", len(predictions))
    print("MAE:", f"{metrics['MAE']:.6f}")
    print("RMSE:", f"{metrics['RMSE']:.6f}")
    print("NASA score sum:", f"{metrics['NASA_score_sum']:.6f}")
    print("NASA score mean:", f"{metrics['NASA_score_mean']:.6f}")
    print("Compressed model size (bytes):", model_path.stat().st_size)
    print("Output directory:", OUTPUT_DIR)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Protected MaintainIQ FD002 final evaluation."
    )

    parser.add_argument(
        "--execute-final-test",
        action="store_true",
        help="Execute the authorized one-time FD002 official test evaluation."
    )

    args = parser.parse_args()

    if args.execute_final_test:
        execute_final_test()
    else:
        preflight()
