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

TRAIN_PATH = ROOT / "data/raw/extracted/train_FD001.txt"
TEST_PATH = ROOT / "data/raw/extracted/test_FD001.txt"
RUL_PATH = ROOT / "data/raw/extracted/RUL_FD001.txt"

MANIFEST_PATH = ROOT / "artifacts/fd001/split_manifest.json"
PREPARATION_PATH = ROOT / "artifacts/fd001/prepared/preparation_metadata.json"
CANDIDATE_PATH = ROOT / "artifacts/fd001/candidate_results/candidate_metrics.json"
DECISION_PATH = ROOT / "reports/FD001_MODEL_SELECTION_DECISION.md"

OUTPUT_DIR = ROOT / "artifacts/fd001/final_evaluation"

COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

EXCLUDED_SENSORS = [
    "sensor_1", "sensor_5", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19"
]

FEATURE_COLUMNS = [
    "cycle",
    "setting_1", "setting_2", "setting_3",
] + [
    f"sensor_{i}" for i in range(1, 22)
    if f"sensor_{i}" not in EXCLUDED_SENSORS
]

MODEL_CONFIG = {
    "estimator": "GradientBoostingRegressor",
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 5,
    "loss": "squared_error",
    "random_state": 42
}


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate_metrics(actual, predicted):
    errors = predicted - actual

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


def load_training_data():
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    preparation = json.loads(
        PREPARATION_PATH.read_text(encoding="utf-8")
    )

    candidates = json.loads(
        CANDIDATE_PATH.read_text(encoding="utf-8")
    )

    decision = DECISION_PATH.read_text(encoding="utf-8")

    source_hash = sha256_file(TRAIN_PATH)

    if source_hash != manifest["source_sha256"]:
        raise ValueError("Training source hash differs from verified manifest.")

    if preparation["source_sha256"] != source_hash:
        raise ValueError("Training source hash differs from preparation metadata.")

    if preparation["official_test_data_accessed"] is not False:
        raise ValueError("Preparation metadata does not preserve test-set protection.")

    if candidates["official_test_data_accessed"] is not False:
        raise ValueError("Candidate metadata does not preserve test-set protection.")

    if candidates["hyperparameter_tuning_performed"] is not False:
        raise ValueError("Unexpected tuning status in candidate metadata.")

    if candidates["models"]["gradient_boosting"]["configuration"] != MODEL_CONFIG:
        raise ValueError("Frozen Gradient Boosting configuration mismatch.")

    if candidates["predictor_columns"] != FEATURE_COLUMNS:
        raise ValueError("Frozen predictor list differs from candidate metadata.")

    if "Gradient Boosting" not in decision:
        raise ValueError("Approved model-selection decision not found.")

    if "Random Forest" not in decision:
        raise ValueError("Documented alternative not found in decision record.")

    data = pd.read_csv(
        TRAIN_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    if data.isna().any().any():
        raise ValueError("Training data contains missing values.")

    if data["unit"].nunique() != 100:
        raise ValueError("Expected exactly 100 training engines.")

    if sorted(data["unit"].unique().tolist()) != list(range(1, 101)):
        raise ValueError("Training engine IDs are not exactly 1 through 100.")

    if len(data) != 20631:
        raise ValueError("Unexpected full FD001 training row count.")

    data["RUL"] = (
        data.groupby("unit")["cycle"].transform("max")
        - data["cycle"]
    )

    X = data[FEATURE_COLUMNS].copy()
    y = data["RUL"].to_numpy(dtype=float)

    if len(FEATURE_COLUMNS) != 19:
        raise ValueError("Expected exactly 19 predictors.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training predictors contain non-finite values.")

    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Training targets are invalid.")

    return X, y, source_hash


def preflight():
    required_files = [
        TRAIN_PATH,
        TEST_PATH,
        RUL_PATH,
        MANIFEST_PATH,
        PREPARATION_PATH,
        CANDIDATE_PATH,
        DECISION_PATH
    ]

    missing = [str(p) for p in required_files if not p.is_file()]

    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n" + "\n".join(missing)
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    X, y, source_hash = load_training_data()

    print("FD001 final evaluation preflight: PASS")
    print("Training rows:", len(X))
    print("Training engines:", 100)
    print("Predictor count:", len(FEATURE_COLUMNS))
    print("Training RUL range:", int(y.min()), "to", int(y.max()))
    print("Selected model:", MODEL_CONFIG["estimator"])
    print("Configuration matches approved candidate: YES")
    print("Feature policy matches approved candidate: YES")
    print("Training source SHA-256:", source_hash)
    print("Official test and RUL file contents read: NO")
    print("Model fitted: NO")
    print("Final evaluation executed: NO")


def execute_final_test():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_DIR}"
        )

    # Validate and load the complete training partition first.
    X_train, y_train, train_hash = load_training_data()

    print("Training final Gradient Boosting model on all 100 engines...")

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

    # Create a durable one-time execution lock before reading official test data.
    # Any failure after this point requires manual review before another attempt.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    execution_marker = OUTPUT_DIR / "execution_started.json"
    execution_marker.write_text(
        json.dumps({
            "status": "OFFICIAL_TEST_ACCESS_STARTED",
            "model": MODEL_CONFIG["estimator"],
            "random_state": MODEL_CONFIG["random_state"],
            "training_source_sha256": train_hash,
            "official_test_read_started": False
        }, indent=2),
        encoding="utf-8"
    )

    print("One-time execution lock created.")
    print("Only now will official test data be read.")

    # Official test data is read only after the final model is fitted and locked.
    test = pd.read_csv(
        TEST_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    if len(test) != 13096:
        raise ValueError("Unexpected official FD001 test row count.")

    if test.isna().any().any():
        raise ValueError("Official test data contains missing values.")

    if (test["cycle"] <= 0).any():
        raise ValueError("Official test contains non-positive cycle values.")

    if test.duplicated(subset=["unit", "cycle"]).any():
        raise ValueError("Official test contains duplicate engine-cycle pairs.")

    if test["unit"].nunique() != 100:
        raise ValueError("Expected exactly 100 official test engines.")

    if sorted(test["unit"].unique().tolist()) != list(range(1, 101)):
        raise ValueError("Official test engine IDs are not exactly 1 through 100.")

    final_rows = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit", as_index=False)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    if len(final_rows) != 100:
        raise ValueError("Expected exactly one final observation per test engine.")

    if final_rows["unit"].astype(int).tolist() != list(range(1, 101)):
        raise ValueError("Final test rows are not aligned to engine IDs 1 through 100.")

    X_test = final_rows[FEATURE_COLUMNS].copy()

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("Official test predictors contain non-finite values.")

    predictions = model.predict(X_test)

    if len(predictions) != 100 or not np.isfinite(predictions).all():
        raise ValueError("Final predictions are invalid.")

    # Read the official RUL labels once, after predictions are generated.
    actual_rul = pd.read_csv(
        RUL_PATH,
        sep=r"\s+",
        header=None,
        names=["actual_rul"]
    )["actual_rul"].to_numpy(dtype=float)

    if len(actual_rul) != 100:
        raise ValueError("Expected exactly 100 official RUL labels.")

    # NASA FD001 RUL labels are positional: row 1 corresponds to test unit 1,
    # row 2 to test unit 2, and so on through unit 100.
    if final_rows["unit"].astype(int).tolist() != list(range(1, 101)):
        raise ValueError("Cannot establish official RUL label-to-engine alignment.")

    if not np.isfinite(actual_rul).all() or (actual_rul < 0).any():
        raise ValueError("Official RUL labels are invalid.")

    metrics = calculate_metrics(actual_rul, predictions)

    prediction_frame = pd.DataFrame({
        "unit": final_rows["unit"].astype(int),
        "last_observed_cycle": final_rows["cycle"].astype(int),
        "actual_rul": actual_rul,
        "predicted_rul": predictions
    })

    prediction_path = OUTPUT_DIR / "fd001_test_predictions.csv"
    prediction_frame.to_csv(prediction_path, index=False)

    model_path = OUTPUT_DIR / "gradient_boosting_final.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "experiment": "MaintainIQ FD001 final evaluation",
        "status": "FINAL_TEST_EVALUATION_COMPLETED",
        "primary_model": "GradientBoostingRegressor",
        "alternative_model": "Random Forest",
        "selection_comparison": "INCONCLUSIVE",
        "selection_policy": "Gradient Boosting preselected using validation evidence and explicit approval",
        "model_configuration": MODEL_CONFIG,
        "predictor_columns": FEATURE_COLUMNS,
        "training_engine_count": 100,
        "training_observation_count": len(X_train),
        "test_engine_count": 100,
        "test_observation_count": len(test),
        "test_prediction_count": len(predictions),
        "official_rul_alignment": (
            "Positional order: RUL row 1 maps to test unit 1, "
            "through RUL row 100 mapping to test unit 100"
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
        "prediction_file": prediction_path.name,
        "prediction_file_sha256": sha256_file(prediction_path),
        "model_file": model_path.name,
        "model_file_sha256": sha256_file(model_path)
    }

    metadata_path = OUTPUT_DIR / "final_evaluation_metrics.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nFinal FD001 evaluation completed.")
    print("Predictions:", len(predictions))
    print("MAE:", f"{metrics['MAE']:.6f}")
    print("RMSE:", f"{metrics['RMSE']:.6f}")
    print("NASA score sum:", f"{metrics['NASA_score_sum']:.6f}")
    print("NASA score mean:", f"{metrics['NASA_score_mean']:.6f}")
    print("Output directory:", OUTPUT_DIR)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Protected MaintainIQ FD001 final evaluation."
    )

    parser.add_argument(
        "--execute-final-test",
        action="store_true",
        help="Explicitly authorize the one-time official test evaluation."
    )

    args = parser.parse_args()

    if args.execute_final_test:
        execute_final_test()
    else:
        preflight()
