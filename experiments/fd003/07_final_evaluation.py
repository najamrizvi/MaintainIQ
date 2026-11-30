from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "fd003"
CONFIG_PATH = ARTIFACTS / "candidate_experiment" / "model_configuration_frozen.json"
PREP_PATH = ARTIFACTS / "prepared" / "preparation_manifest.json"
DECISION_PATH = ROOT / "reports" / "FD003_MODEL_SELECTION_DECISION.md"

TRAIN_PATH = ROOT / "data" / "raw" / "extracted" / "train_FD003.txt"
TEST_PATH = ROOT / "data" / "raw" / "extracted" / "test_FD003.txt"
RUL_PATH = ROOT / "data" / "raw" / "extracted" / "RUL_FD003.txt"

OUTPUT_DIR = ARTIFACTS / "final_evaluation"
PREDICTIONS_PATH = OUTPUT_DIR / "FD003_official_test_predictions.csv"
REPORT_PATH = OUTPUT_DIR / "FD003_FINAL_EVALUATION_REPORT.json"

EXPECTED_FEATURES = [
    "cycle", "setting_1", "setting_2", "sensor_2", "sensor_3",
    "sensor_4", "sensor_6", "sensor_7", "sensor_8", "sensor_9",
    "sensor_10", "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]

RAW_COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nasa_scores(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    residual = predicted - actual
    scores = np.empty_like(residual, dtype=float)
    early = residual < 0
    scores[early] = np.expm1(-residual[early] / 13.0)
    scores[~early] = np.expm1(residual[~early] / 10.0)
    require(np.isfinite(scores).all(), "Non-finite NASA scores.")
    return scores


def load_and_verify_approvals() -> tuple[dict, dict]:
    require(CONFIG_PATH.is_file(), "Frozen model configuration missing.")
    require(PREP_PATH.is_file(), "Preparation manifest missing.")
    require(DECISION_PATH.is_file(), "Approved model-selection report missing.")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    prep = json.loads(PREP_PATH.read_text(encoding="utf-8"))
    decision = DECISION_PATH.read_text(encoding="utf-8")

    require(config["status"] == "FROZEN_MODEL_CONFIGURATION",
            "Model configuration is not frozen.")
    require(config["approval"]["user_approval"] == "Approved",
            "Frozen configuration approval missing.")
    require(config["approval"]["freeze_status"] == "Frozen",
            "Configuration freeze status invalid.")
    require(prep["status"] == "PREPARED_DATASETS",
            "Preparation manifest status invalid.")
    require(config["predictor_count"] == 19,
            "Expected 19 predictors.")
    require(prep["feature_policy"]["predictors"] == EXPECTED_FEATURES,
            "Preparation feature policy mismatch.")

    selected = config["models"]["gradient_boosting"]
    require(selected["predictors"] == EXPECTED_FEATURES,
            "Selected model predictor list mismatch.")
    require(selected["parameters"] == {
        "n_estimators": 150,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_samples_leaf": 5,
        "loss": "squared_error",
        "random_state": 42,
    }, "Selected model parameters differ from the approved configuration.")

    require("Gradient Boosting" in decision and "APPROVED" in decision,
            "Approved Gradient Boosting decision not verified.")
    require("NOT GRANTED" in decision and "NOT PERFORMED" in decision,
            "Official-test restriction missing from decision report.")

    return config, prep


def load_raw_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    require(frame.shape[1] == 26, f"{path.name}: expected 26 columns.")
    frame.columns = RAW_COLUMNS
    require(frame.notna().all().all(), f"{path.name}: missing values found.")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(),
            f"{path.name}: non-finite values found.")
    require((frame["unit"] % 1 == 0).all(), "Non-integer engine IDs.")
    require((frame["cycle"] % 1 == 0).all(), "Non-integer cycle values.")
    require((frame["unit"] >= 1).all(), "Invalid engine ID.")
    require((frame["cycle"] >= 1).all(), "Invalid cycle.")
    require(not frame.duplicated(["unit", "cycle"]).any(),
            f"{path.name}: duplicate engine-cycle rows.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MaintainIQ FD003 one-time official test evaluation."
    )
    parser.add_argument(
        "--authorize-final-evaluation",
        action="store_true",
        help="Explicitly authorize official FD003 test evaluation.",
    )
    args = parser.parse_args()

    config, prep = load_and_verify_approvals()

    for path in (TRAIN_PATH, TEST_PATH, RUL_PATH):
        require(path.is_file(), f"Required source file missing: {path.name}")

    require(sha256(TRAIN_PATH).lower() == prep["source_sha256"].lower(),
            "Raw training source SHA-256 mismatch.")

    require(not OUTPUT_DIR.exists() or not any(OUTPUT_DIR.iterdir()),
            "Final-evaluation directory is not empty; refusing to overwrite.")
    require(not PREDICTIONS_PATH.exists() and not REPORT_PATH.exists(),
            "A final output file already exists; refusing to overwrite.")

    if not args.authorize_final_evaluation:
        print("FD003 FINAL-EVALUATION PREFLIGHT: PASSED")
        print("Frozen configuration: VERIFIED")
        print("Approved model-selection decision: VERIFIED")
        print("Training source SHA-256: VERIFIED")
        print("Official test input: EXISTS; NOT READ")
        print("Official RUL labels: EXISTS; NOT READ")
        print("Final output directory: EMPTY")
        print("Model fitting: NOT PERFORMED")
        print("Official predictions: NOT GENERATED")
        print("Official test evaluation: NOT PERFORMED")
        print("Authorization for this run: NOT GRANTED")
        print("A separate explicit authorization is required.")
        return

    # The following section is unreachable without the explicit CLI flag.
    train = load_raw_dataset(TRAIN_PATH)
    test = load_raw_dataset(TEST_PATH)

    require(len(train) == 24720 and train["unit"].nunique() == 100,
            "Training dataset dimensions do not match FD003 audit.")
    require(len(test) == 16596 and test["unit"].nunique() == 100,
            "Official test dataset dimensions do not match FD003 audit.")
    require(set(train["unit"].unique()) == set(range(1, 101)),
            "Unexpected training engine IDs.")
    require(set(test["unit"].unique()) == set(range(1, 101)),
            "Unexpected test engine IDs.")

    for name, frame in (("training", train), ("test", test)):
        for unit, group in frame.groupby("unit"):
            cycles = np.sort(group["cycle"].to_numpy(dtype=int))
            require(np.array_equal(cycles, np.arange(1, len(cycles) + 1)),
                    f"{name}: non-contiguous cycles for engine {unit}.")

    rul_values = np.loadtxt(RUL_PATH, dtype=float)
    rul_values = np.asarray(rul_values).reshape(-1)
    require(rul_values.shape == (100,), "Expected exactly 100 official RUL labels.")
    require(np.isfinite(rul_values).all(), "Non-finite official RUL labels.")
    require((rul_values >= 0).all(), "Negative official RUL label.")

    train = train.copy()
    final_cycles = train.groupby("unit")["cycle"].transform("max")
    train["rul"] = final_cycles - train["cycle"]

    test_last = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit", as_index=False)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    require(len(test_last) == 100 and test_last["unit"].is_unique,
            "Expected exactly one final-cycle row per test engine.")
    require(np.array_equal(test_last["unit"].to_numpy(), np.arange(1, 101)),
            "Test engine order/coverage mismatch.")

    X_train = train[EXPECTED_FEATURES]
    y_train = train["rul"].to_numpy(dtype=float)
    X_test = test_last[EXPECTED_FEATURES]
    y_test = rul_values

    require(np.isfinite(X_train.to_numpy()).all(), "Non-finite training predictors.")
    require(np.isfinite(X_test.to_numpy()).all(), "Non-finite test predictors.")
    require((y_train >= 0).all(), "Negative derived training RUL.")

    model = GradientBoostingRegressor(
        **config["models"]["gradient_boosting"]["parameters"]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    require(predictions.shape == (100,), "Expected 100 official predictions.")
    require(np.isfinite(predictions).all(), "Non-finite official predictions.")

    errors = predictions - y_test
    nasa = nasa_scores(y_test, predictions)

    metrics = {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "nasa_score_sum": float(np.sum(nasa)),
        "nasa_score_mean": float(np.mean(nasa)),
    }

    prediction_frame = pd.DataFrame({
        "unit": test_last["unit"].to_numpy(dtype=int),
        "final_cycle": test_last["cycle"].to_numpy(dtype=int),
        "actual_rul": y_test,
        "predicted_rul": predictions,
        "absolute_error": np.abs(errors),
        "nasa_score": nasa,
    })

    output_report = {
        "experiment": "MaintainIQ FD003",
        "status": "OFFICIAL_TEST_EVALUATION_COMPLETED",
        "selected_model": "GradientBoostingRegressor",
        "model_parameters": config["models"]["gradient_boosting"]["parameters"],
        "predictors": EXPECTED_FEATURES,
        "training_rows": int(len(train)),
        "training_engines": int(train["unit"].nunique()),
        "test_input_rows": int(len(test)),
        "test_engines": int(len(test_last)),
        "prediction_unit": "Final observed cycle per test engine",
        "metrics": metrics,
        "official_test_evaluation": "COMPLETED_ONCE",
        "source_sha256": {
            "training": sha256(TRAIN_PATH),
            "test_input": sha256(TEST_PATH),
            "official_rul": sha256(RUL_PATH),
        },
        "software_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "model_artifact_saved": False,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_PATH.open("x", encoding="utf-8", newline="") as handle:
        prediction_frame.to_csv(handle, index=False)
    with REPORT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(output_report, handle, indent=2)
        handle.write("\n")

    print("FD003 OFFICIAL TEST EVALUATION COMPLETED")
    print("Selected model: Gradient Boosting")
    print("Training engines:", len(train["unit"].unique()))
    print("Test engines evaluated:", len(test_last))
    print("Metrics:", json.dumps(metrics, indent=2))
    print("Predictions:", PREDICTIONS_PATH)
    print("Report:", REPORT_PATH)
    print("Model artifact saved: NO")


if __name__ == "__main__":
    main()
