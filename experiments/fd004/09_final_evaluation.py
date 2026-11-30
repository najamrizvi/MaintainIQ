
import argparse
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path("data/raw/extracted")
OUTPUT = Path("artifacts/fd004/final_evaluation")

TRAIN_FILE = ROOT / "train_FD004.txt"
TEST_FILE = ROOT / "test_FD004.txt"
RUL_FILE = ROOT / "RUL_FD004.txt"

EXPECTED_HASHES = {
    "training": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
    "test": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "rul": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
}

PREDICTORS = (
    ["cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

COLUMNS = ["unit"] + PREDICTORS
EXPECTED_TRAIN_ROWS = 61249
EXPECTED_TRAIN_ENGINES = 249
EXPECTED_TEST_ROWS = 41214
EXPECTED_TEST_ENGINES = 248

MODEL_CONFIG = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "max_features": 0.8,
    "random_state": 42,
    "n_jobs": 1,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nasa_scores(actual, predicted):
    error = predicted - actual
    exponent = np.where(error < 0, -error / 13.0, error / 10.0)
    if not np.isfinite(exponent).all() or np.max(exponent) >= 700:
        raise ValueError("NASA score exponent invalid or too large.")
    return np.expm1(exponent)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final-evaluation-approved",
        action="store_true",
        help="Required explicit final-evaluation authorization gate.",
    )
    args = parser.parse_args()

    if not args.final_evaluation_approved:
        raise RuntimeError(
            "Final evaluation blocked: explicit "
            "--final-evaluation-approved flag is required."
        )

    print("FD004 final evaluation input verification: START")

    for path in (TRAIN_FILE, TEST_FILE, RUL_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    actual_hashes = {
        "training": sha256(TRAIN_FILE),
        "test": sha256(TEST_FILE),
        "rul": sha256(RUL_FILE),
    }

    for name, expected in EXPECTED_HASHES.items():
        if actual_hashes[name] != expected:
            raise ValueError(f"{name} source SHA-256 mismatch.")

    print("Source SHA-256 verification: PASS")

    train = pd.read_csv(TRAIN_FILE, sep=r"\s+", header=None)
    test = pd.read_csv(TEST_FILE, sep=r"\s+", header=None)
    rul_frame = pd.read_csv(RUL_FILE, sep=r"\s+", header=None)

    if train.shape != (EXPECTED_TRAIN_ROWS, 26):
        raise ValueError(f"Unexpected training shape: {train.shape}")
    if test.shape != (EXPECTED_TEST_ROWS, 26):
        raise ValueError(f"Unexpected test shape: {test.shape}")
    if rul_frame.shape != (EXPECTED_TEST_ENGINES, 1):
        raise ValueError(f"Unexpected RUL shape: {rul_frame.shape}")

    train.columns = COLUMNS
    test.columns = COLUMNS

    for frame, expected_engines, label in (
        (train, EXPECTED_TRAIN_ENGINES, "training"),
        (test, EXPECTED_TEST_ENGINES, "test"),
    ):
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {label} source values.")
        frame["unit"] = frame["unit"].astype(int)
        frame["cycle"] = frame["cycle"].astype(int)

        ids = sorted(frame["unit"].unique().tolist())
        if ids != list(range(1, expected_engines + 1)):
            raise ValueError(f"Unexpected {label} engine IDs.")

        if frame.duplicated(["unit", "cycle"]).any():
            raise ValueError(f"Duplicate {label} engine-cycle rows.")

        for unit, group in frame.groupby("unit", sort=True):
            cycles = group["cycle"].to_numpy()
            if cycles[0] != 1 or not np.all(np.diff(cycles) == 1):
                raise ValueError(
                    f"{label} engine {unit}: invalid cycle sequence."
                )

    rul = rul_frame.iloc[:, 0].to_numpy(dtype=float)
    if not np.isfinite(rul).all() or (rul < 0).any():
        raise ValueError("Official RUL values invalid.")

    if len(rul) != EXPECTED_TEST_ENGINES:
        raise ValueError("Official RUL count mismatch.")

    # Training target: cycles remaining until each training engine's
    # observed terminal cycle.
    terminal_cycles = train.groupby("unit")["cycle"].max()
    train_target = (
        terminal_cycles.reindex(train["unit"]).to_numpy(dtype=float)
        - train["cycle"].to_numpy(dtype=float)
    )

    if not np.isfinite(train_target).all() or (train_target < 0).any():
        raise ValueError("Invalid derived training RUL.")

    # One final observed row per official test engine, ordered by unit.
    final_rows = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit", sort=True)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    expected_ids = list(range(1, EXPECTED_TEST_ENGINES + 1))
    if final_rows["unit"].tolist() != expected_ids:
        raise ValueError("Final test engine ordering/alignment failed.")

    if len(final_rows) != EXPECTED_TEST_ENGINES:
        raise ValueError("Unexpected number of final test rows.")

    if len(PREDICTORS) != 25:
        raise ValueError("Frozen predictor count mismatch.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions_path = OUTPUT / "fd004_final_test_predictions.csv"
    metrics_path = OUTPUT / "fd004_final_test_metrics.json"

    if predictions_path.exists() or metrics_path.exists():
        raise FileExistsError(
            "Final evaluation outputs already exist; refusing to overwrite."
        )

    free_bytes = shutil.disk_usage(Path.cwd()).free
    if free_bytes < 2 * 1024**3:
        raise RuntimeError("Less than 2 GB free; final evaluation blocked.")

    print("FD004 final evaluation input verification: PASS")
    print("Training rows:", len(train))
    print("Training engines:", train["unit"].nunique())
    print("Training predictors:", len(PREDICTORS))
    print("Official test engines:", len(final_rows))
    print("Official RUL values:", len(rul))
    print("Storage check: PASS")
    print("\nFitting frozen Random Forest on all training engines...")

    model = RandomForestRegressor(**MODEL_CONFIG)
    model.fit(train[PREDICTORS], train_target)

    print("Training completed.")
    print("Generating one prediction per official test engine...")

    predicted = model.predict(final_rows[PREDICTORS])
    if len(predicted) != EXPECTED_TEST_ENGINES:
        raise ValueError("Unexpected prediction count.")
    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite predictions.")

    # Official test RUL is used only now, for the one-time evaluation.
    scores = nasa_scores(rul, predicted)
    metrics = {
        "mae": float(mean_absolute_error(rul, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(rul, predicted))),
        "nasa_score_sum": float(scores.sum()),
        "nasa_score_mean": float(scores.mean()),
    }

    prediction_frame = pd.DataFrame({
        "unit": final_rows["unit"].to_numpy(dtype=int),
        "final_observed_cycle": final_rows["cycle"].to_numpy(dtype=int),
        "actual_rul": rul,
        "predicted_rul": predicted,
        "error_prediction_minus_actual": predicted - rul,
        "nasa_score": scores,
    })

    payload = {
        "experiment": "MaintainIQ FD004",
        "status": "OFFICIAL_TEST_EVALUATION_COMPLETED",
        "authorization_source": "Explicit user approval in conversation",
        "selected_model": "RandomForestRegressor",
        "model_configuration": MODEL_CONFIG,
        "training_rows": int(len(train)),
        "training_engines": int(train["unit"].nunique()),
        "predictor_count": len(PREDICTORS),
        "official_test_engines": int(len(final_rows)),
        "official_rul_values": int(len(rul)),
        "source_sha256": actual_hashes,
        "metrics": metrics,
        "official_test_accessed": True,
        "official_test_evaluation_performed": True,
        "model_selection_changed": False,
        "model_artifact_saved": False,
    }

    # Save predictions first, then the metrics record.
    prediction_frame.to_csv(predictions_path, index=False)
    metrics_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nFD004 FINAL OFFICIAL TEST EVALUATION COMPLETED")
    for key, value in metrics.items():
        print(f"{key}: {value:.9f}")

    print("\nPredictions:", predictions_path.resolve())
    print("Metrics:", metrics_path.resolve())
    print("Training engines used:", len(train["unit"].unique()))
    print("Official test engines evaluated:", len(predicted))
    print("Model artifacts saved: NO")
    print("Model selection changed: NO")


if __name__ == "__main__":
    main()
