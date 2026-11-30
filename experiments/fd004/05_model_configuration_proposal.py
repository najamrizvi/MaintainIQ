from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PREPARED_DIR = ROOT / "artifacts" / "fd004" / "prepared"
EXPERIMENT_DIR = ROOT / "artifacts" / "fd004" / "candidate_experiment"

TRAIN_PATH = PREPARED_DIR / "train_observations.csv.gz"
VALIDATION_PATH = PREPARED_DIR / "validation_cutoff.csv.gz"
MANIFEST_PATH = PREPARED_DIR / "preparation_manifest.json"
OUTPUT_PATH = EXPERIMENT_DIR / "model_configuration_proposal.json"
TEMP_OUTPUT_PATH = EXPERIMENT_DIR / ".model_configuration_proposal.tmp.json"

EXPECTED_FEATURES = [
    "cycle", "setting_1", "setting_2", "setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]

EXPECTED_TRAIN_ROWS = 48731
EXPECTED_TRAIN_ENGINES = 199
EXPECTED_VALIDATION_ROWS = 50
EXPECTED_VALIDATION_ENGINES = 50

CONFIGURATIONS = [
    {
        "name": "median_baseline",
        "model_type": "constant_median_predictor",
        "predictors": [],
        "predictor_count": 0,
        "parameters": {
            "strategy": "median",
        },
    },
    {
        "name": "cycle_only_baseline",
        "model_type": "sklearn.pipeline.Pipeline",
        "predictors": ["cycle"],
        "predictor_count": 1,
        "parameters": {
            "scaler": "StandardScaler",
            "regressor": "LinearRegression",
            "fit_intercept": True,
        },
    },
    {
        "name": "linear_regression",
        "model_type": "sklearn.pipeline.Pipeline",
        "predictors": EXPECTED_FEATURES,
        "predictor_count": 25,
        "parameters": {
            "scaler": "StandardScaler",
            "regressor": "LinearRegression",
            "fit_intercept": True,
        },
    },
    {
        "name": "random_forest",
        "model_type": "sklearn.ensemble.RandomForestRegressor",
        "predictors": EXPECTED_FEATURES,
        "predictor_count": 25,
        "parameters": {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": 0.8,
            "random_state": 42,
            "n_jobs": 1,
        },
    },
    {
        "name": "gradient_boosting",
        "model_type": "sklearn.ensemble.GradientBoostingRegressor",
        "predictors": EXPECTED_FEATURES,
        "predictor_count": 25,
        "parameters": {
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "loss": "squared_error",
            "random_state": 42,
        },
    },
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for path in (TRAIN_PATH, VALIDATION_PATH, MANIFEST_PATH):
        require(path.is_file(), f"Required prepared artifact missing: {path}")

    require(not OUTPUT_PATH.exists(),
            f"Refusing to overwrite existing proposal: {OUTPUT_PATH}")
    require(not TEMP_OUTPUT_PATH.exists(),
            f"Refusing to overwrite temporary proposal: {TEMP_OUTPUT_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    require(manifest.get("status") == "PREPARED_DATASETS_VERIFIED",
            "Prepared dataset manifest status is invalid.")
    require(manifest.get("authorization", {}).get("training_authorized") is False,
            "Training authorization must remain false.")
    require(manifest.get("authorization", {}).get("official_test_accessed") is False,
            "Official test must remain unaccessed.")
    require(manifest.get("predictors") == EXPECTED_FEATURES,
            "Manifest predictor list differs from approved specification.")
    require(manifest.get("predictor_count") == 25,
            "Manifest predictor count mismatch.")

    train_hash = sha256(TRAIN_PATH)
    validation_hash = sha256(VALIDATION_PATH)

    require(train_hash == manifest["training_dataset"]["sha256"],
            "Training dataset hash differs from preparation manifest.")
    require(validation_hash == manifest["validation_dataset"]["sha256"],
            "Validation dataset hash differs from preparation manifest.")

    train = pd.read_csv(TRAIN_PATH, compression="gzip")
    validation = pd.read_csv(VALIDATION_PATH, compression="gzip")

    expected_columns = ["unit", *EXPECTED_FEATURES, "rul"]

    require(train.shape == (EXPECTED_TRAIN_ROWS, 27),
            "Prepared training dataset shape mismatch.")
    require(validation.shape == (EXPECTED_VALIDATION_ROWS, 27),
            "Prepared validation dataset shape mismatch.")
    require(train.columns.tolist() == expected_columns,
            "Prepared training columns mismatch.")
    require(validation.columns.tolist() == expected_columns,
            "Prepared validation columns mismatch.")
    require(train["unit"].nunique() == EXPECTED_TRAIN_ENGINES,
            "Prepared training engine count mismatch.")
    require(validation["unit"].nunique() == EXPECTED_VALIDATION_ENGINES,
            "Prepared validation engine count mismatch.")
    require(set(train["unit"]).isdisjoint(set(validation["unit"])),
            "Training/validation engine overlap detected.")

    require(len(CONFIGURATIONS) == 5,
            "Unexpected candidate configuration count.")
    require(len({item["name"] for item in CONFIGURATIONS}) == 5,
            "Duplicate candidate names.")

    for config in CONFIGURATIONS:
        require(config["predictor_count"] == len(config["predictors"]),
                f"Predictor count mismatch: {config['name']}")
        if config["name"] in ("linear_regression", "random_forest",
                              "gradient_boosting"):
            require(config["predictors"] == EXPECTED_FEATURES,
                    f"Full predictor list mismatch: {config['name']}")

    payload = {
        "experiment": "MaintainIQ FD004",
        "status": "MODEL_CONFIGURATIONS_PROPOSED_PENDING_TRAINING_PREFLIGHT",
        "specification_status": "APPROVED",
        "prepared_data_status": "INDEPENDENTLY_VERIFIED",
        "prepared_training_dataset": {
            "file": str(TRAIN_PATH.relative_to(ROOT)),
            "rows": EXPECTED_TRAIN_ROWS,
            "engines": EXPECTED_TRAIN_ENGINES,
            "sha256": train_hash,
        },
        "prepared_validation_dataset": {
            "file": str(VALIDATION_PATH.relative_to(ROOT)),
            "rows": EXPECTED_VALIDATION_ROWS,
            "engines": EXPECTED_VALIDATION_ENGINES,
            "sha256": validation_hash,
        },
        "predictor_count": 25,
        "predictors": EXPECTED_FEATURES,
        "candidate_count": len(CONFIGURATIONS),
        "candidates": CONFIGURATIONS,
        "evaluation_metrics": [
            "mae",
            "rmse",
            "nasa_score_sum",
            "nasa_score_mean",
        ],
        "nasa_score_definition": {
            "error": "prediction_minus_actual",
            "underprediction": "exp(-error / 13) - 1 when error < 0",
            "overprediction": "exp(error / 10) - 1 when error >= 0",
            "optimization_direction": "lower is better",
        },
        "paired_bootstrap": {
            "replications": 5000,
            "random_seed": 42,
            "sampling_unit": "validation_engine",
            "sample_size": EXPECTED_VALIDATION_ENGINES,
            "confidence_interval": "95% percentile",
            "same_resampled_engine_indices_for_each_model_pair": True,
            "execution_authorized": False,
        },
        "selection_policy": {
            "validation_comparison_required": True,
            "paired_bootstrap_interpretation_required": True,
            "user_approval_required_before_model_selection": True,
        },
        "authorization": {
            "specification_approved": True,
            "implementation_and_preparation_authorized": True,
            "configuration_proposal_authorized": True,
            "training_authorized": False,
            "bootstrap_authorized": False,
            "official_test_accessed": False,
        },
        "integrity_checks": {
            "preparation_manifest": "PASS",
            "training_dataset_sha256": "PASS",
            "validation_dataset_sha256": "PASS",
            "training_dataset_dimensions": "PASS",
            "validation_dataset_dimensions": "PASS",
            "predictor_policy": "PASS",
            "engine_partition_disjoint": "PASS",
            "five_frozen_candidates": "PASS",
        },
    }

    with TEMP_OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")

    saved = json.loads(TEMP_OUTPUT_PATH.read_text(encoding="utf-8"))
    require(saved == payload, "Proposal JSON round-trip verification failed.")

    require(not OUTPUT_PATH.exists(),
            "Final proposal destination appeared before publication.")
    TEMP_OUTPUT_PATH.rename(OUTPUT_PATH)

    final_payload = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    require(final_payload == payload,
            "Published proposal verification failed.")

    print("FD004 MODEL CONFIGURATION PROPOSAL COMPLETED")
    print("Prepared training rows:", EXPECTED_TRAIN_ROWS)
    print("Prepared validation rows:", EXPECTED_VALIDATION_ROWS)
    print("Predictors:", len(EXPECTED_FEATURES))
    print("Candidate configurations:", len(CONFIGURATIONS))
    for item in CONFIGURATIONS:
        print(" -", item["name"])
    print("Preparation manifest and dataset hashes: VERIFIED")
    print("Training performed: NO")
    print("Prediction performed: NO")
    print("Bootstrap performed: NO")
    print("Official test accessed: NO")
    print("Training authorized: NO")
    print("Proposal:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
