from pathlib import Path
import hashlib
import json
import shutil
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts" / "fd004"

SPLIT_PATH = BASE / "validation_design" / "engine_split.json"
CUTOFF_PATH = BASE / "validation_design" / "validation_cutoffs.json"
DIAGNOSTICS_PATH = BASE / "validation_design" / "coverage_diagnostics.json"
MANIFEST_PATH = BASE / "prepared" / "preparation_manifest.json"
PROPOSAL_PATH = BASE / "candidate_experiment" / "model_configuration_proposal.json"

RESULTS_DIR = BASE / "candidate_experiment" / "results"

EXPECTED_SOURCE_SHA256 = (
    "27ef6160b6a1dcb2613a88de9c239f763b223f02"
    "cdc41dc5cdedc5dc189b6218"
)

EXPECTED_FEATURES = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

EXPECTED_COLUMNS = ["unit"] + EXPECTED_FEATURES + ["rul"]

EXPECTED_CANDIDATES = [
    "median_baseline",
    "cycle_only_baseline",
    "linear_regression",
    "random_forest",
    "gradient_boosting",
]

checks = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def record(name, condition):
    checks[name] = "PASS" if condition else "FAIL"


def read_json(path):
    require(path.is_file(), f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_integrity_passes(payload, label):
    integrity = payload.get("integrity_checks", {})
    require(isinstance(integrity, dict), f"{label}: invalid integrity checks")
    require(bool(integrity), f"{label}: integrity checks are empty")
    failed = {
        key: value for key, value in integrity.items()
        if value != "PASS" and value != "RECORDED"
    }
    require(not failed, f"{label}: failed integrity checks: {failed}")


def main():
    print("=== MAINTAINIQ FD004 READ-ONLY TRAINING PREFLIGHT ===")

    split = read_json(SPLIT_PATH)
    cutoffs = read_json(CUTOFF_PATH)
    diagnostics = read_json(DIAGNOSTICS_PATH)
    manifest = read_json(MANIFEST_PATH)
    proposal = read_json(PROPOSAL_PATH)

    record("Frozen engine split status",
           split.get("status") == "FROZEN_ENGINE_SPLIT")
    record("Frozen validation cutoff status",
           cutoffs.get("status") == "FROZEN_VALIDATION_CUTOFFS")
    record("Coverage diagnostics status",
           diagnostics.get("status") == "COVERAGE_DIAGNOSTICS_COMPLETED")
    record("Preparation manifest status",
           manifest.get("status") == "PREPARED_DATASETS_VERIFIED")
    record("Configuration proposal status",
           proposal.get("status") ==
           "MODEL_CONFIGURATIONS_PROPOSED_PENDING_TRAINING_PREFLIGHT")

    require(all(value == "PASS" for value in checks.values()),
            "One or more artifact status checks failed.")

    source_path = ROOT / manifest["source_file"]
    require(source_path.is_file(), "Approved FD004 training source is missing.")
    source_hash = sha256_file(source_path)

    record("Training source SHA-256",
           source_hash == EXPECTED_SOURCE_SHA256 ==
           manifest.get("source_sha256"))

    require(split.get("source_sha256") == source_hash,
            "Split source hash does not match training source.")
    require(cutoffs.get("source_sha256") == source_hash,
            "Cutoff source hash does not match training source.")
    require(diagnostics.get("source_sha256") == source_hash,
            "Diagnostics source hash does not match training source.")

    check_integrity_passes(split, "Engine split")
    check_integrity_passes(cutoffs, "Validation cutoffs")
    check_integrity_passes(diagnostics, "Coverage diagnostics")
    check_integrity_passes(manifest, "Preparation manifest")

    record("Split integrity checks", True)
    record("Cutoff integrity checks", True)
    record("Coverage diagnostic integrity checks", True)
    record("Preparation integrity checks", True)

    train_ids = split.get("training_engine_ids", [])
    validation_ids = split.get("validation_engine_ids", [])

    require(len(train_ids) == 199, "Unexpected training engine count.")
    require(len(validation_ids) == 50, "Unexpected validation engine count.")
    require(len(set(train_ids)) == 199, "Duplicate training engine IDs.")
    require(len(set(validation_ids)) == 50, "Duplicate validation engine IDs.")
    require(set(train_ids).isdisjoint(validation_ids),
            "Training and validation engine IDs overlap.")
    require(set(train_ids) | set(validation_ids) == set(range(1, 250)),
            "Engine split does not cover IDs 1 through 249.")

    record("Frozen engine partition", True)

    require(len(cutoffs.get("cutoffs", [])) == 50,
            "Expected exactly 50 validation cutoff records.")
    record("Validation cutoff record count", True)

    require(split.get("predictors") == EXPECTED_FEATURES,
            "Frozen split predictors differ from approved 25 predictors.")
    require(diagnostics["predictor_policy"].get("predictors") ==
            EXPECTED_FEATURES,
            "Diagnostics predictor policy mismatch.")
    require(diagnostics["predictor_policy"].get("feature_exclusions") == [],
            "Unexpected predictor exclusions.")
    record("Approved 25-predictor policy", True)

    require(manifest.get("predictors") == EXPECTED_FEATURES,
            "Preparation manifest predictor mismatch.")
    require(manifest.get("predictor_count") == 25,
            "Preparation manifest predictor count mismatch.")

    train_info = manifest["training_dataset"]
    validation_info = manifest["validation_dataset"]

    require(train_info["file"] == proposal["prepared_training_dataset"]["file"],
            "Proposal training dataset path mismatch.")
    require(validation_info["file"] ==
            proposal["prepared_validation_dataset"]["file"],
            "Proposal validation dataset path mismatch.")

    train_path = ROOT / train_info["file"]
    validation_path = ROOT / validation_info["file"]

    require(train_path.is_file(), "Prepared training dataset missing.")
    require(validation_path.is_file(), "Prepared validation dataset missing.")

    train_hash = sha256_file(train_path)
    validation_hash = sha256_file(validation_path)

    record("Prepared training dataset SHA-256",
           train_hash == train_info["sha256"] ==
           proposal["prepared_training_dataset"]["sha256"])
    record("Prepared validation dataset SHA-256",
           validation_hash == validation_info["sha256"] ==
           proposal["prepared_validation_dataset"]["sha256"])

    require(all(value == "PASS" for value in checks.values()),
            "A dataset integrity check failed.")

    train = pd.read_csv(train_path, compression="gzip")
    validation = pd.read_csv(validation_path, compression="gzip")

    require(train.shape == (48731, 27),
            f"Unexpected training dataset shape: {train.shape}")
    require(validation.shape == (50, 27),
            f"Unexpected validation dataset shape: {validation.shape}")

    require(train.columns.tolist() == EXPECTED_COLUMNS,
            "Training dataset columns mismatch.")
    require(validation.columns.tolist() == EXPECTED_COLUMNS,
            "Validation dataset columns mismatch.")

    record("Prepared dataset dimensions and columns", True)

    require(train["unit"].nunique() == 199,
            "Training dataset engine count mismatch.")
    require(validation["unit"].nunique() == 50,
            "Validation dataset engine count mismatch.")
    require(set(train["unit"].unique()) == set(train_ids),
            "Training dataset engine IDs mismatch frozen split.")
    require(set(validation["unit"].unique()) == set(validation_ids),
            "Validation dataset engine IDs mismatch frozen split.")
    require(set(train["unit"].unique()).isdisjoint(
        set(validation["unit"].unique())),
        "Prepared datasets contain overlapping engines.")

    record("Prepared dataset engine partition", True)

    numeric_columns = EXPECTED_FEATURES + ["rul"]
    require(np.isfinite(train[numeric_columns].to_numpy(dtype=float)).all(),
            "Training dataset contains non-finite numeric values.")
    require(np.isfinite(
        validation[numeric_columns].to_numpy(dtype=float)
    ).all(), "Validation dataset contains non-finite numeric values.")
    require((train["rul"] >= 0).all(), "Negative training RUL found.")
    require((validation["rul"] >= 0).all(), "Negative validation RUL found.")

    final_rul = train.groupby("unit")["rul"].last()
    require((final_rul == 0).all(),
            "Training trajectories do not all finish at RUL zero.")

    record("Finite values and RUL integrity", True)

    candidates = proposal.get("candidates", [])
    candidate_names = [item.get("name") for item in candidates]

    require(proposal.get("candidate_count") == 5,
            "Proposal candidate count is not five.")
    require(candidate_names == EXPECTED_CANDIDATES,
            "Candidate names or order differ from approved proposal.")

    for item in candidates:
        name = item["name"]
        predictors = item.get("predictors", [])
        require(item.get("predictor_count") == len(predictors),
                f"{name}: predictor count mismatch.")
        require(set(predictors).issubset(EXPECTED_FEATURES),
                f"{name}: unexpected predictor found.")

    rf = next(item for item in candidates
              if item["name"] == "random_forest")
    gb = next(item for item in candidates
              if item["name"] == "gradient_boosting")

    require(rf["parameters"].get("n_jobs") == 1,
            "Random Forest must use n_jobs=1.")
    require(rf["parameters"].get("n_estimators") == 200,
            "Random Forest estimator count mismatch.")
    require(gb["parameters"].get("n_estimators") == 150,
            "Gradient Boosting estimator count mismatch.")

    record("Five frozen candidate configurations", True)

    manifest_auth = manifest.get("authorization", {})
    proposal_auth = proposal.get("authorization", {})

    require(manifest_auth.get("specification_approved") is True,
            "Specification approval missing from manifest.")
    require(manifest_auth.get("training_authorized") is False,
            "Manifest unexpectedly authorizes training.")
    require(manifest_auth.get("official_test_accessed") is False,
            "Manifest official-test access flag is not false.")

    require(proposal_auth.get("specification_approved") is True,
            "Specification approval missing from proposal.")
    require(proposal_auth.get("implementation_and_preparation_authorized")
            is True, "Preparation authorization missing.")
    require(proposal_auth.get("configuration_proposal_authorized") is True,
            "Configuration proposal authorization missing.")
    require(proposal_auth.get("training_authorized") is False,
            "Proposal unexpectedly authorizes training.")
    require(proposal_auth.get("bootstrap_authorized") is False,
            "Proposal unexpectedly authorizes bootstrap.")
    require(proposal_auth.get("official_test_accessed") is False,
            "Proposal official-test access flag is not false.")
    require(proposal["paired_bootstrap"].get("execution_authorized") is False,
            "Bootstrap execution is unexpectedly authorized.")

    for artifact_name, artifact in [
        ("engine split", split),
        ("validation cutoffs", cutoffs),
    ]:
        require(artifact.get("training_authorized") is False,
                f"{artifact_name} training flag is not false.")
        require(artifact.get("official_test_accessed") is False,
                f"{artifact_name} official-test flag is not false.")

    record("Training authorization remains false", True)
    record("Bootstrap authorization remains false", True)
    record("Official-test access remains false", True)

    require(RESULTS_DIR.is_dir(), "Candidate results directory missing.")
    result_entries = list(RESULTS_DIR.iterdir())
    require(len(result_entries) == 0,
            f"Candidate results directory is not empty: {result_entries}")

    record("Candidate results directory empty", True)

    drive = shutil.disk_usage(ROOT.anchor)
    free_gb = drive.free / (1024 ** 3)
    total_gb = drive.total / (1024 ** 3)

    print("\n=== STORAGE STATUS ===")
    print(f"Drive: {ROOT.anchor}")
    print(f"Free GB: {free_gb:.2f}")
    print(f"Total GB: {total_gb:.2f}")
    print("Storage status: REPORTED; no files changed")

    print("\n=== PREFLIGHT CHECKS ===")
    for name, status in checks.items():
        print(f"{name}: {status}")

    print("\n=== PREFLIGHT SUMMARY ===")
    print(f"Training rows: {len(train)}")
    print(f"Training engines: {train['unit'].nunique()}")
    print(f"Validation rows: {len(validation)}")
    print(f"Validation engines: {validation['unit'].nunique()}")
    print(f"Predictors: {len(EXPECTED_FEATURES)}")
    print(f"Candidates: {len(candidates)}")
    print("Model fitting: NOT PERFORMED")
    print("Prediction: NOT PERFORMED")
    print("Bootstrap: NOT PERFORMED")
    print("Official test accessed: NO")
    print("Training authorized: NO")

    print("\nREAD-ONLY PREFLIGHT: PASS")
    print("Training remains blocked pending separate user approval.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nREAD-ONLY PREFLIGHT: FAIL")
        print(f"Reason: {exc}")
        sys.exit(1)
