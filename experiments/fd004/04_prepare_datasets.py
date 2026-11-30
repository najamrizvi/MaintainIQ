from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from io import TextIOWrapper

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/raw/extracted/train_FD004.txt"
SPLIT_PATH = ROOT / "artifacts/fd004/validation_design/engine_split.json"
CUTOFF_PATH = ROOT / "artifacts/fd004/validation_design/validation_cutoffs.json"
DIAGNOSTICS_PATH = ROOT / "artifacts/fd004/validation_design/coverage_diagnostics.json"

OUTPUT_DIR = ROOT / "artifacts/fd004/prepared"
TRAIN_OUTPUT = OUTPUT_DIR / "train_observations.csv.gz"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation_cutoff.csv.gz"
MANIFEST_OUTPUT = OUTPUT_DIR / "preparation_manifest.json"

TEMP_TRAIN = OUTPUT_DIR / "train_observations.csv.gz.tmp"
TEMP_VALIDATION = OUTPUT_DIR / "validation_cutoff.csv.gz.tmp"
TEMP_MANIFEST = OUTPUT_DIR / "preparation_manifest.json.tmp"

EXPECTED_SHA256 = (
    "27ef6160b6a1dcb2613a88de9c239f763b223f02"
    "cdc41dc5cdedc5dc189b6218"
)

EXPECTED_ROWS = 61249
EXPECTED_ENGINES = 249
TRAINING_ENGINE_COUNT = 199
VALIDATION_ENGINE_COUNT = 50
SEED = 42

FEATURES = [
    "cycle", "setting_1", "setting_2", "setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]
RAW_COLUMNS = ["unit", *FEATURES]
OUTPUT_COLUMNS = ["unit", *FEATURES, "rul"]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_gzip_csv_exclusive(frame: pd.DataFrame, path: Path) -> None:
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                frame.to_csv(text, index=False, float_format="%.17g")


def verify_roundtrip(
    expected: pd.DataFrame,
    path: Path,
    label: str,
) -> pd.DataFrame:
    actual = pd.read_csv(path, compression="gzip")
    require(
        list(actual.columns) == OUTPUT_COLUMNS,
        f"{label}: round-trip columns mismatch.",
    )
    require(
        actual.shape == expected.shape,
        f"{label}: round-trip shape mismatch.",
    )
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    require(
        np.isfinite(actual.to_numpy(dtype=float)).all(),
        f"{label}: non-finite values after round-trip.",
    )
    require((actual["rul"] >= 0).all(), f"{label}: negative RUL.")
    return actual


def main() -> None:
    required_inputs = (
        TRAIN_PATH, SPLIT_PATH, CUTOFF_PATH, DIAGNOSTICS_PATH
    )
    for item in required_inputs:
        require(item.is_file(), f"Required input missing: {item}")

    destinations = (
        TRAIN_OUTPUT, VALIDATION_OUTPUT, MANIFEST_OUTPUT,
        TEMP_TRAIN, TEMP_VALIDATION, TEMP_MANIFEST,
    )
    for item in destinations:
        require(not item.exists(), f"Refusing to overwrite existing file: {item}")

    source_hash = sha256(TRAIN_PATH)
    require(
        source_hash.lower() == EXPECTED_SHA256.lower(),
        "FD004 training source SHA-256 mismatch.",
    )

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    cutoffs = json.loads(CUTOFF_PATH.read_text(encoding="utf-8"))
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))

    require(split.get("status") == "FROZEN_ENGINE_SPLIT",
            "Engine split is not frozen.")
    require(split.get("training_authorized") is False,
            "Unexpected training authorization in frozen split.")
    require(split.get("official_test_accessed") is False,
            "Unexpected official test access state in frozen split.")
    require(cutoffs.get("status") == "FROZEN_VALIDATION_CUTOFFS",
            "Validation cutoffs are not frozen.")
    require(diagnostics.get("status") == "COVERAGE_DIAGNOSTICS_COMPLETED",
            "Coverage diagnostics are not complete.")
    require(diagnostics.get("source_sha256", "").lower() == source_hash.lower(),
            "Diagnostics source hash mismatch.")
    require(diagnostics.get("interpretation_policy", {}).get(
        "training_authorized") is False,
        "Unexpected training authorization state.")
    require(diagnostics.get("interpretation_policy", {}).get(
        "official_test_accessed") is False,
        "Unexpected official test access state.")

    training_ids = [int(x) for x in split["training_engine_ids"]]
    validation_ids = [int(x) for x in split["validation_engine_ids"]]

    require(len(training_ids) == TRAINING_ENGINE_COUNT,
            "Training engine count mismatch.")
    require(len(validation_ids) == VALIDATION_ENGINE_COUNT,
            "Validation engine count mismatch.")
    require(len(set(training_ids)) == TRAINING_ENGINE_COUNT,
            "Duplicate training engine IDs.")
    require(len(set(validation_ids)) == VALIDATION_ENGINE_COUNT,
            "Duplicate validation engine IDs.")
    require(set(training_ids).isdisjoint(validation_ids),
            "Training/validation engine overlap.")
    require(
        set(training_ids).union(validation_ids)
        == set(range(1, EXPECTED_ENGINES + 1)),
        "Engine partition does not cover all 249 engines.",
    )
    require(split.get("source_sha256", "").lower() == source_hash.lower(),
            "Split source hash mismatch.")
    require(cutoffs.get("source_sha256", "").lower() == source_hash.lower(),
            "Cutoff source hash mismatch.")

    require(split.get("predictors") == FEATURES,
            "Frozen split predictor list differs from approved 25 predictors.")
    require(split.get("predictor_count") == len(FEATURES),
            "Frozen split predictor count mismatch.")

    cutoff_records = cutoffs.get("cutoffs", [])
    require(len(cutoff_records) == VALIDATION_ENGINE_COUNT,
            "Expected one cutoff record per validation engine.")

    cutoff_ids = [int(record["unit"]) for record in cutoff_records]
    require(len(set(cutoff_ids)) == VALIDATION_ENGINE_COUNT,
            "Duplicate validation cutoff records.")
    require(set(cutoff_ids) == set(validation_ids),
            "Cutoff engine IDs differ from frozen validation split.")

    frame = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
    require(frame.shape == (EXPECTED_ROWS, 26),
            f"Unexpected training source shape: {frame.shape}")
    frame.columns = RAW_COLUMNS

    require(frame.notna().all().all(), "Missing source values.")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(),
            "Non-finite source values.")
    require(not frame.duplicated(["unit", "cycle"]).any(),
            "Duplicate engine-cycle observations.")

    frame["unit"] = frame["unit"].astype(int)
    frame["cycle"] = frame["cycle"].astype(int)

    observed_ids = sorted(frame["unit"].unique().tolist())
    require(observed_ids == list(range(1, EXPECTED_ENGINES + 1)),
            "Unexpected source engine IDs.")

    lengths = frame.groupby("unit")["cycle"].max().astype(int)

    for unit, group in frame.groupby("unit", sort=True):
        cycles = np.sort(group["cycle"].to_numpy())
        require(
            np.array_equal(cycles, np.arange(1, len(cycles) + 1)),
            f"Non-contiguous cycles for engine {unit}.",
        )

    training_frame = frame[frame["unit"].isin(training_ids)].copy()
    require(training_frame["unit"].nunique() == TRAINING_ENGINE_COUNT,
            "Training partition coverage mismatch.")

    training_frame["rul"] = (
        training_frame["unit"].map(lengths) - training_frame["cycle"]
    ).astype(int)

    require((training_frame["rul"] >= 0).all(),
            "Negative training RUL detected.")
    final_training_rul = (
        training_frame.sort_values(["unit", "cycle"])
        .groupby("unit", sort=False)
        .tail(1)["rul"]
    )
    require((final_training_rul == 0).all(),
            "Final training observation does not have RUL zero.")

    validation_rows = []
    for record in cutoff_records:
        unit = int(record["unit"])
        cutoff = int(record["cutoff_cycle"])
        total = int(lengths.loc[unit])
        actual_rul = int(record["actual_rul"])

        require(unit in validation_ids,
                f"Unexpected validation engine {unit}.")
        require(int(record["total_cycles"]) == total,
                f"Trajectory length mismatch for engine {unit}.")
        require(actual_rul == total - cutoff,
                f"Actual RUL mismatch for engine {unit}.")
        require(int(record["lower_cutoff_cycle"]) == math.ceil(0.70 * total),
                f"Lower cutoff boundary mismatch for engine {unit}.")
        require(int(record["upper_cutoff_cycle"]) == math.floor(0.90 * total),
                f"Upper cutoff boundary mismatch for engine {unit}.")
        require(
            math.ceil(0.70 * total) <= cutoff <= math.floor(0.90 * total),
            f"Cutoff outside approved range for engine {unit}.",
        )
        require(
            np.isclose(
                float(record["cutoff_percentage"]),
                cutoff / total * 100.0,
            ),
            f"Cutoff percentage mismatch for engine {unit}.",
        )

        row = frame.loc[
            (frame["unit"] == unit) & (frame["cycle"] == cutoff)
        ]
        require(len(row) == 1,
                f"Expected exactly one source row at cutoff for engine {unit}.")

        selected = row[RAW_COLUMNS].copy()
        selected["rul"] = actual_rul
        validation_rows.append(selected)

    validation_frame = pd.concat(validation_rows, ignore_index=True)
    validation_frame = validation_frame[OUTPUT_COLUMNS].sort_values(
        "unit"
    ).reset_index(drop=True)

    training_frame = training_frame[OUTPUT_COLUMNS].sort_values(
        ["unit", "cycle"]
    ).reset_index(drop=True)

    require(len(training_frame) == int(
        frame["unit"].isin(training_ids).sum()
    ), "Unexpected prepared training row count.")
    require(len(validation_frame) == VALIDATION_ENGINE_COUNT,
            "Validation dataset must contain exactly 50 rows.")
    require(validation_frame["unit"].nunique() == VALIDATION_ENGINE_COUNT,
            "Validation dataset does not contain 50 distinct engines.")
    require(set(training_frame["unit"]).isdisjoint(
        set(validation_frame["unit"])
    ), "Prepared training/validation engine overlap.")
    require(list(training_frame.columns) == OUTPUT_COLUMNS,
            "Training dataset column policy mismatch.")
    require(list(validation_frame.columns) == OUTPUT_COLUMNS,
            "Validation dataset column policy mismatch.")
    require(np.isfinite(training_frame.to_numpy(dtype=float)).all(),
            "Non-finite training dataset value.")
    require(np.isfinite(validation_frame.to_numpy(dtype=float)).all(),
            "Non-finite validation dataset value.")
    require((training_frame["rul"] >= 0).all(),
            "Negative training target.")
    require((validation_frame["rul"] >= 0).all(),
            "Negative validation target.")

    # Verify that each validation feature row is exactly the source row
    # at its cutoff; no later observations are included.
    for _, row in validation_frame.iterrows():
        unit = int(row["unit"])
        cycle = int(row["cycle"])
        source_row = frame.loc[
            (frame["unit"] == unit) & (frame["cycle"] == cycle),
            FEATURES,
        ]
        require(len(source_row) == 1,
                f"Validation source row missing for engine {unit}.")
        np.testing.assert_allclose(
            row[FEATURES].to_numpy(dtype=float),
            source_row.iloc[0].to_numpy(dtype=float),
            rtol=0,
            atol=0,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_gzip_csv_exclusive(training_frame, TEMP_TRAIN)
    write_gzip_csv_exclusive(validation_frame, TEMP_VALIDATION)

    verified_training = verify_roundtrip(
        training_frame, TEMP_TRAIN, "Training dataset"
    )
    verified_validation = verify_roundtrip(
        validation_frame, TEMP_VALIDATION, "Validation dataset"
    )

    require(
        verified_training.groupby("unit")["rul"].min().ge(0).all(),
        "Training round-trip RUL check failed.",
    )
    require(
        verified_validation["unit"].nunique() == VALIDATION_ENGINE_COUNT,
        "Validation round-trip engine coverage failed.",
    )

    train_hash = sha256(TEMP_TRAIN)
    validation_hash = sha256(TEMP_VALIDATION)

    manifest = {
        "experiment": "MaintainIQ FD004",
        "status": "PREPARED_DATASETS_VERIFIED",
        "source_file": str(TRAIN_PATH.relative_to(ROOT)),
        "source_sha256": source_hash,
        "engine_split_file": str(SPLIT_PATH.relative_to(ROOT)),
        "validation_cutoffs_file": str(CUTOFF_PATH.relative_to(ROOT)),
        "coverage_diagnostics_file": str(DIAGNOSTICS_PATH.relative_to(ROOT)),
        "training_engine_count": TRAINING_ENGINE_COUNT,
        "validation_engine_count": VALIDATION_ENGINE_COUNT,
        "predictor_count": len(FEATURES),
        "predictors": FEATURES,
        "metadata_columns": ["unit"],
        "target_column": "rul",
        "training_dataset": {
            "file": str(TRAIN_OUTPUT.relative_to(ROOT)),
            "rows": int(len(training_frame)),
            "engines": int(training_frame["unit"].nunique()),
            "sha256": train_hash,
            "columns": OUTPUT_COLUMNS,
            "compression": "gzip",
        },
        "validation_dataset": {
            "file": str(VALIDATION_OUTPUT.relative_to(ROOT)),
            "rows": int(len(validation_frame)),
            "engines": int(validation_frame["unit"].nunique()),
            "sha256": validation_hash,
            "columns": OUTPUT_COLUMNS,
            "compression": "gzip",
            "one_cutoff_row_per_engine": True,
            "post_cutoff_observations_included": False,
        },
        "integrity_checks": {
            "source_sha256": "PASS",
            "frozen_split_and_cutoffs": "PASS",
            "diagnostics_artifact": "PASS",
            "engine_partition_disjoint_and_complete": "PASS",
            "training_rul_nonnegative": "PASS",
            "training_final_rul_zero": "PASS",
            "validation_one_row_per_engine": "PASS",
            "validation_cutoff_features_match_source": "PASS",
            "no_post_cutoff_validation_rows": "PASS",
            "finite_values": "PASS",
            "gzip_roundtrip": "PASS",
            "output_sha256": "RECORDED",
        },
        "authorization": {
            "specification_approved": True,
            "implementation_and_preparation_authorized": True,
            "training_authorized": False,
            "official_test_accessed": False,
        },
    }

    with TEMP_MANIFEST.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")

    # Final destinations are rechecked immediately before publication.
    for destination in (TRAIN_OUTPUT, VALIDATION_OUTPUT, MANIFEST_OUTPUT):
        require(not destination.exists(),
                f"Refusing to overwrite output: {destination}")

    os.rename(TEMP_TRAIN, TRAIN_OUTPUT)
    os.rename(TEMP_VALIDATION, VALIDATION_OUTPUT)
    os.rename(TEMP_MANIFEST, MANIFEST_OUTPUT)

    saved_manifest = json.loads(
        MANIFEST_OUTPUT.read_text(encoding="utf-8")
    )
    require(saved_manifest == manifest,
            "Saved preparation manifest verification failed.")
    require(sha256(TRAIN_OUTPUT) == train_hash,
            "Final training dataset hash mismatch.")
    require(sha256(VALIDATION_OUTPUT) == validation_hash,
            "Final validation dataset hash mismatch.")

    print("FD004 DATASET PREPARATION COMPLETED")
    print("Source SHA-256: VERIFIED")
    print("Training rows:", len(training_frame))
    print("Training engines:", training_frame["unit"].nunique())
    print("Validation rows:", len(validation_frame))
    print("Validation engines:", validation_frame["unit"].nunique())
    print("Predictors:", len(FEATURES))
    print("Training RUL integrity: PASS")
    print("Validation cutoff integrity: PASS")
    print("No post-cutoff validation observations: PASS")
    print("Compressed dataset round-trip: PASS")
    print("Output SHA-256 verification: PASS")
    print("Training performed: NO")
    print("Official test accessed: NO")
    print("Training dataset:", TRAIN_OUTPUT)
    print("Validation dataset:", VALIDATION_OUTPUT)
    print("Manifest:", MANIFEST_OUTPUT)


if __name__ == "__main__":
    main()
