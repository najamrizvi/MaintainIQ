from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "raw" / "extracted" / "train_FD004.txt"
OUTPUT_PATH = ROOT / "artifacts" / "fd004" / "validation_design" / "engine_split.json"

EXPECTED_SHA256 = (
    "27ef6160b6a1dcb2613a88de9c239f763b223f02"
    "cdc41dc5cdedc5dc189b6218"
)
EXPECTED_ROWS = 61249
EXPECTED_ENGINES = 249
EXPECTED_COLUMNS = 26
SEED = 42
VALIDATION_COUNT = 50

RAW_COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

PREDICTORS = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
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


def main() -> None:
    require(TRAIN_PATH.is_file(), f"Training source missing: {TRAIN_PATH}")
    require(not OUTPUT_PATH.exists(), f"Refusing to overwrite: {OUTPUT_PATH}")

    actual_hash = sha256(TRAIN_PATH)
    require(
        actual_hash.lower() == EXPECTED_SHA256.lower(),
        "FD004 training source SHA-256 mismatch.",
    )

    frame = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
    require(frame.shape == (EXPECTED_ROWS, EXPECTED_COLUMNS),
            f"Unexpected training shape: {frame.shape}")

    frame.columns = RAW_COLUMNS

    require(frame.notna().all().all(), "Missing values detected.")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(),
            "Non-finite values detected.")
    require((frame["unit"] % 1 == 0).all(), "Non-integer engine IDs.")
    require((frame["cycle"] % 1 == 0).all(), "Non-integer cycle values.")
    require((frame["unit"] >= 1).all(), "Invalid engine IDs.")
    require((frame["cycle"] >= 1).all(), "Invalid cycle values.")
    require(not frame.duplicated(["unit", "cycle"]).any(),
            "Duplicate engine-cycle rows detected.")

    engine_ids = sorted(frame["unit"].astype(int).unique().tolist())
    require(len(engine_ids) == EXPECTED_ENGINES,
            f"Expected {EXPECTED_ENGINES} engines; found {len(engine_ids)}.")
    require(engine_ids == list(range(1, EXPECTED_ENGINES + 1)),
            "Unexpected engine ID coverage.")

    trajectory_lengths = {}
    for unit, group in frame.groupby("unit", sort=True):
        cycles = np.sort(group["cycle"].to_numpy(dtype=int))
        expected_cycles = np.arange(1, len(cycles) + 1)
        require(
            np.array_equal(cycles, expected_cycles),
            f"Non-contiguous trajectory for engine {int(unit)}.",
        )
        trajectory_lengths[str(int(unit))] = int(len(cycles))

    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(np.asarray(engine_ids, dtype=int)).tolist()

    validation_ids = sorted(permutation[:VALIDATION_COUNT])
    training_ids = sorted(permutation[VALIDATION_COUNT:])

    require(len(training_ids) == 199, "Training engine count mismatch.")
    require(len(validation_ids) == 50, "Validation engine count mismatch.")
    require(not set(training_ids).intersection(validation_ids),
            "Training/validation engine overlap.")
    require(set(training_ids).union(validation_ids) == set(engine_ids),
            "Engine partition does not cover all source engines.")

    payload = {
        "experiment": "MaintainIQ FD004",
        "status": "FROZEN_ENGINE_SPLIT",
        "dataset": "NASA C-MAPSS FD004",
        "source_file": str(TRAIN_PATH.relative_to(ROOT)),
        "source_sha256": actual_hash,
        "source_rows": int(len(frame)),
        "source_columns": int(frame.shape[1]),
        "source_engines": int(len(engine_ids)),
        "split_method": "Engine-level random permutation using sorted engine IDs",
        "random_seed": SEED,
        "validation_engine_count": VALIDATION_COUNT,
        "training_engine_count": len(training_ids),
        "permutation_order": [int(x) for x in permutation],
        "training_engine_ids": training_ids,
        "validation_engine_ids": validation_ids,
        "predictor_count": len(PREDICTORS),
        "predictors": PREDICTORS,
        "metadata_columns": ["unit"],
        "trajectory_lengths": trajectory_lengths,
        "integrity_checks": {
            "source_sha256": "PASS",
            "expected_shape": "PASS",
            "missing_values": "PASS",
            "finite_values": "PASS",
            "integer_engine_and_cycle_values": "PASS",
            "duplicate_engine_cycle": "PASS",
            "continuous_trajectories": "PASS",
            "engine_id_coverage": "PASS",
            "partition_disjointness": "PASS",
            "partition_complete_coverage": "PASS",
        },
        "training_authorized": False,
        "official_test_accessed": False,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    verified = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    require(verified == payload, "Written split artifact verification failed.")

    print("FD004 ENGINE SPLIT CREATED")
    print("Source SHA-256: VERIFIED")
    print("Source rows:", len(frame))
    print("Source engines:", len(engine_ids))
    print("Training engines:", len(training_ids))
    print("Validation engines:", len(validation_ids))
    print("Predictors:", len(PREDICTORS))
    print("Seed:", SEED)
    print("Partition integrity: PASS")
    print("Training performed: NO")
    print("Official test accessed: NO")
    print("Artifact:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
