from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "raw" / "extracted" / "train_FD004.txt"
SPLIT_PATH = ROOT / "artifacts" / "fd004" / "validation_design" / "engine_split.json"
OUTPUT_PATH = ROOT / "artifacts" / "fd004" / "validation_design" / "validation_cutoffs.json"

EXPECTED_SHA256 = (
    "27ef6160b6a1dcb2613a88de9c239f763b223f02"
    "cdc41dc5cdedc5dc189b6218"
)
EXPECTED_ROWS = 61249
EXPECTED_ENGINES = 249
SEED = 42
LOWER_FRACTION = 0.70
UPPER_FRACTION = 0.90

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


def main() -> None:
    require(TRAIN_PATH.is_file(), "FD004 training source is missing.")
    require(SPLIT_PATH.is_file(), "Frozen engine split is missing.")
    require(not OUTPUT_PATH.exists(), f"Refusing to overwrite: {OUTPUT_PATH}")

    actual_hash = sha256(TRAIN_PATH)
    require(actual_hash.lower() == EXPECTED_SHA256.lower(),
            "FD004 training source SHA-256 mismatch.")

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    require(split.get("status") == "FROZEN_ENGINE_SPLIT",
            "Engine split is not frozen.")
    require(split.get("source_sha256", "").lower() == actual_hash.lower(),
            "Engine split source hash mismatch.")
    require(split.get("random_seed") == 42,
            "Unexpected engine split seed.")
    require(split.get("source_rows") == EXPECTED_ROWS,
            "Unexpected source row count.")
    require(split.get("source_engines") == EXPECTED_ENGINES,
            "Unexpected source engine count.")

    training_ids = split.get("training_engine_ids", [])
    validation_ids = split.get("validation_engine_ids", [])
    require(len(training_ids) == 199, "Expected 199 training engines.")
    require(len(validation_ids) == 50, "Expected 50 validation engines.")
    require(validation_ids == sorted(validation_ids),
            "Validation engine IDs must be sorted.")
    require(not set(training_ids).intersection(validation_ids),
            "Training/validation engine overlap.")
    require(
        set(training_ids).union(validation_ids)
        == set(range(1, EXPECTED_ENGINES + 1)),
        "Engine partition does not cover all 249 engines.",
    )

    frame = pd.read_csv(
        TRAIN_PATH,
        sep=r"\s+",
        header=None,
        usecols=[0, 1],
        names=["unit", "cycle"],
    )
    require(len(frame) == EXPECTED_ROWS, "Unexpected training row count.")
    require(frame.notna().all().all(), "Missing unit/cycle values.")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(),
            "Non-finite unit/cycle values.")
    require(not frame.duplicated(["unit", "cycle"]).any(),
            "Duplicate engine-cycle rows detected.")

    observed_ids = sorted(frame["unit"].astype(int).unique().tolist())
    require(observed_ids == list(range(1, EXPECTED_ENGINES + 1)),
            "Training engine ID coverage mismatch.")

    maximum_cycles = (
        frame.groupby("unit")["cycle"]
        .max()
        .astype(int)
        .to_dict()
    )

    rng = np.random.default_rng(SEED)
    records = []

    for unit in validation_ids:
        require(unit in maximum_cycles, f"Missing validation engine {unit}.")
        total_cycles = int(maximum_cycles[unit])

        lower = math.ceil(LOWER_FRACTION * total_cycles)
        upper = math.floor(UPPER_FRACTION * total_cycles)

        require(lower <= upper, f"Invalid cutoff interval for engine {unit}.")

        cutoff = int(rng.integers(lower, upper + 1))
        actual_rul = total_cycles - cutoff
        cutoff_percentage = cutoff / total_cycles * 100.0

        require(lower <= cutoff <= upper,
                f"Cutoff outside approved range for engine {unit}.")
        require(actual_rul >= 0, f"Negative validation RUL for engine {unit}.")

        records.append({
            "unit": int(unit),
            "total_cycles": total_cycles,
            "lower_cutoff_cycle": lower,
            "upper_cutoff_cycle": upper,
            "cutoff_cycle": cutoff,
            "cutoff_percentage": cutoff_percentage,
            "actual_rul": actual_rul,
        })

    require(len(records) == 50, "Expected exactly 50 cutoff records.")
    require(len({record["unit"] for record in records}) == 50,
            "Duplicate validation cutoff engine IDs.")

    payload = {
        "experiment": "MaintainIQ FD004",
        "status": "FROZEN_VALIDATION_CUTOFFS",
        "source_file": str(TRAIN_PATH.relative_to(ROOT)),
        "source_sha256": actual_hash,
        "engine_split_artifact": str(SPLIT_PATH.relative_to(ROOT)),
        "cutoff_method": (
            "One integer cutoff per validation engine, independently "
            "sampled in sorted engine-ID order."
        ),
        "cutoff_lower_fraction": LOWER_FRACTION,
        "cutoff_upper_fraction": UPPER_FRACTION,
        "cutoff_bounds": (
            "ceil(0.70 * total_cycles) through "
            "floor(0.90 * total_cycles), inclusive"
        ),
        "random_seed": SEED,
        "rng_method": "numpy.random.default_rng",
        "validation_engine_count": len(records),
        "cutoffs": records,
        "integrity_checks": {
            "source_sha256": "PASS",
            "split_status_and_hash": "PASS",
            "training_validation_disjointness": "PASS",
            "validation_engine_coverage": "PASS",
            "one_cutoff_per_validation_engine": "PASS",
            "inclusive_70_to_90_percent_bounds": "PASS",
            "nonnegative_actual_rul": "PASS",
        },
        "training_authorized": False,
        "official_test_accessed": False,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    verified = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    require(verified == payload, "Written cutoff artifact verification failed.")

    print("FD004 VALIDATION CUTOFFS CREATED")
    print("Source SHA-256: VERIFIED")
    print("Engine split: VERIFIED")
    print("Validation engines:", len(records))
    print("Cutoff range: 70%-90%, inclusive")
    print("Random seed:", SEED)
    print("One cutoff per engine: PASS")
    print("Actual validation RUL: NON-NEGATIVE")
    print("Training performed: NO")
    print("Official test accessed: NO")
    print("Artifact:", OUTPUT_PATH)


if __name__ == "__main__":
    main()


