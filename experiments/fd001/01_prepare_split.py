import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "extracted" / "train_FD001.txt"
OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "fd001" / "split_manifest.json"

COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

SEED = 42
VALIDATION_SIZE = 0.20
CUTOFF_SEED = 42
CUTOFF_LOWER_FRACTION = 0.70
CUTOFF_UPPER_FRACTION = 0.90


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    source_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    data = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=COLUMNS)

    if data.shape[1] != 26 or data.isna().any().any():
        raise ValueError("Unexpected dataset structure or missing values.")

    engine_ids = sorted(int(x) for x in data["unit"].unique())

    if len(engine_ids) != 100:
        raise ValueError(f"Expected 100 engines, found {len(engine_ids)}")

    fit_ids, validation_ids = train_test_split(
        engine_ids,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
    )

    fit_ids = sorted(int(x) for x in fit_ids)
    validation_ids = sorted(int(x) for x in validation_ids)

    if set(fit_ids) & set(validation_ids):
        raise AssertionError("Engine overlap detected.")

    rng = np.random.default_rng(CUTOFF_SEED)
    validation_metadata = {}

    for engine_id in validation_ids:
        trajectory = data[data["unit"] == engine_id].sort_values("cycle")
        failure_cycle = int(trajectory["cycle"].max())

        lower = math.ceil(CUTOFF_LOWER_FRACTION * failure_cycle)
        upper = math.floor(CUTOFF_UPPER_FRACTION * failure_cycle)

        if lower > upper or upper >= failure_cycle:
            raise ValueError(f"Invalid cutoff interval for engine {engine_id}.")

        cutoff = int(rng.integers(lower, upper + 1))
        true_rul = failure_cycle - cutoff

        if true_rul <= 0:
            raise AssertionError("Validation RUL must be positive.")

        available_count = int((trajectory["cycle"] <= cutoff).sum())

        validation_metadata[str(engine_id)] = {
            "failure_cycle_ground_truth_only": failure_cycle,
            "cutoff_cycle": cutoff,
            "cutoff_lower_bound": lower,
            "cutoff_upper_bound": upper,
            "ground_truth_rul": true_rul,
            "available_observation_count": available_count,
        }

    observable_rows = sum(
        item["available_observation_count"]
        for item in validation_metadata.values()
    )

    manifest = {
        "experiment": "MaintainIQ FD001",
        "status": "CUTOFFS_PREPARED_NOT_TRAINED",
        "source_file": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "source_sha256": source_hash,
        "split_random_seed": SEED,
        "validation_fraction": VALIDATION_SIZE,
        "training_engine_count": len(fit_ids),
        "validation_engine_count": len(validation_ids),
        "training_row_count": int(data["unit"].isin(fit_ids).sum()),
        "validation_full_trajectory_row_count": int(
            data["unit"].isin(validation_ids).sum()
        ),
        "validation_observable_row_count": observable_rows,
        "primary_validation_observation_count": len(validation_metadata),
        "cutoff_policy": (
            "Uniform integer cutoff from ceil(0.70 * failure_cycle) "
            "through floor(0.90 * failure_cycle), inclusive."
        ),
        "cutoff_random_seed": CUTOFF_SEED,
        "validation_engines": validation_metadata,
        "training_engine_ids": fit_ids,
        "validation_engine_ids": validation_ids,
        "official_test_data_accessed": False,
        "model_training_started": False,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("FD001 pre-failure validation cutoffs prepared.")
    print(f"Training engines: {len(fit_ids)}")
    print(f"Validation engines: {len(validation_ids)}")
    print(f"Validation observable rows: {observable_rows}")
    print(f"Primary validation predictions planned: {len(validation_metadata)}")
    print(f"Cutoff seed: {CUTOFF_SEED}")
    print(f"Source SHA-256: {source_hash}")
    print(f"Official test data accessed: False")
    print(f"Model training started: False")
    print(f"Manifest: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
