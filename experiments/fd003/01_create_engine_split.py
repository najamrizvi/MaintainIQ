import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "raw" / "extracted" / "train_FD003.txt"
OUTPUT = ROOT / "artifacts" / "fd003" / "validation_design" / "engine_split.json"

EXPECTED_SHA256 = "2ABBE9968CC5E8EB091980F51B20F62BB4127336D3482CB52071D53BF23329E2"
SEED = 42
TOTAL_ENGINES = 100
VALIDATION_COUNT = 20

COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Training source not found: {SOURCE}")

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest().upper()
    if source_hash != EXPECTED_SHA256:
        raise ValueError(
            f"Source SHA-256 mismatch. Expected {EXPECTED_SHA256}, got {source_hash}"
        )

    df = pd.read_csv(SOURCE, sep=r"\s+", header=None, names=COLUMNS)

    if df.shape != (24720, 26):
        raise ValueError(f"Unexpected dataset shape: {df.shape}")

    if df.isna().any().any():
        raise ValueError("Missing values detected in training source.")

    if df.duplicated(subset=["unit", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle observations detected.")

    engine_ids = sorted(df["unit"].unique().astype(int).tolist())

    if len(engine_ids) != TOTAL_ENGINES or engine_ids != list(range(1, 101)):
        raise ValueError(f"Unexpected engine IDs: {engine_ids}")

    for engine_id, group in df.groupby("unit", sort=True):
        cycles = group["cycle"].to_numpy(dtype=int)
        expected = np.arange(1, len(group) + 1)
        if not np.array_equal(cycles, expected):
            raise ValueError(f"Invalid cycle sequence for engine {engine_id}")

    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(engine_ids).astype(int).tolist()

    validation_ids = permutation[:VALIDATION_COUNT]
    training_ids = permutation[VALIDATION_COUNT:]

    if len(set(validation_ids) & set(training_ids)) != 0:
        raise RuntimeError("Engine leakage detected between partitions.")

    if len(training_ids) != 80 or len(validation_ids) != 20:
        raise RuntimeError("Unexpected split counts.")

    artifact = {
        "experiment": "MaintainIQ FD003",
        "status": "FROZEN_ENGINE_SPLIT",
        "dataset": "NASA C-MAPSS FD003",
        "source_file": "data/raw/extracted/train_FD003.txt",
        "source_sha256": source_hash,
        "split_method": "NumPy default_rng(42).permutation(sorted_engine_ids)",
        "random_seed": SEED,
        "validation_selection": "First 20 IDs in seeded permutation",
        "training_selection": "Remaining 80 IDs in seeded permutation",
        "total_engines": TOTAL_ENGINES,
        "training_engine_count": len(training_ids),
        "validation_engine_count": len(validation_ids),
        "permutation_order": permutation,
        "validation_engine_ids": sorted(validation_ids),
        "training_engine_ids": sorted(training_ids),
        "validation_selection_order": validation_ids,
        "feature_policy": {
            "predictor_count": 19,
            "predictors": [
                "cycle", "setting_1", "setting_2",
                "sensor_2", "sensor_3", "sensor_4",
                "sensor_6", "sensor_7", "sensor_8", "sensor_9",
                "sensor_10", "sensor_11", "sensor_12", "sensor_13",
                "sensor_14", "sensor_15", "sensor_17",
                "sensor_20", "sensor_21"
            ],
            "excluded_constant_columns": [
                "setting_3", "sensor_1", "sensor_5",
                "sensor_16", "sensor_18", "sensor_19"
            ],
            "excluded_identifier": "unit"
        },
        "software_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__
        },
        "training_source_shape": list(df.shape),
        "source_integrity_checks": {
            "missing_values": 0,
            "duplicate_engine_cycle_rows": 0,
            "continuous_engine_trajectories": TOTAL_ENGINES
        }
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")

    saved = json.loads(OUTPUT.read_text(encoding="utf-8"))

    if saved["source_sha256"] != EXPECTED_SHA256:
        raise RuntimeError("Saved artifact source hash verification failed.")

    if len(saved["training_engine_ids"]) != 80:
        raise RuntimeError("Saved training engine count verification failed.")

    if len(saved["validation_engine_ids"]) != 20:
        raise RuntimeError("Saved validation engine count verification failed.")

    print("FD003 ENGINE SPLIT CREATED AND VERIFIED")
    print(f"Source SHA-256: {source_hash}")
    print(f"Training engines: {len(training_ids)}")
    print(f"Validation engines: {len(validation_ids)}")
    print(f"Random seed: {SEED}")
    print(f"Predictors: 19")
    print(f"Artifact: {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
