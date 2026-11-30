import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "raw" / "extracted" / "train_FD003.txt"
SPLIT = ROOT / "artifacts" / "fd003" / "validation_design" / "engine_split.json"
CUTOFFS = ROOT / "artifacts" / "fd003" / "validation_design" / "validation_cutoffs.json"
OUTPUT_DIR = ROOT / "artifacts" / "fd003" / "prepared"

TRAIN_OUTPUT = OUTPUT_DIR / "train_observations.csv.gz"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation_cutoff.csv.gz"
MANIFEST_OUTPUT = OUTPUT_DIR / "preparation_manifest.json"

EXPECTED_SHA256 = "2ABBE9968CC5E8EB091980F51B20F62BB4127336D3482CB52071D53BF23329E2"

COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

FEATURES = [
    "cycle", "setting_1", "setting_2",
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9",
    "sensor_10", "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17",
    "sensor_20", "sensor_21"
]

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()

def main():
    for path in (SOURCE, SPLIT, CUTOFFS):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (TRAIN_OUTPUT, VALIDATION_OUTPUT, MANIFEST_OUTPUT):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")

    source_hash = sha256_file(SOURCE)
    if source_hash != EXPECTED_SHA256:
        raise ValueError("Training source SHA-256 mismatch.")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    cutoffs = json.loads(CUTOFFS.read_text(encoding="utf-8"))

    if split.get("status") != "FROZEN_ENGINE_SPLIT":
        raise ValueError("Engine split is not frozen.")
    if cutoffs.get("status") != "FROZEN_VALIDATION_CUTOFFS":
        raise ValueError("Validation cutoffs are not frozen.")
    if split.get("source_sha256") != source_hash:
        raise ValueError("Split source hash mismatch.")
    if cutoffs.get("source_sha256") != source_hash:
        raise ValueError("Cutoff source hash mismatch.")
    if split["feature_policy"]["predictors"] != FEATURES:
        raise ValueError("Frozen 19-predictor policy mismatch.")

    train_ids = set(split["training_engine_ids"])
    validation_ids = set(split["validation_engine_ids"])

    if len(train_ids) != 80 or len(validation_ids) != 20:
        raise ValueError("Unexpected partition sizes.")
    if train_ids & validation_ids or train_ids | validation_ids != set(range(1, 101)):
        raise ValueError("Engine partition integrity failure.")

    assignments = cutoffs["assignments"]
    if [x["engine_id"] for x in assignments] != sorted(validation_ids):
        raise ValueError("Cutoff assignments do not match validation IDs.")

    df = pd.read_csv(SOURCE, sep=r"\s+", header=None, names=COLUMNS)

    if df.shape != (24720, 26):
        raise ValueError(f"Unexpected source shape: {df.shape}")
    if df.isna().any().any():
        raise ValueError("Missing values detected.")
    if not np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all():
        raise ValueError("Non-finite numeric values detected.")
    if df.duplicated(subset=["unit", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle observations detected.")

    failure_cycles = df.groupby("unit")["cycle"].max().astype(int)
    df["rul"] = (
        df["unit"].map(failure_cycles).astype(int) - df["cycle"].astype(int)
    )

    if (df["rul"] < 0).any():
        raise ValueError("Negative training RUL detected.")

    train = (
        df[df["unit"].isin(train_ids)]
        [["unit"] + FEATURES + ["rul"]]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )

    if train["unit"].nunique() != 80 or len(train) != 20074:
        raise ValueError("Unexpected training dataset dimensions.")

    for engine_id, group in train.groupby("unit", sort=True):
        if int(group.iloc[-1]["rul"]) != 0:
            raise ValueError(f"Final training RUL is not zero: engine {engine_id}")

    validation_rows = []
    for item in assignments:
        engine_id = int(item["engine_id"])
        cutoff_cycle = int(item["cutoff_cycle"])
        expected_rul = int(item["actual_rul"])
        match = df[
            (df["unit"] == engine_id) & (df["cycle"] == cutoff_cycle)
        ]

        if len(match) != 1:
            raise ValueError(f"Invalid cutoff row for engine {engine_id}")

        row = match.iloc[0]
        if int(row["rul"]) != expected_rul:
            raise ValueError(f"Validation RUL mismatch for engine {engine_id}")

        validation_rows.append(row[["unit"] + FEATURES + ["rul"]])

    validation = pd.DataFrame(validation_rows).reset_index(drop=True)

    if len(validation) != 20 or validation["unit"].nunique() != 20:
        raise ValueError("Unexpected validation dataset dimensions.")
    if set(validation["unit"].astype(int)) != validation_ids:
        raise ValueError("Validation engine IDs do not match frozen split.")

    train.to_csv(TRAIN_OUTPUT, index=False, compression="gzip", mode="x")
    validation.to_csv(
        VALIDATION_OUTPUT, index=False, compression="gzip", mode="x"
    )

    manifest = {
        "experiment": "MaintainIQ FD003",
        "status": "PREPARED_DATASETS",
        "source_file": "data/raw/extracted/train_FD003.txt",
        "source_sha256": source_hash,
        "split_artifact": "artifacts/fd003/validation_design/engine_split.json",
        "cutoff_artifact": "artifacts/fd003/validation_design/validation_cutoffs.json",
        "feature_policy": {
            "predictor_count": len(FEATURES),
            "predictors": FEATURES,
            "metadata_column": "unit",
            "target_column": "rul"
        },
        "target_definition": (
            "Uncapped RUL = engine failure cycle - current cycle"
        ),
        "training_dataset": {
            "file": "train_observations.csv.gz",
            "rows": len(train),
            "engines": int(train["unit"].nunique()),
            "sha256": sha256_file(TRAIN_OUTPUT)
        },
        "validation_dataset": {
            "file": "validation_cutoff.csv.gz",
            "rows": len(validation),
            "engines": int(validation["unit"].nunique()),
            "sha256": sha256_file(VALIDATION_OUTPUT),
            "one_observation_per_engine": True
        },
        "integrity_checks": {
            "missing_values": 0,
            "non_finite_values": 0,
            "duplicate_engine_cycle_rows": 0,
            "negative_training_rul": 0,
            "training_engines": 80,
            "validation_engines": 20,
            "engine_overlap": 0,
            "training_final_rul_zero": True,
            "validation_targets_match_frozen_cutoffs": True
        },
        "validation_policy": (
            "Exactly one frozen cutoff observation per validation engine; "
            "no observations after the cutoff are included."
        )
    }

    with MANIFEST_OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    saved = json.loads(MANIFEST_OUTPUT.read_text(encoding="utf-8"))
    if saved["feature_policy"]["predictor_count"] != 19:
        raise RuntimeError("Manifest predictor count verification failed.")
    if saved["training_dataset"]["rows"] != 20074:
        raise RuntimeError("Manifest training row count verification failed.")
    if saved["validation_dataset"]["rows"] != 20:
        raise RuntimeError("Manifest validation row count verification failed.")

    print("FD003 PREPARED DATASETS CREATED")
    print(f"Training rows: {len(train)}")
    print(f"Training engines: {train['unit'].nunique()}")
    print(f"Validation rows: {len(validation)}")
    print(f"Validation engines: {validation['unit'].nunique()}")
    print(f"Predictors: {len(FEATURES)}")
    print(f"Training SHA-256: {saved['training_dataset']['sha256']}")
    print(f"Validation SHA-256: {saved['validation_dataset']['sha256']}")
    print(f"Manifest: {MANIFEST_OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
