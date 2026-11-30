import json
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
MANIFEST_PATH = ROOT / "artifacts/fd001/split_manifest.json"
SOURCE_PATH = ROOT / "data/raw/extracted/train_FD001.txt"
OUTPUT_DIR = ROOT / "artifacts/fd001/prepared"

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

columns = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

excluded_sensors = [
    "sensor_1", "sensor_5", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19"
]

predictor_columns = [
    "cycle",
    "setting_1", "setting_2", "setting_3",
] + [
    f"sensor_{i}" for i in range(1, 22)
    if f"sensor_{i}" not in excluded_sensors
]

source_hash = hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()
if source_hash != manifest["source_sha256"]:
    raise ValueError("Source file hash does not match the verified split manifest.")

data = pd.read_csv(
    SOURCE_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)

training_ids = manifest["training_engine_ids"]
validation_ids = manifest["validation_engine_ids"]

if set(training_ids) & set(validation_ids):
    raise ValueError("Training and validation engines overlap.")

# Training partition and uncapped RUL targets.
training = data[data["unit"].isin(training_ids)].copy()
training["RUL"] = (
    training.groupby("unit")["cycle"].transform("max")
    - training["cycle"]
)

training_features = training[["unit"] + predictor_columns].copy()
training_targets = training[["unit", "cycle", "RUL"]].copy()

# One visible observation at each frozen validation cutoff.
validation_rows = []
validation_labels = []

for engine_id in sorted(validation_ids):
    item = manifest["validation_engines"][str(engine_id)]
    cutoff = item["cutoff_cycle"]

    visible = data[
        (data["unit"] == engine_id)
        & (data["cycle"] == cutoff)
    ]

    if len(visible) != 1:
        raise ValueError(
            f"Expected exactly one cutoff observation for engine {engine_id}; "
            f"found {len(visible)}."
        )

    row = visible.iloc[0]
    validation_rows.append(row[["unit"] + predictor_columns].to_dict())

    validation_labels.append({
        "unit": engine_id,
        "cutoff_cycle": cutoff,
        "ground_truth_rul": item["ground_truth_rul"]
    })

validation_features = pd.DataFrame(validation_rows)
validation_targets = pd.DataFrame(validation_labels)

# Integrity checks before writing.
if len(training_features) != 16561:
    raise ValueError("Unexpected training feature row count.")

if len(validation_features) != 20 or len(validation_targets) != 20:
    raise ValueError("Validation dataset must contain exactly 20 engines.")

if not (training_targets["RUL"] >= 0).all():
    raise ValueError("Training RUL contains negative values.")

if not (validation_targets["ground_truth_rul"] > 0).all():
    raise ValueError("Validation RUL must be positive.")

if training_features["unit"].nunique() != 80:
    raise ValueError("Unexpected number of training engines.")

if validation_features["unit"].nunique() != 20:
    raise ValueError("Unexpected number of validation engines.")

if list(training_features.columns) != ["unit"] + predictor_columns:
    raise ValueError("Unexpected training feature columns.")

if list(validation_features.columns) != ["unit"] + predictor_columns:
    raise ValueError("Unexpected validation feature columns.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

outputs = {
    "training_features.csv": training_features,
    "training_targets.csv": training_targets,
    "validation_features.csv": validation_features,
    "validation_targets.csv": validation_targets,
}

for filename, frame in outputs.items():
    frame.to_csv(OUTPUT_DIR / filename, index=False)

file_hashes = {
    filename: hashlib.sha256((OUTPUT_DIR / filename).read_bytes()).hexdigest()
    for filename in outputs
}

metadata = {
    "experiment": "MaintainIQ FD001",
    "status": "PREPARED_NOT_TRAINED",
    "source_file": str(SOURCE_PATH.relative_to(ROOT)),
    "source_sha256": source_hash,
    "training_engine_count": 80,
    "training_observation_count": len(training_features),
    "validation_engine_count": 20,
    "validation_observation_count": len(validation_features),
    "target": "uncapped RUL in cycles",
    "training_target_definition": "Engine failure cycle minus observation cycle",
    "validation_target_definition": "Ground-truth failure cycle minus frozen cutoff cycle",
    "validation_cutoffs_from_verified_manifest": True,
    "excluded_constant_sensors": excluded_sensors,
    "retained_sensor_6": True,
    "engine_identifier": "unit (traceability only; never a predictor)",
    "predictor_columns": predictor_columns,
    "official_test_data_accessed": False,
    "model_training_started": False,
    "output_sha256": file_hashes
}

metadata_path = OUTPUT_DIR / "preparation_metadata.json"
metadata_path.write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("MaintainIQ FD001 datasets prepared successfully.")
print("\nTraining features:", training_features.shape)
print("Training targets:", training_targets.shape)
print("Validation features:", validation_features.shape)
print("Validation targets:", validation_targets.shape)
print("\nPredictor columns:", len(predictor_columns))
print("Excluded sensors:", excluded_sensors)
print("Training RUL range:",
      int(training_targets["RUL"].min()),
      "to",
      int(training_targets["RUL"].max()))
print("Validation RUL range:",
      int(validation_targets["ground_truth_rul"].min()),
      "to",
      int(validation_targets["ground_truth_rul"].max()))
print("\nOutput directory:", OUTPUT_DIR)
print("Official test accessed: False")
print("Model training started: False")
print("Metadata:", metadata_path)
