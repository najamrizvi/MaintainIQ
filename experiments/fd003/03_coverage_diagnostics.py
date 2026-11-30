import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "raw" / "extracted" / "train_FD003.txt"
SPLIT = ROOT / "artifacts" / "fd003" / "validation_design" / "engine_split.json"
CUTOFFS = ROOT / "artifacts" / "fd003" / "validation_design" / "validation_cutoffs.json"
OUTPUT = ROOT / "artifacts" / "fd003" / "validation_design" / "trajectory_and_sensor_coverage.json"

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

def numeric_summary(series):
    values = series.astype(float)
    return {
        "count": int(values.count()),
        "unique_count": int(values.nunique(dropna=False)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "q05": float(values.quantile(0.05)),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "q75": float(values.quantile(0.75)),
        "q95": float(values.quantile(0.95)),
        "max": float(values.max()),
        "low_cardinality_le_10": bool(values.nunique() <= 10)
    }

def trajectory_summary(frame):
    lengths = frame.groupby("unit")["cycle"].max().astype(int)
    values = lengths.astype(float)
    return {
        "engine_count": int(len(lengths)),
        "observation_count": int(len(frame)),
        "min": int(values.min()),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "q75": float(values.quantile(0.75)),
        "max": int(values.max()),
        "std": float(values.std(ddof=1))
    }

def feature_summaries(frame):
    return {
        feature: numeric_summary(frame[feature])
        for feature in FEATURES
    }

def standardized_mean_difference(reference, comparison):
    a = reference.astype(float)
    b = comparison.astype(float)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    if not np.isfinite(pooled) or pooled == 0:
        return None
    return float((b.mean() - a.mean()) / pooled)

def main():
    for path in (SOURCE, SPLIT, CUTOFFS):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest().upper()
    if source_hash != EXPECTED_SHA256:
        raise ValueError("Training source SHA-256 mismatch.")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    cutoffs = json.loads(CUTOFFS.read_text(encoding="utf-8"))

    if split.get("status") != "FROZEN_ENGINE_SPLIT":
        raise ValueError("Engine split is not frozen.")
    if cutoffs.get("status") != "FROZEN_VALIDATION_CUTOFFS":
        raise ValueError("Validation cutoffs are not frozen.")
    if cutoffs.get("source_sha256") != source_hash:
        raise ValueError("Cutoff artifact source hash mismatch.")

    train_ids = set(split["training_engine_ids"])
    validation_ids = set(split["validation_engine_ids"])

    if len(train_ids) != 80 or len(validation_ids) != 20:
        raise ValueError("Unexpected engine partition sizes.")
    if train_ids & validation_ids or train_ids | validation_ids != set(range(1, 101)):
        raise ValueError("Engine partition integrity check failed.")

    if split["feature_policy"]["predictors"] != FEATURES:
        raise ValueError("Frozen predictor policy does not match this diagnostic.")

    df = pd.read_csv(SOURCE, sep=r"\s+", header=None, names=COLUMNS)

    if df.shape != (24720, 26):
        raise ValueError(f"Unexpected source shape: {df.shape}")
    if df.isna().any().any():
        raise ValueError("Missing values detected.")
    if df.duplicated(subset=["unit", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle observations detected.")

    train = df[df["unit"].isin(train_ids)].copy()
    validation = df[df["unit"].isin(validation_ids)].copy()

    cutoff_rows = []
    for item in cutoffs["assignments"]:
        engine_id = int(item["engine_id"])
        cutoff_cycle = int(item["cutoff_cycle"])
        match = validation[
            (validation["unit"] == engine_id)
            & (validation["cycle"] == cutoff_cycle)
        ]
        if len(match) != 1:
            raise ValueError(
                f"Expected exactly one cutoff row for engine {engine_id}."
            )
        cutoff_rows.append(match)

    validation_cutoff = pd.concat(cutoff_rows, ignore_index=True)

    if len(cutoff_rows) != 20 or validation_cutoff["unit"].nunique() != 20:
        raise ValueError("Validation cutoff observation count is incorrect.")

    groups = {
        "training_full_trajectories": train,
        "validation_full_trajectories": validation,
        "validation_cutoff_observations": validation_cutoff
    }

    feature_coverage = {
        name: feature_summaries(frame)
        for name, frame in groups.items()
    }

    comparisons = {}
    for comparison_name, comparison_frame in (
        ("validation_full_vs_training_full", validation),
        ("validation_cutoff_vs_training_full", validation_cutoff)
    ):
        comparisons[comparison_name] = {
            feature: standardized_mean_difference(
                train[feature], comparison_frame[feature]
            )
            for feature in FEATURES
        }

    artifact = {
        "experiment": "MaintainIQ FD003",
        "status": "DESCRIPTIVE_COVERAGE_DIAGNOSTICS",
        "interpretation_policy": (
            "Descriptive diagnostics only. Do not use these results to "
            "redraw the frozen split, alter cutoffs, select predictors, "
            "or tune models."
        ),
        "source_file": "data/raw/extracted/train_FD003.txt",
        "source_sha256": source_hash,
        "split_artifact": "artifacts/fd003/validation_design/engine_split.json",
        "cutoff_artifact": "artifacts/fd003/validation_design/validation_cutoffs.json",
        "predictor_count": len(FEATURES),
        "predictors": FEATURES,
        "trajectory_lengths": {
            "training_full_trajectories": trajectory_summary(train),
            "validation_full_trajectories": trajectory_summary(validation)
        },
        "feature_coverage": feature_coverage,
        "standardized_mean_differences": comparisons,
        "integrity_checks": {
            "source_shape": list(df.shape),
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_engine_cycle_rows": int(
                df.duplicated(subset=["unit", "cycle"]).sum()
            ),
            "training_engine_count": int(train["unit"].nunique()),
            "validation_engine_count": int(validation["unit"].nunique()),
            "validation_cutoff_observation_count": int(len(validation_cutoff))
        }
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")

    saved = json.loads(OUTPUT.read_text(encoding="utf-8"))
    if saved["source_sha256"] != EXPECTED_SHA256:
        raise RuntimeError("Saved diagnostic source hash verification failed.")
    if saved["predictor_count"] != 19:
        raise RuntimeError("Saved predictor count verification failed.")
    if saved["integrity_checks"]["validation_cutoff_observation_count"] != 20:
        raise RuntimeError("Saved cutoff observation count verification failed.")

    print("FD003 COVERAGE DIAGNOSTICS CREATED AND VERIFIED")
    print(f"Training observations: {len(train)}")
    print(f"Validation observations: {len(validation)}")
    print(f"Validation cutoff observations: {len(validation_cutoff)}")
    print(f"Predictors analyzed: {len(FEATURES)}")
    print(f"Source SHA-256: {source_hash}")
    print(f"Artifact: {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
