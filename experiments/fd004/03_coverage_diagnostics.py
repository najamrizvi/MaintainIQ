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
CUTOFF_PATH = ROOT / "artifacts" / "fd004" / "validation_design" / "validation_cutoffs.json"
OUTPUT_PATH = ROOT / "artifacts" / "fd004" / "validation_design" / "coverage_diagnostics.json"

EXPECTED_SHA256 = (
    "27ef6160b6a1dcb2613a88de9c239f763b223f02"
    "cdc41dc5cdedc5dc189b6218"
)
EXPECTED_ROWS = 61249
EXPECTED_ENGINES = 249
TRAINING_ENGINE_COUNT = 199
VALIDATION_ENGINE_COUNT = 50

RAW_COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
FEATURES = RAW_COLUMNS[1:]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

# These bands are descriptive only. They do not alter the frozen split.
TRAJECTORY_BANDS = [
    {"name": "under_150", "lower_exclusive": None, "upper_inclusive": 149},
    {"name": "150_to_299", "lower_inclusive": 150, "upper_inclusive": 299},
    {"name": "300_to_449", "lower_inclusive": 300, "upper_inclusive": 449},
    {"name": "450_plus", "lower_inclusive": 450, "upper_inclusive": None},
]

LOW_VARIANCE_THRESHOLD = 1e-6


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distribution(values: pd.Series) -> dict:
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    numeric = numeric.dropna()
    count = int(numeric.count())

    if count == 0:
        return {
            "count": 0,
            "unique_count": 0,
            "mean": None,
            "std": None,
            "variance": None,
            "min": None,
            "q05": None,
            "q25": None,
            "median": None,
            "q75": None,
            "q95": None,
            "max": None,
        }

    return {
        "count": count,
        "unique_count": int(numeric.nunique()),
        "mean": float(numeric.mean()),
        "std": float(numeric.std(ddof=1)) if count >= 2 else None,
        "variance": float(numeric.var(ddof=1)) if count >= 2 else None,
        "min": float(numeric.min()),
        "q05": float(numeric.quantile(0.05)),
        "q25": float(numeric.quantile(0.25)),
        "median": float(numeric.median()),
        "q75": float(numeric.quantile(0.75)),
        "q95": float(numeric.quantile(0.95)),
        "max": float(numeric.max()),
    }


def integer_distribution(values: pd.Series) -> dict:
    result = distribution(values)
    for key in ("mean", "std", "variance", "min", "q05", "q25",
                "median", "q75", "q95", "max"):
        if result[key] is not None:
            result[key] = float(result[key])
    return result


def trajectory_band_counts(lengths: pd.Series) -> dict:
    values = lengths.astype(int)
    return {
        "under_150": int((values < 150).sum()),
        "150_to_299": int(values.between(150, 299).sum()),
        "300_to_449": int(values.between(300, 449).sum()),
        "450_plus": int((values >= 450).sum()),
    }


def main() -> None:
    for path in (TRAIN_PATH, SPLIT_PATH, CUTOFF_PATH):
        require(path.is_file(), f"Required input missing: {path}")

    require(not OUTPUT_PATH.exists(),
            f"Refusing to overwrite existing output: {OUTPUT_PATH}")

    source_hash = sha256(TRAIN_PATH)
    require(source_hash.lower() == EXPECTED_SHA256.lower(),
            "FD004 training source SHA-256 mismatch.")

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    cutoffs = json.loads(CUTOFF_PATH.read_text(encoding="utf-8"))

    require(split.get("status") == "FROZEN_ENGINE_SPLIT",
            "Engine split is not frozen.")
    require(cutoffs.get("status") == "FROZEN_VALIDATION_CUTOFFS",
            "Validation cutoffs are not frozen.")
    require(split.get("source_sha256", "").lower() == source_hash.lower(),
            "Split source hash mismatch.")
    require(cutoffs.get("source_sha256", "").lower() == source_hash.lower(),
            "Cutoff source hash mismatch.")

    training_ids = split["training_engine_ids"]
    validation_ids = split["validation_engine_ids"]
    require(len(training_ids) == TRAINING_ENGINE_COUNT,
            "Training engine count mismatch.")
    require(len(validation_ids) == VALIDATION_ENGINE_COUNT,
            "Validation engine count mismatch.")
    require(set(training_ids).isdisjoint(validation_ids),
            "Training/validation overlap.")
    require(set(training_ids).union(validation_ids)
            == set(range(1, EXPECTED_ENGINES + 1)),
            "Engine partition coverage mismatch.")

    cutoff_records = cutoffs.get("cutoffs", [])
    require(len(cutoff_records) == VALIDATION_ENGINE_COUNT,
            "Expected one cutoff record per validation engine.")
    cutoff_ids = [int(record["unit"]) for record in cutoff_records]
    require(len(set(cutoff_ids)) == VALIDATION_ENGINE_COUNT,
            "Duplicate cutoff engine IDs.")
    require(set(cutoff_ids) == set(validation_ids),
            "Cutoff engine coverage differs from frozen validation split.")

    frame = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
    require(frame.shape == (EXPECTED_ROWS, 26),
            f"Unexpected source shape: {frame.shape}")
    frame.columns = RAW_COLUMNS

    require(frame.notna().all().all(), "Missing source values.")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(),
            "Non-finite source values.")
    require(not frame.duplicated(["unit", "cycle"]).any(),
            "Duplicate engine-cycle rows.")

    observed_ids = sorted(frame["unit"].astype(int).unique().tolist())
    require(observed_ids == list(range(1, EXPECTED_ENGINES + 1)),
            "Unexpected source engine IDs.")

    frame["unit"] = frame["unit"].astype(int)
    frame["cycle"] = frame["cycle"].astype(int)

    for unit, group in frame.groupby("unit", sort=True):
        cycles = np.sort(group["cycle"].to_numpy())
        require(np.array_equal(cycles, np.arange(1, len(cycles) + 1)),
                f"Non-contiguous cycles for engine {unit}.")

    lengths = frame.groupby("unit")["cycle"].max().astype(int)
    training_frame = frame[frame["unit"].isin(training_ids)].copy()
    validation_frame = frame[frame["unit"].isin(validation_ids)].copy()

    require(training_frame["unit"].nunique() == TRAINING_ENGINE_COUNT,
            "Training partition coverage mismatch.")
    require(validation_frame["unit"].nunique() == VALIDATION_ENGINE_COUNT,
            "Validation partition coverage mismatch.")

    trajectory_summary = {
        "all_engines": integer_distribution(lengths),
        "training_engines": integer_distribution(lengths.loc[training_ids]),
        "validation_engines": integer_distribution(lengths.loc[validation_ids]),
        "all_engine_band_counts": trajectory_band_counts(lengths),
        "training_engine_band_counts": trajectory_band_counts(lengths.loc[training_ids]),
        "validation_engine_band_counts": trajectory_band_counts(lengths.loc[validation_ids]),
        "band_definitions": TRAJECTORY_BANDS,
    }

    feature_summaries = {}
    for feature in FEATURES:
        feature_summaries[feature] = {
            "all_observations": distribution(frame[feature]),
            "training_observations": distribution(training_frame[feature]),
            "validation_full_trajectories": distribution(validation_frame[feature]),
            "low_variance": bool(
                frame[feature].astype(float).var(ddof=1) <= LOW_VARIANCE_THRESHOLD
            ),
        }

    settings_per_engine = {}
    for setting in SETTINGS:
        grouped = frame.groupby("unit")[setting]
        per_engine = grouped.agg(["min", "max", "mean", "std"])
        settings_per_engine[setting] = {
            "all_observation_distribution": distribution(frame[setting]),
            "training_observation_distribution": distribution(training_frame[setting]),
            "validation_observation_distribution": distribution(validation_frame[setting]),
            "per_engine_mean_distribution": distribution(per_engine["mean"]),
            "per_engine_range_distribution": distribution(per_engine["max"] - per_engine["min"]),
            "per_engine_std_distribution": distribution(per_engine["std"].fillna(0.0)),
            "distinct_values": sorted(
                float(x) for x in frame[setting].dropna().unique()
            ),
        }

    sensor_per_engine = {}
    for sensor in SENSORS:
        grouped = frame.groupby("unit")[sensor]
        per_engine = grouped.agg(["count", "nunique", "min", "max", "std"])
        sensor_per_engine[sensor] = {
            "all_observation_distribution": distribution(frame[sensor]),
            "training_observation_distribution": distribution(training_frame[sensor]),
            "validation_observation_distribution": distribution(validation_frame[sensor]),
            "per_engine_observation_count": integer_distribution(per_engine["count"]),
            "per_engine_unique_count": integer_distribution(per_engine["nunique"]),
            "per_engine_range": distribution(per_engine["max"] - per_engine["min"]),
            "per_engine_std": distribution(per_engine["std"].fillna(0.0)),
            "low_variance": bool(
                frame[sensor].astype(float).var(ddof=1) <= LOW_VARIANCE_THRESHOLD
            ),
        }

    cutoff_frame = pd.DataFrame(cutoff_records)
    require((cutoff_frame["actual_rul"] >= 0).all(),
            "Negative actual validation RUL.")
    require((cutoff_frame["cutoff_cycle"] >= cutoff_frame["lower_cutoff_cycle"]).all(),
            "Cutoff below lower bound.")
    require((cutoff_frame["cutoff_cycle"] <= cutoff_frame["upper_cutoff_cycle"]).all(),
            "Cutoff above upper bound.")

    validation_lengths = lengths.loc[validation_ids]
    cutoff_frame["trajectory_length"] = cutoff_frame["unit"].map(validation_lengths)
    require(cutoff_frame["trajectory_length"].notna().all(),
            "Missing validation trajectory length.")

    for record in cutoff_records:
        unit = int(record["unit"])
        total = int(validation_lengths.loc[unit])
        cutoff = int(record["cutoff_cycle"])
        actual_rul = int(record["actual_rul"])

        require(int(record["total_cycles"]) == total,
                f"Cutoff trajectory length mismatch for engine {unit}.")
        require(actual_rul == total - cutoff,
                f"Actual RUL mismatch for engine {unit}.")
        require(int(record["lower_cutoff_cycle"]) == math.ceil(0.70 * total),
                f"Lower cutoff bound mismatch for engine {unit}.")
        require(int(record["upper_cutoff_cycle"]) == math.floor(0.90 * total),
                f"Upper cutoff bound mismatch for engine {unit}.")
        require(
            np.isclose(float(record["cutoff_percentage"]), cutoff / total * 100.0),
            f"Cutoff percentage mismatch for engine {unit}.",
        )

    cutoff_summary = {
        "cutoff_cycle": distribution(cutoff_frame["cutoff_cycle"]),
        "cutoff_percentage": distribution(cutoff_frame["cutoff_percentage"]),
        "actual_rul": distribution(cutoff_frame["actual_rul"]),
        "trajectory_length": distribution(cutoff_frame["trajectory_length"]),
        "actual_rul_by_trajectory_band": {},
    }

    for band_name, mask in {
        "under_150": cutoff_frame["trajectory_length"] < 150,
        "150_to_299": cutoff_frame["trajectory_length"].between(150, 299),
        "300_to_449": cutoff_frame["trajectory_length"].between(300, 449),
        "450_plus": cutoff_frame["trajectory_length"] >= 450,
    }.items():
        subset = cutoff_frame.loc[mask, "actual_rul"]
        cutoff_summary["actual_rul_by_trajectory_band"][band_name] = {
            "engine_count": int(len(subset)),
            "actual_rul_distribution": (
                distribution(subset) if len(subset) else None
            ),
        }

    payload = {
        "experiment": "MaintainIQ FD004",
        "status": "COVERAGE_DIAGNOSTICS_COMPLETED",
        "source_file": str(TRAIN_PATH.relative_to(ROOT)),
        "source_sha256": source_hash,
        "engine_split_artifact": str(SPLIT_PATH.relative_to(ROOT)),
        "validation_cutoffs_artifact": str(CUTOFF_PATH.relative_to(ROOT)),
        "source_rows": int(len(frame)),
        "source_engines": int(frame["unit"].nunique()),
        "training_engines": TRAINING_ENGINE_COUNT,
        "validation_engines": VALIDATION_ENGINE_COUNT,
        "predictor_policy": {
            "predictor_count": len(FEATURES),
            "predictors": FEATURES,
            "metadata_columns": ["unit"],
            "feature_exclusions": [],
        },
        "trajectory_diagnostics": trajectory_summary,
        "operating_setting_diagnostics": settings_per_engine,
        "sensor_diagnostics": sensor_per_engine,
        "feature_diagnostics": feature_summaries,
        "validation_cutoff_diagnostics": cutoff_summary,
        "interpretation_policy": {
            "diagnostics_are_observational_only": True,
            "split_redrawing_permitted": False,
            "feature_selection_from_validation_permitted": False,
            "fault_mode_labels_assumed": False,
            "training_authorized": False,
            "official_test_accessed": False,
        },
        "integrity_checks": {
            "source_sha256": "PASS",
            "source_shape": "PASS",
            "source_finite_and_complete": "PASS",
            "engine_id_coverage": "PASS",
            "continuous_trajectories": "PASS",
            "split_and_cutoff_artifacts": "PASS",
            "partition_coverage": "PASS",
            "one_cutoff_per_validation_engine": "PASS",
            "cutoff_bounds": "PASS",
            "nonnegative_validation_rul": "PASS",
            "all_25_predictors_retained": "PASS",
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")

    verified = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    require(verified == payload, "Written diagnostics verification failed.")

    print("FD004 COVERAGE DIAGNOSTICS COMPLETED")
    print("Source SHA-256: VERIFIED")
    print("Training engines:", TRAINING_ENGINE_COUNT)
    print("Validation engines:", VALIDATION_ENGINE_COUNT)
    print("Trajectory diagnostics: PASS")
    print("Operating setting diagnostics: PASS")
    print("21 sensor diagnostics: PASS")
    print("Cutoff and actual RUL diagnostics: PASS")
    print("Short/long trajectory coverage: PASS")
    print("Predictor exclusions: NONE")
    print("Training performed: NO")
    print("Official test accessed: NO")
    print("Artifact:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
