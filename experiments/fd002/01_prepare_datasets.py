import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = ROOT / "data/raw/extracted/train_FD002.txt"
SPEC_FILE = ROOT / "FD002_EXPERIMENT_SPEC_DRAFT.md"

DESIGN_DIR = ROOT / "artifacts/fd002/validation_design"
SPLIT_FILE = DESIGN_DIR / "engine_split.json"
CUTOFF_FILE = DESIGN_DIR / "validation_cutoffs.json"
COVERAGE_FILE = DESIGN_DIR / "operating_condition_coverage.json"

OUTPUT_DIR = ROOT / "artifacts/fd002/prepared"

COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

DATA_COLUMNS = COLUMNS
FEATURE_COLUMNS = COLUMNS[1:]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print("FD002 DATASET PREPARATION")
    print("=" * 55)

    # Verify approved protocol.
    spec_text = SPEC_FILE.read_text(encoding="utf-8-sig")

    require(
        "Approval status: APPROVED" in spec_text
        and "Approval date: 2026-11-28" in spec_text
        and "Model training is NOT yet authorized" in spec_text,
        "Approved specification or training restriction not verified."
    )

    # Load frozen design artifacts.
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    cutoffs = json.loads(CUTOFF_FILE.read_text(encoding="utf-8"))
    coverage = json.loads(COVERAGE_FILE.read_text(encoding="utf-8"))

    require(split["status"] == "FROZEN_ENGINE_SPLIT",
            "Engine split is not frozen.")
    require(cutoffs["status"] == "FROZEN_VALIDATION_CUTOFFS",
            "Validation cutoffs are not frozen.")
    require(coverage["status"] == "COVERAGE_DIAGNOSTICS_RECORDED",
            "Coverage diagnostics are not recorded.")
    require(coverage["all_structural_checks_pass"] is True,
            "Coverage structural checks did not all pass.")

    # Verify source and artifact relationships.
    source_hash = sha256(RAW_FILE)
    split_hash = sha256(SPLIT_FILE)

    require(source_hash == split["source_sha256"],
            "Raw training source SHA-256 mismatch.")
    require(source_hash == cutoffs["training_source_sha256"],
            "Cutoff source SHA-256 mismatch.")
    require(source_hash == coverage["source_sha256"],
            "Coverage source SHA-256 mismatch.")
    require(split_hash == cutoffs["split_artifact_sha256"],
            "Frozen split SHA-256 mismatch.")

    # Read only the official FD002 TRAINING file.
    raw = pd.read_csv(
        RAW_FILE,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    require(raw.shape == (53759, 26),
            f"Unexpected FD002 training shape: {raw.shape}")
    require(raw.isna().sum().sum() == 0,
            "Missing values found in raw training data.")
    require(np.isfinite(raw.to_numpy(dtype=float)).all(),
            "Non-finite values found in raw training data.")

    raw["unit"] = raw["unit"].astype(int)
    raw["cycle"] = raw["cycle"].astype(int)

    require(raw["unit"].nunique() == 260,
            "Expected 260 training engines.")
    require(not raw.duplicated(["unit", "cycle"]).any(),
            "Duplicate engine-cycle rows found.")

    # Verify frozen engine assignments.
    training_ids = split["training_engine_ids"]
    validation_ids = split["validation_engine_ids"]

    require(len(training_ids) == 208,
            "Expected 208 training engine IDs.")
    require(len(validation_ids) == 52,
            "Expected 52 validation engine IDs.")
    require(not (set(training_ids) & set(validation_ids)),
            "Training and validation engine IDs overlap.")
    require(
        set(training_ids) | set(validation_ids)
        == set(raw["unit"].unique()),
        "Frozen split does not cover exactly the raw training engines."
    )

    # Verify exact frozen validation cutoff assignments.
    assignments = pd.DataFrame(cutoffs["assignments"])

    require(len(assignments) == 52,
            "Expected exactly 52 cutoff assignments.")
    require(assignments["engine_id"].is_unique,
            "Duplicate validation cutoff engine IDs.")
    require(set(assignments["engine_id"]) == set(validation_ids),
            "Cutoff assignments do not match frozen validation IDs.")

    require(
        (
            assignments["selected_cutoff"]
            >= assignments["cutoff_lower_inclusive"]
        ).all()
        and
        (
            assignments["selected_cutoff"]
            <= assignments["cutoff_upper_inclusive"]
        ).all(),
        "A selected cutoff is outside its frozen bounds."
    )

    require(
        (
            assignments["target_rul"]
            == assignments["failure_cycle"]
            - assignments["selected_cutoff"]
        ).all(),
        "Frozen cutoff targets are inconsistent."
    )

    observed_failure_cycles = (
        raw[raw["unit"].isin(validation_ids)]
        .groupby("unit")["cycle"]
        .max()
        .sort_index()
    )

    expected_failure_cycles = (
        assignments.set_index("engine_id")["failure_cycle"]
        .sort_index()
    )

    require(
        observed_failure_cycles.index.equals(
            expected_failure_cycles.index
        )
        and np.array_equal(
            observed_failure_cycles.to_numpy(dtype=int),
            expected_failure_cycles.to_numpy(dtype=int)
        ),
        "Frozen failure cycles do not match source trajectories."
    )

    # Separate complete training-engine trajectories.
    training = raw[raw["unit"].isin(training_ids)].copy()

    training["RUL"] = (
        training.groupby("unit")["cycle"].transform("max")
        - training["cycle"]
    )

    require(training["RUL"].ge(0).all(),
            "Negative training RUL encountered.")

    # Retain one observation count per training engine.
    engine_counts = (
        training.groupby("unit")
        .size()
        .rename("training_row_count")
        .reset_index()
        .sort_values("unit")
        .reset_index(drop=True)
    )

    require(len(engine_counts) == 208,
            "Training engine row-count table is incomplete.")

    # Select exactly the frozen point-in-time validation rows.
    validation = raw[raw["unit"].isin(validation_ids)]

    cutoff_lookup = assignments.rename(columns={
        "engine_id": "unit",
        "selected_cutoff": "cutoff_cycle"
    })

    validation_rows = validation.merge(
        cutoff_lookup[["unit", "cutoff_cycle", "target_rul"]],
        left_on=["unit", "cycle"],
        right_on=["unit", "cutoff_cycle"],
        how="inner",
        validate="one_to_one"
    )

    require(len(validation_rows) == 52,
            "Could not locate exactly 52 frozen cutoff observations.")
    require(validation_rows["unit"].is_unique,
            "Validation contains multiple rows for an engine.")
    require(
        set(validation_rows["unit"]) == set(validation_ids),
        "Validation cutoff rows do not cover all validation engines."
    )

    # Construct the five approved prepared datasets.
    training_features = (
        training[DATA_COLUMNS]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )

    training_targets = (
        training[["unit", "cycle", "RUL"]]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )

    validation_features = (
        validation_rows[DATA_COLUMNS]
        .sort_values("unit")
        .reset_index(drop=True)
    )

    validation_targets = (
        validation_rows[["unit", "cycle", "target_rul"]]
        .rename(columns={
            "cycle": "cutoff_cycle",
            "target_rul": "ground_truth_rul"
        })
        .sort_values("unit")
        .reset_index(drop=True)
    )

    require(len(training_features) == 43083,
            "Unexpected training observation count.")
    require(len(validation_features) == 52,
            "Unexpected validation observation count.")
    require(
        training_features[["unit", "cycle"]].equals(
            training_targets[["unit", "cycle"]]
        ),
        "Training feature and target engine-cycle alignment failed."
    )

    expected_training_rul = (
        training_features.groupby("unit")["cycle"].transform("max")
        - training_features["cycle"]
    ).to_numpy(dtype=int)

    require(
        np.array_equal(
            training_targets["RUL"].to_numpy(dtype=int),
            expected_training_rul
        ),
        "Training RUL values do not match per-engine cycle maxima."
    )

    require(
        (validation_features["cycle"].to_numpy()
         == validation_targets["cutoff_cycle"].to_numpy()).all(),
        "Validation feature and target cutoff cycles are misaligned."
    )

    require(
        np.isfinite(training_features.to_numpy(dtype=float)).all()
        and np.isfinite(validation_features.to_numpy(dtype=float)).all(),
        "Non-finite prepared features found."
    )

    require(
        not (set(training_features["unit"])
             & set(validation_features["unit"])),
        "Engine leakage detected between prepared partitions."
    )

    # Do not overwrite existing prepared artifacts.
    outputs = {
        "training_features.csv": training_features,
        "training_targets.csv": training_targets,
        "training_engine_row_counts.csv": engine_counts,
        "validation_features.csv": validation_features,
        "validation_targets.csv": validation_targets,
    }

    require(not OUTPUT_DIR.exists(),
            "Prepared output directory already exists; refusing to overwrite.")

    OUTPUT_DIR.mkdir(parents=True)

    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    manifest = {
        "experiment": "MaintainIQ FD002",
        "status": "DATASETS_PREPARED_NOT_TRAINED",
        "source_file": str(RAW_FILE.relative_to(ROOT)),
        "source_sha256": source_hash,
        "split_artifact_sha256": split_hash,
        "cutoff_artifact_sha256": sha256(CUTOFF_FILE),
        "coverage_artifact_sha256": sha256(COVERAGE_FILE),
        "training_engine_count": 208,
        "validation_engine_count": 52,
        "training_observation_count": len(training_features),
        "validation_observation_count": len(validation_features),
        "id_column": "unit",
        "predictor_columns": FEATURE_COLUMNS,
        "training_target": "uncapped per-engine maximum cycle minus current cycle",
        "validation_target": "frozen failure cycle minus frozen cutoff cycle",
        "training_weighting": "observation-weighted",
        "validation_weighting": "one equally weighted prediction per engine",
        "training_engine_row_counts": {
            str(row.unit): int(row.training_row_count)
            for row in engine_counts.itertuples(index=False)
        },
        "outputs": {
            filename: {
                "rows": len(frame),
                "sha256": sha256(OUTPUT_DIR / filename)
            }
            for filename, frame in outputs.items()
        },
        "official_test_accessed": False,
        "model_training_performed": False,
        "hyperparameter_tuning_performed": False
    }

    manifest_path = OUTPUT_DIR / "preparation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("\nDATASET PREPARATION COMPLETED")
    print("Training engines:", 208)
    print("Training observations:", len(training_features))
    print("Validation engines:", len(validation_features))
    print("Predictor count:", len(FEATURE_COLUMNS))
    print("Training engine counts:", len(engine_counts))
    print("Manifest:", manifest_path.relative_to(ROOT))
    print("Raw source SHA-256: VERIFIED")
    print("Frozen split and cutoff relationships: VERIFIED")
    print("Official test accessed: False")
    print("Model training performed: False")


if __name__ == "__main__":
    main()
