import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "raw" / "extracted" / "train_FD003.txt"
SPLIT = ROOT / "artifacts" / "fd003" / "validation_design" / "engine_split.json"
OUTPUT = ROOT / "artifacts" / "fd003" / "validation_design" / "validation_cutoffs.json"

EXPECTED_SHA256 = "2ABBE9968CC5E8EB091980F51B20F62BB4127336D3482CB52071D53BF23329E2"
SEED = 42
COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def main():
    for path in (SOURCE, SPLIT):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest().upper()
    if source_hash != EXPECTED_SHA256:
        raise ValueError("Training source SHA-256 mismatch.")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    if split.get("status") != "FROZEN_ENGINE_SPLIT":
        raise ValueError("The engine split is not frozen.")
    if split.get("source_sha256") != EXPECTED_SHA256:
        raise ValueError("Split artifact source hash mismatch.")

    validation_ids = sorted(split["validation_engine_ids"])
    if len(validation_ids) != 20 or len(set(validation_ids)) != 20:
        raise ValueError("Unexpected validation engine IDs.")

    df = pd.read_csv(
        SOURCE,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        usecols=["unit", "cycle"]
    )

    if df.isna().any().any():
        raise ValueError("Missing engine or cycle values detected.")

    if set(df["unit"].astype(int).unique()) != set(range(1, 101)):
        raise ValueError("Unexpected engine IDs in training source.")

    failure_cycles = (
        df.groupby("unit")["cycle"].max().astype(int).to_dict()
    )

    rng = np.random.default_rng(SEED)
    assignments = []

    for engine_id in validation_ids:
        failure_cycle = failure_cycles[int(engine_id)]
        lower = math.ceil(0.70 * failure_cycle)
        upper = math.floor(0.90 * failure_cycle)

        if lower > upper:
            raise ValueError(
                f"Invalid cutoff range for engine {engine_id}."
            )

        cutoff = int(rng.integers(lower, upper + 1))
        actual_rul = int(failure_cycle - cutoff)

        if not lower <= cutoff <= upper or actual_rul < 0:
            raise RuntimeError(
                f"Cutoff validation failed for engine {engine_id}."
            )

        assignments.append({
            "engine_id": int(engine_id),
            "failure_cycle": int(failure_cycle),
            "cutoff_lower_inclusive": int(lower),
            "cutoff_upper_inclusive": int(upper),
            "cutoff_cycle": cutoff,
            "actual_rul": actual_rul
        })

    artifact = {
        "experiment": "MaintainIQ FD003",
        "status": "FROZEN_VALIDATION_CUTOFFS",
        "dataset": "NASA C-MAPSS FD003",
        "source_file": "data/raw/extracted/train_FD003.txt",
        "source_sha256": source_hash,
        "engine_split_artifact": "artifacts/fd003/validation_design/engine_split.json",
        "cutoff_method": (
            "One integer cutoff per validation engine, uniformly sampled "
            "from ceil(0.70 * failure_cycle) through "
            "floor(0.90 * failure_cycle), inclusive"
        ),
        "random_seed": SEED,
        "rng": "NumPy default_rng(42), separate from engine split RNG",
        "processing_order": "Ascending validation engine ID",
        "validation_engine_count": len(assignments),
        "assignments": assignments
    }

    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")

    saved = json.loads(OUTPUT.read_text(encoding="utf-8"))
    if len(saved["assignments"]) != 20:
        raise RuntimeError("Saved cutoff count verification failed.")
    if [x["engine_id"] for x in saved["assignments"]] != validation_ids:
        raise RuntimeError("Saved cutoff engine order verification failed.")

    print("FD003 VALIDATION CUTOFFS CREATED AND VERIFIED")
    print(f"Source SHA-256: {source_hash}")
    print(f"Validation engines: {len(assignments)}")
    print(f"Random seed: {SEED}")
    print("Cutoff range: 70%-90%, inclusive")
    print(f"Artifact: {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
