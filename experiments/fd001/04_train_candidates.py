import json
import hashlib
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
DATA_DIR = ROOT / "artifacts/fd001/prepared"
MODEL_DIR = ROOT / "artifacts/fd001/models"
OUTPUT_DIR = ROOT / "artifacts/fd001/candidate_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load only the prepared training and validation datasets.
X_train_df = pd.read_csv(DATA_DIR / "training_features.csv")
y_train_df = pd.read_csv(DATA_DIR / "training_targets.csv")
X_val_df = pd.read_csv(DATA_DIR / "validation_features.csv")
y_val_df = pd.read_csv(DATA_DIR / "validation_targets.csv")

for frame in (X_train_df, y_train_df, X_val_df, y_val_df):
    frame["unit"] = frame["unit"].astype(int)

feature_columns = [
    column for column in X_train_df.columns if column != "unit"
]

if feature_columns != [
    column for column in X_val_df.columns if column != "unit"
]:
    raise ValueError("Training and validation feature columns differ.")

if not X_train_df[["unit", "cycle"]].equals(
    y_train_df[["unit", "cycle"]]
):
    raise ValueError("Training features and targets are misaligned.")

if set(X_train_df.unit) & set(X_val_df.unit):
    raise ValueError("Training and validation engines overlap.")

if len(X_val_df) != 20:
    raise ValueError("Expected exactly 20 validation observations.")

X_train = X_train_df[feature_columns]
y_train = y_train_df["RUL"].to_numpy(dtype=float)

X_val = X_val_df[feature_columns]
y_val_df = X_val_df[["unit", "cycle"]].merge(
    y_val_df[["unit", "ground_truth_rul"]],
    on="unit",
    validate="one_to_one"
).sort_values("unit").reset_index(drop=True)

# Keep validation feature and label order aligned.
X_val = X_val_df.sort_values("unit")[feature_columns].reset_index(drop=True)
y_val = y_val_df["ground_truth_rul"].to_numpy(dtype=float)

def calculate_metrics(actual, predicted):
    errors = predicted - actual

    # NASA asymmetric scoring function.
    penalties = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0
    )

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "NASA_score_sum": float(np.sum(penalties)),
        "NASA_score_mean": float(np.mean(penalties))
    }

models = {
    "linear_regression": {
        "estimator": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "configuration": {
            "preprocessing": "StandardScaler fitted on training partition only",
            "estimator": "LinearRegression",
            "hyperparameters": "scikit-learn defaults"
        }
    },
    "random_forest": {
        "estimator": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=1
        ),
        "configuration": {
            "estimator": "RandomForestRegressor",
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": 0.8,
            "random_state": 42,
            "n_jobs": 1
        }
    },
    "gradient_boosting": {
        "estimator": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=5,
            loss="squared_error",
            random_state=42
        ),
        "configuration": {
            "estimator": "GradientBoostingRegressor",
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "loss": "squared_error",
            "random_state": 42
        }
    }
}

results = {}
prediction_frames = []
model_hashes = {}

print("Starting controlled FD001 candidate experiment.")
print("Training observations:", len(X_train))
print("Validation observations:", len(X_val))
print("Predictor count:", len(feature_columns))
print("Candidate models:", len(models))

for name, specification in models.items():
    print(f"\nTraining {name}...")

    estimator = specification["estimator"]
    estimator.fit(X_train, y_train)

    predictions = estimator.predict(X_val)

    if not np.isfinite(predictions).all():
        raise ValueError(f"{name} produced non-finite predictions.")

    metrics = calculate_metrics(y_val, predictions)

    model_path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(estimator, model_path)

    model_hashes[name] = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    results[name] = {
        "configuration": specification["configuration"],
        "metrics": metrics,
        "model_file": str(model_path.relative_to(ROOT)),
        "model_sha256": model_hashes[name]
    }

    prediction_frames.append(pd.DataFrame({
        "unit": y_val_df["unit"],
        "cutoff_cycle": y_val_df["cycle"],
        "actual_rul": y_val,
        "predicted_rul": predictions,
        "model": name
    }))

    print("MAE:", f"{metrics['MAE']:.6f}")
    print("RMSE:", f"{metrics['RMSE']:.6f}")
    print("NASA score:", f"{metrics['NASA_score_sum']:.6f}")

all_predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

predictions_path = OUTPUT_DIR / "candidate_predictions.csv"
all_predictions.to_csv(predictions_path, index=False)

metadata = {
    "experiment": "MaintainIQ FD001",
    "status": "CANDIDATES_TRAINED_VALIDATION_EVALUATED",
    "training_observations": len(X_train),
    "validation_observations": len(X_val),
    "training_engine_count": int(X_train_df["unit"].nunique()),
    "validation_engine_count": int(X_val_df["unit"].nunique()),
    "predictor_columns": feature_columns,
    "validation_cohort": "Frozen 20-engine pre-failure cohort",
    "models": results,
    "software": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__
    },
    "random_seed": 42,
    "hyperparameter_tuning_performed": False,
    "official_test_data_accessed": False
}

metadata_path = OUTPUT_DIR / "candidate_metrics.json"
metadata_path.write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\nCandidate experiment completed.")
print("\nSaved predictions:", predictions_path)
print("Saved metrics:", metadata_path)
print("\nOfficial test accessed: False")
print("Hyperparameter tuning performed: False")
print("Models trained:", len(results))
