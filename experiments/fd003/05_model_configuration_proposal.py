import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "artifacts" / "fd003" / "prepared" / "preparation_manifest.json"
OUTPUT = ROOT / "artifacts" / "fd003" / "candidate_experiment" / "model_configuration_proposal.json"

def main():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Preparation manifest not found: {MANIFEST}")

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if manifest.get("status") != "PREPARED_DATASETS":
        raise ValueError("Prepared dataset manifest is not verified.")

    if manifest["feature_policy"]["predictor_count"] != 19:
        raise ValueError("Unexpected predictor count.")

    if manifest["training_dataset"]["rows"] != 20074:
        raise ValueError("Unexpected training row count.")

    if manifest["validation_dataset"]["rows"] != 20:
        raise ValueError("Unexpected validation row count.")

    artifact = {
        "experiment": "MaintainIQ FD003",
        "status": "PROPOSED_PENDING_USER_APPROVAL",
        "purpose": "Fixed model and evaluation configuration before training",
        "dataset": "NASA C-MAPSS FD003",
        "preparation_manifest": "artifacts/fd003/prepared/preparation_manifest.json",
        "training_observations": 20074,
        "training_engines": 80,
        "validation_observations": 20,
        "validation_engines": 20,
        "predictor_count": 19,
        "target": {
            "name": "rul",
            "definition": "Uncapped engine failure cycle minus current cycle"
        },
        "training_policy": {
            "objective_weighting": "Observation-weighted",
            "preprocessing": "Any learned preprocessing fitted on training data only",
            "engine_identifier": "unit is metadata only and never a predictor"
        },
        "validation_policy": {
            "prediction_count": 20,
            "weighting": "Equal weight per validation engine",
            "observations": "One frozen cutoff observation per engine",
            "negative_prediction_policy": "No clipping; evaluate raw model predictions"
        },
        "models": {
            "median_baseline": {
                "type": "Constant median predictor",
                "target_statistic": "Median training RUL",
                "fit_data": "Training observations only",
                "predictors": []
            },
            "cycle_only_baseline": {
                "type": "sklearn.pipeline.Pipeline",
                "steps": [
                    {
                        "name": "scaler",
                        "estimator": "sklearn.preprocessing.StandardScaler",
                        "fit_scope": "Training observations only"
                    },
                    {
                        "name": "regressor",
                        "estimator": "sklearn.linear_model.LinearRegression",
                        "parameters": {
                            "fit_intercept": True
                        }
                    }
                ],
                "predictors": ["cycle"]
            },
            "linear_regression": {
                "type": "sklearn.pipeline.Pipeline",
                "steps": [
                    {
                        "name": "scaler",
                        "estimator": "sklearn.preprocessing.StandardScaler",
                        "fit_scope": "Training observations only"
                    },
                    {
                        "name": "regressor",
                        "estimator": "sklearn.linear_model.LinearRegression",
                        "parameters": {
                            "fit_intercept": True
                        }
                    }
                ],
                "predictors": manifest["feature_policy"]["predictors"]
            },
            "random_forest": {
                "type": "sklearn.ensemble.RandomForestRegressor",
                "parameters": {
                    "n_estimators": 200,
                    "max_depth": 12,
                    "min_samples_leaf": 5,
                    "max_features": 0.8,
                    "random_state": 42,
                    "n_jobs": 1
                },
                "predictors": manifest["feature_policy"]["predictors"]
            },
            "gradient_boosting": {
                "type": "sklearn.ensemble.GradientBoostingRegressor",
                "parameters": {
                    "n_estimators": 150,
                    "learning_rate": 0.05,
                    "max_depth": 2,
                    "min_samples_leaf": 5,
                    "loss": "squared_error",
                    "random_state": 42
                },
                "predictors": manifest["feature_policy"]["predictors"]
            }
        },
        "metrics": {
            "mae": "Mean absolute error; lower is better",
            "rmse": "Root mean squared error; lower is better",
            "nasa_score": {
                "direction": "Lower is better",
                "residual": "d = predicted RUL - actual RUL",
                "if_d_negative": "exp(-d / 13) - 1",
                "if_d_nonnegative": "exp(d / 10) - 1",
                "report": ["sum", "mean"]
            }
        },
        "paired_bootstrap": {
            "unit_of_resampling": "Validation engine",
            "repetitions": 10000,
            "random_seed": 42,
            "confidence_level": 0.95,
            "interval": "Percentile",
            "comparison": "Paired model comparisons using identical sampled engine indices",
            "valid_replicates": "Record count for every comparison",
            "interpretation": "Bootstrap proportions are descriptive, not posterior probabilities"
        },
        "experiment_constraints": {
            "hyperparameter_tuning": False,
            "validation_driven_feature_selection": False,
            "split_redrawing": False,
            "cutoff_redrawing": False,
            "official_test_evaluation": "Not authorized",
            "official_test_data_or_labels": "Not used in this experiment stage"
        },
        "software_versions": {
            "python_packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__
            }
        },
        "approval": {
            "user_approval": "Pending",
            "training_authorized": False,
            "freeze_status": "Not frozen"
        }
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")

    saved = json.loads(OUTPUT.read_text(encoding="utf-8"))

    if saved["status"] != "PROPOSED_PENDING_USER_APPROVAL":
        raise RuntimeError("Proposal status verification failed.")
    if len(saved["models"]) != 5:
        raise RuntimeError("Expected five model configurations.")
    if saved["approval"]["training_authorized"]:
        raise RuntimeError("Training must remain unauthorized.")

    print("FD003 MODEL CONFIGURATION PROPOSAL CREATED")
    print(f"Models: {len(saved['models'])}")
    print(f"Predictors: {saved['predictor_count']}")
    print(f"NumPy: {np.__version__}")
    print(f"pandas: {pd.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print("User approval: PENDING")
    print("Training authorized: NO")
    print(f"Artifact: {OUTPUT.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
