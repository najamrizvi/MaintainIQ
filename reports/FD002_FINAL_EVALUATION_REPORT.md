# MaintainIQ — FD002 Final Evaluation Report

**Evaluation date:** 2026-11-28  
**Dataset:** NASA C-MAPSS FD002  
**Status:** FINAL_TEST_EVALUATION_COMPLETED

## 1. Executive Summary

The FD002 experiment completed its validation, candidate comparison, model selection, and one-time official test evaluation.

Gradient Boosting was selected as the final model for deployment practicality. Random Forest had better observed validation metrics, but paired bootstrap comparisons did not establish statistically conclusive superiority. Its serialized artifact was also approximately 1.10 GB, compared with approximately 171.1 KiB for Gradient Boosting.

The frozen Gradient Boosting model was evaluated once on the official FD002 test set.

## 2. Dataset and Prediction Scope

| Item | Value |
|---|---:|
| Training engines | 260 |
| Training observations | 53,759 |
| Test engines | 259 |
| Test observations | 33,991 |
| Test predictions | 259 |
| Predictors | 25 |

Predictors included cycle, operating settings 1–3, and sensors 1–21. The engine identifier was excluded.

The training target was uncapped per-engine maximum cycle minus current cycle.

For official evaluation, one prediction was generated from the final observed row of each test engine. Official RUL labels were aligned positionally: RUL row 1 to test unit 1 through RUL row 259 to test unit 259.

## 3. Final Model Configuration

**GradientBoostingRegressor**

| Parameter | Value |
|---|---|
| n_estimators | 150 |
| learning_rate | 0.05 |
| max_depth | 2 |
| min_samples_leaf | 5 |
| loss | squared_error |
| random_state | 42 |

The final model was serialized using joblib compression level 3.

## 4. Official Test Results

| Metric | Result |
|---|---:|
| MAE | 25.4689685492 |
| RMSE | 31.9947682770 |
| NASA score sum | 23,461.6817240224 |
| NASA score mean | 90.5856437221 |

These are the official test results for the frozen selected model. They were not used for further model selection or hyperparameter tuning.

## 5. Validation-to-Test Context

The selected model's validation metrics across 52 engines were:

- MAE: 19.126674
- RMSE: 24.357954
- NASA score mean: 24.751941

Official test metrics are reported separately and should not be interpreted as another model-selection round.

The validation and test results represent different engine samples and evaluation stages.

## 6. Model Selection Rationale

Random Forest achieved better observed validation metrics than Gradient Boosting. However, the paired 10,000-repetition bootstrap confidence intervals for RF minus GB included zero for MAE, RMSE, and NASA score mean.

Gradient Boosting was selected because:

- It substantially outperformed both validation baselines.
- Its validation performance was competitive with Random Forest.
- Statistical comparison did not establish conclusive Random Forest superiority.
- Its serialized artifact was dramatically smaller.

The final test evaluation did not change this decision.

## 7. Integrity and Reproducibility

Recorded source hashes:

- Training source: `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f`
- Test source: `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02`
- Official RUL source: `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b`

Final output hashes:

- Predictions: `88f1e1d0b8f814064584b642589ebaa78e1642318c25abd91ebda0a9d03cf937`
- Model: `430c05965c31ab216ad3e0849ec2c83a7979eaba99de08e512f4d98aa5530605`

Final compressed model size: 57,786 bytes.

Recorded software versions:

- Python 3.12.3
- NumPy 2.2.6
- pandas 2.2.3
- scikit-learn 1.6.1
- joblib 1.4.2

The independent FD002 verification confirmed:

- Final evaluation status completed.
- One-time execution recorded.
- Official test read recorded.
- 259 predictions generated.
- Predicted engine IDs matched units 1–259.
- Predictions were finite.
- Model and prediction hashes matched recorded metadata.
- Final metrics matched the evaluation metadata.

## 8. Test Isolation and Experimental Restrictions

The final evaluation metadata records:

- `official_test_evaluated_once: true`
- `test_results_used_for_model_selection_or_tuning: false`
- `hyperparameter_tuning_performed: false`

The official FD002 test evaluation is complete. No further official-test access, retraining, tuning, or test-based model selection is authorized.

The Random Forest candidate artifact remains preserved. Its deletion was not authorized.

## 9. Final Artifacts

Final evaluation directory:

- `artifacts/fd002/final_evaluation/execution_started.json`
- `artifacts/fd002/final_evaluation/fd002_test_predictions.csv`
- `artifacts/fd002/final_evaluation/final_evaluation_metrics.json`
- `artifacts/fd002/final_evaluation/gradient_boosting_final.joblib`

Supporting evidence:

- `artifacts/fd002/paired_bootstrap/paired_bootstrap_summary.json`
- `artifacts/fd002/paired_bootstrap/paired_bootstrap_comparisons.csv`
- `artifacts/fd002/candidate_experiment/fd002_model_selection_decision.json`

## 10. Final Conclusion

MaintainIQ FD002 has completed its final model evaluation.

The frozen Gradient Boosting model achieved an official test MAE of 25.469, RMSE of 31.995, and NASA score sum of 23,461.682 across 259 test engines.

The experiment preserved validation/test separation, documented its model-selection rationale, recorded reproducibility hashes, and completed the official test evaluation exactly once.

FD002 is complete. The next project stage is preparation for FD003, beginning with dataset and structural inspection rather than immediate model training.

---
**MaintainIQ | FD002 Final Evaluation**
