# MaintainIQ — FD001 Model-Selection Decision

**Decision date:** 2026-11-27  
**Status:** APPROVED — PRESELECTED MODEL FROZEN BEFORE OFFICIAL TEST EVALUATION

## 1. Approved Decision

Gradient Boosting Regressor is approved as the preselected primary model for the final FD001 official test evaluation.

Random Forest Regressor remains the documented alternative and finalist.

Linear Regression remains part of the completed candidate comparison.

## 2. Evidence Supporting the Decision

On the same 20-engine validation cohort:

| Model | MAE | RMSE | NASA score sum |
|---|---:|---:|---:|
| Random Forest | 16.033244 | 22.733283 | 784.382162 |
| Gradient Boosting | 15.665212 | 20.711708 | 261.154413 |

Gradient Boosting achieved the best observed aggregate validation metrics among the three candidates.

## 3. Statistical Qualification

The paired RF-versus-GB bootstrap comparison was inconclusive:

- MAE difference (GB − RF): -0.368032
- MAE 95% confidence interval: [-3.294531, 2.355856]
- RMSE difference (GB − RF): -2.021575
- RMSE 95% confidence interval: [-6.243856, 3.027610]

Both confidence intervals include zero.

Therefore, this decision does not establish statistical superiority of Gradient Boosting over Random Forest. Gradient Boosting is selected as the practical primary candidate based on its observed validation results and the user's explicit approval.

## 4. Frozen Gradient Boosting Configuration

| Parameter | Frozen value |
|---|---:|
| Model | GradientBoostingRegressor |
| `n_estimators` | 150 |
| `learning_rate` | 0.05 |
| `max_depth` | 2 |
| `min_samples_leaf` | 5 |
| `loss` | `squared_error` |
| `random_state` | 42 |

The approved 19-predictor feature policy remains unchanged:

- Retain all three operating settings.
- Retain cycle number.
- Retain `sensor_6`.
- Exclude the six previously identified constant sensors.
- Exclude engine identifier `unit` from model predictors.

No hyperparameter tuning is authorized as part of the final test evaluation.

## 5. Official Test Protection

At the time of this decision:

- Official FD001 test data has not been accessed.
- Official test labels have not been used.
- No official test predictions have been generated.

The official test set is reserved for one final evaluation after the selected pipeline has been refitted on all 100 FD001 training engines.

The final evaluation must generate one prediction per official test engine, using its last observed cycle, and compare those predictions once against the provided RUL labels.

Official test results must not be used to tune or retrospectively select between models.

## 6. Approval

This model-selection policy was explicitly approved by the project owner on 2026-11-27.

**Final preselected primary model:** Gradient Boosting  
**Documented alternative:** Random Forest  
**Bootstrap comparison:** INCONCLUSIVE  
**Official test evaluation:** NOT STARTED
