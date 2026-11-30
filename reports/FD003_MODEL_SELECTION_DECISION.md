# MaintainIQ — FD003 Model Selection Decision

**Status:** APPROVED — VALIDATION MODEL SELECTED  
**Decision date:** 2026-11-29  
**Dataset:** NASA C-MAPSS FD003  
**Selected model:** Gradient Boosting Regressor  
**Decision authority:** User approval

## 1. Decision

Gradient Boosting is approved as the selected FD003 model following completion of the validation experiment and paired-bootstrap comparison.

This is a practical model-selection decision. It does not claim statistically significant superiority over Random Forest.

## 2. Validation results

Evaluation used 20 held-out validation engines.

| Model | MAE | RMSE | NASA score mean |
|---|---:|---:|---:|
| Random Forest | 14.922135 | 20.733562 | 34.090998 |
| Gradient Boosting | 15.763539 | 20.350498 | 12.817244 |
| Linear Regression | 43.525975 | 48.987837 | 1705.208301 |
| Cycle-only baseline | 79.744209 | 83.962038 | 23756.432638 |
| Median baseline | 81.000000 | 82.540899 | 7798.008841 |

## 3. Random Forest vs Gradient Boosting

Paired nonparametric bootstrap:
- Resampling unit: validation engine
- Validation engines: 20
- Bootstrap repetitions: 10,000
- Random seed: 42
- Confidence interval: 95% percentile interval
- Identical resampled engine indices used for both models

Differences below are Random Forest minus Gradient Boosting.

| Metric | Observed difference | 95% confidence interval |
|---|---:|---:|
| MAE | -0.841403 | [-6.079396, 3.777584] |
| RMSE | 0.383063 | [-6.870661, 5.872925] |
| NASA score mean | 21.273754 | [-7.640880, 72.850238] |

All three intervals include zero. Therefore, the validation evidence does not establish a statistically significant difference between the two models.

Bootstrap proportions are descriptive and are not interpreted as posterior probabilities.

## 4. Selection rationale

Gradient Boosting was selected because:
- It achieved the lower observed NASA score mean.
- It achieved the lower observed RMSE.
- Its MAE was slightly higher than Random Forest's.
- The trade-off is documented, and the bootstrap results do not establish a statistically reliable winner.

NASA score is an important benchmark metric because its penalty is asymmetric with respect to prediction error.

## 5. Frozen selected configuration

Algorithm: `sklearn.ensemble.GradientBoostingRegressor`

- `n_estimators`: 150
- `learning_rate`: 0.05
- `max_depth`: 2
- `min_samples_leaf`: 5
- `loss`: `squared_error`
- `random_state`: 42

No further hyperparameter tuning or validation-driven feature selection is authorized by this decision.

## 6. Experiment integrity

- Validation experiment: completed.
- Independent validation metric recomputation: passed.
- Paired bootstrap: completed with 10,000 valid replicates.
- Official test evaluation: NOT PERFORMED.
- Official test evaluation authorization: NOT GRANTED.
- No official test labels were used for this model-selection decision.

Any final evaluation using the official FD003 test set requires a separate explicit user authorization.

## 7. Approval

The user explicitly approved Gradient Boosting as the selected FD003 model on 2026-11-29.

**Final decision:** Gradient Boosting selected for FD003, subject to a separately authorized final evaluation.
