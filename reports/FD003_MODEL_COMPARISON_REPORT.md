# MaintainIQ — FD003 Model Comparison Report

**Status:** VALIDATION COMPARISON COMPLETED
**Dataset:** NASA C-MAPSS FD003
**Validation engines:** 20
**Training engines:** 80
**Predictors:** 19
**Bootstrap repetitions:** 10,000
**Random seed:** 42

## 1. Purpose and evaluation protocol

This report compares five frozen candidate models using the FD003
engine-level validation split. The validation results informed model
selection. The official test set was not used for this comparison.

All candidates were evaluated on the same 20 held-out validation engines.

## 2. Validation metrics

| Model | MAE | RMSE | NASA score sum | NASA score mean |
|---|---:|---:|---:|---:|
| Median baseline | 81.000000 | 82.540899 | 155960.176828 | 7798.008841 |
| Cycle-only baseline | 79.744209 | 83.962038 | 475128.652763 | 23756.432638 |
| Linear Regression | 43.525975 | 48.987837 | 34104.166026 | 1705.208301 |
| Random Forest | 14.922135 | 20.733562 | 681.819960 | 34.090998 |
| Gradient Boosting | 15.763539 | 20.350498 | 256.344880 | 12.817244 |

Lower values indicate better performance for all reported metrics.

## 3. Paired bootstrap methodology

The comparison used paired, nonparametric bootstrap resampling:

- Sampling unit: validation engine
- Number of validation engines: 20
- Replications: 10,000
- Random seed: 42
- Confidence intervals: 95% percentile intervals
- Identical resampled engine indices were used across models.
- All 10 model pairs were compared across three metrics.

Bootstrap proportions are descriptive and are not interpreted as
posterior probabilities.

## 4. Random Forest versus Gradient Boosting

Differences below are calculated as Random Forest minus Gradient Boosting.

| Metric | Observed difference | 95% confidence interval |
|---|---:|---:|
| MAE | -0.841403 | [-6.079396, 3.777584] |
| RMSE | 0.383063 | [-6.870661, 5.872925] |
| NASA score mean | 21.273754 | [-7.640880, 72.850238] |

All three confidence intervals include zero. The bootstrap evidence
therefore does not establish a statistically significant difference
between Random Forest and Gradient Boosting.

Random Forest achieved lower observed MAE. Gradient Boosting achieved
lower observed RMSE and NASA score mean.

## 5. Model selection outcome

Gradient Boosting was selected following consideration of the observed
validation metrics, the NASA benchmark objective, and the paired-bootstrap
uncertainty.

The user explicitly approved Gradient Boosting on 2026-11-29.

Selected configuration:

- Algorithm: `sklearn.ensemble.GradientBoostingRegressor`
- `n_estimators`: 150
- `learning_rate`: 0.05
- `max_depth`: 2
- `min_samples_leaf`: 5
- `loss`: `squared_error`
- `random_state`: 42

This is a documented practical selection, not a claim of statistically
significant superiority.

## 6. Experiment integrity and scope

- Validation experiment: completed.
- Candidate metric verification: completed.
- Paired bootstrap: completed.
- Official test evaluation: performed separately and documented in
  `FD003_FINAL_EVALUATION_REPORT.md`.
- Official test results were not used to select the validation model.
- No additional tuning or validation-driven feature selection is implied.

## 7. Evidence locations

Primary validation evidence:

- `artifacts\fd003\candidate_experiment\results\validation_metrics_and_bootstrap.json`
- `artifacts\fd003\candidate_experiment\results\validation_predictions.csv`
- `artifacts\fd003\candidate_experiment\model_configuration_frozen.json`

Decision record:

- `reports\FD003_MODEL_SELECTION_DECISION.md`

Separate official evaluation:

- `artifacts\fd003\final_evaluation\FD003_FINAL_EVALUATION_REPORT.json`
- `reports\FD003_FINAL_EVALUATION_REPORT.md`

---
**Report scope:** FD003 validation model comparison.
