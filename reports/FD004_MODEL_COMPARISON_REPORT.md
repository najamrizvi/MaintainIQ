# MaintainIQ — FD004 Model Comparison Report

**Status:** VALIDATION COMPARISON COMPLETED AND INDEPENDENTLY VERIFIED  
**Date:** 2026-11-30

## 1. Purpose

This report documents the FD004 validation-stage comparison of five predictive maintenance candidates, the paired-bootstrap evidence, and the rationale for the approved model selection.

The official test evaluation is reported separately. Official test results were not used to select or tune the model.

## 2. Experimental Design

- Dataset: NASA C-MAPSS FD004.
- Training partition: 199 engines.
- Validation partition: 50 engines.
- Validation observations: one cutoff observation per validation engine.
- Predictor count: 25.
- Engine split random seed: 42.
- Validation cutoff range: 70–90% of each engine trajectory, inclusive.
- Paired bootstrap replications: 5,000.
- Bootstrap random seed: 42.
- Bootstrap sampling unit: validation engine.
- Confidence intervals: 95% percentile intervals.
- Paired comparisons used shared engine-resampling indices.

## 3. Candidate Validation Results

Lower values are better for all three metrics.

| Candidate | MAE | RMSE | NASA score mean |
|---|---:|---:|---:|
| Median baseline | 73.620000 | 77.275999 | 5673.267912 |
| Cycle-only baseline | 62.546574 | 70.639864 | 8498.805180 |
| Linear regression | 35.910462 | 41.711991 | 412.826068 |
| Random Forest | 21.749333 | 26.949718 | 49.833191 |
| Gradient Boosting | 28.853745 | 33.622462 | 79.676193 |

Random Forest achieved the lowest observed MAE, RMSE, and NASA score mean among the five candidates.

## 4. Paired Bootstrap Results

Independent verification reproduced all 15 model-level metric confidence intervals and all 30 pairwise metric comparisons.

### Random Forest minus competing candidates

A negative difference favors Random Forest.

| Opponent | Metric | Difference | 95% confidence interval | Interpretation |
|---|---|---:|---|---|
| Median | MAE | -51.870667 | [-60.694786, -42.216648] | RF lower |
| Median | RMSE | -50.326281 | [-58.473016, -41.960417] | RF lower |
| Median | NASA mean | -5623.434722 | [-7830.346853, -3742.797301] | RF lower |
| Cycle-only | MAE | -40.797241 | [-50.825035, -30.607282] | RF lower |
| Cycle-only | RMSE | -43.690146 | [-53.300504, -33.685235] | RF lower |
| Cycle-only | NASA mean | -8448.971990 | [-13967.183184, -4111.567823] | RF lower |
| Linear regression | MAE | -14.161129 | [-19.728264, -8.341391] | RF lower |
| Linear regression | RMSE | -14.762273 | [-19.946977, -9.289432] | RF lower |
| Linear regression | NASA mean | -362.992877 | [-847.225735, -28.491679] | RF lower |
| Gradient Boosting | MAE | -7.104412 | [-11.033800, -3.260001] | RF lower |
| Gradient Boosting | RMSE | -6.672744 | [-11.437654, -1.880724] | RF lower |
| Gradient Boosting | NASA mean | -29.843003 | [-84.412322, 28.123748] | Inconclusive |

The RF-versus-GB NASA mean interval includes zero. That comparison is therefore inconclusive; it does not establish a statistically supported NASA-score advantage for Random Forest over Gradient Boosting.

The reported intervals are unadjusted for multiple comparisons. They should be interpreted as validation evidence, not definitive proof of generalization.

## 5. Model Selection

**Selected model:** Random Forest Regressor  
**Selection status:** Explicitly approved by the user.

The selection was based on:
- Lowest observed validation MAE, RMSE, and NASA score mean among the five candidates.
- Paired-bootstrap intervals favoring Random Forest over the median, cycle-only, and linear regression candidates on all three metrics.
- Paired-bootstrap intervals favoring Random Forest over Gradient Boosting on MAE and RMSE.
- An inconclusive NASA-score comparison against Gradient Boosting.
- Review of the combined validation evidence and explicit user approval.

### Frozen configuration

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| max_depth | 12 |
| min_samples_leaf | 5 |
| max_features | 0.8 |
| random_state | 42 |
| n_jobs | 1 |

No configuration changes were made for the official test evaluation.

## 6. Separate Official Test Outcome

After model selection, the user separately authorized the one-time official test evaluation.

The selected Random Forest was fitted on all 61,249 training observations from 249 engines and evaluated on all 248 official test engines.

| Official test metric | Result |
|---|---:|
| MAE | 27.936324010 |
| RMSE | 38.538907458 |
| NASA score sum | 903006.656921016 |
| NASA score mean | 3641.155874682 |

These are final evaluation results, not inputs to the validation-stage model selection.

The final evaluation report records independent verification of all four metrics, prediction-row and engine alignment, finite predictions, and the frozen configuration.

## 7. Interpretation and Limitations

- Random Forest was the strongest observed validation candidate across the three reported metrics.
- Its MAE and RMSE paired-bootstrap comparisons favored it over every competing candidate.
- Its NASA-score comparison against Gradient Boosting remained inconclusive.
- Confidence intervals were not adjusted for multiple comparisons.
- Validation results do not by themselves establish performance on unseen operating conditions.
- The official test evaluation provides a separate final performance estimate; it was not used for model selection or tuning.
- No model binary was saved.

## 8. Source Reports and Evidence

- `reports/FD004_MODEL_SELECTION_DECISION.md`
- `reports/FD004_FINAL_EVALUATION_REPORT.md`
- `artifacts/fd004/paired_bootstrap/fd004_paired_bootstrap_results.json`
- `artifacts/fd004/candidate_experiment/results/`
- `artifacts/fd004/final_evaluation/fd004_final_test_metrics.json`
- `artifacts/fd004/final_evaluation/fd004_final_test_predictions.csv`

## 9. Final Status

**FD004 MODEL COMPARISON: COMPLETED**

The validation candidate comparison, paired-bootstrap analysis, and approved Random Forest selection are documented. The separately authorized official test evaluation and independent verification are complete.

---

*MaintainIQ — Predictive Maintenance Intelligence Platform*
