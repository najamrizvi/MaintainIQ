# MaintainIQ — FD001 Model Comparison Report

**Project:** MaintainIQ — Predictive Maintenance Intelligence Platform  
**Experiment:** NASA C-MAPSS FD001 candidate-model comparison  
**Report date:** 2026-11-27  
**Status:** Validation comparison completed; final model selection inconclusive

---

## 1. Executive Summary

Three regression candidates were trained and evaluated using the approved FD001 validation protocol:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

All three candidates were evaluated on the same 20 validation engines and the same frozen pre-failure observation cutoffs.

Gradient Boosting achieved the lowest observed validation MAE, RMSE, and NASA score among the candidates. Its aggregate advantage over Random Forest was small, however, and a paired bootstrap comparison found that the 95% confidence intervals for both MAE and RMSE differences included zero.

The RF-versus-GB comparison is therefore **INCONCLUSIVE**. Neither model is declared the statistically superior candidate.

The reproducibility audit independently verified the paired bootstrap experiment with **13/13 checks passing**.

The official FD001 test set has not been accessed. No official-test predictions or performance claims are made in this report.

## 2. Experimental Scope

The experiment used the NASA C-MAPSS FD001 turbofan degradation simulation dataset.

The approved training/validation design was:

| Item | Value |
|---|---:|
| Training engines | 80 |
| Validation engines | 20 |
| Training observations | 16,561 |
| Validation predictions per model | 20 |
| Predictors | 19 |
| Random seed | 42 |
| Target | Uncapped remaining useful life (cycles) |

The engine-level 80/20 split was established before model training. All observations from an engine remained within one partition.

The validation cohort used one pre-failure prediction point per engine. A cutoff was selected using a separate NumPy random generator with seed 42, uniformly from the inclusive range:

- Lower bound: ceiling of 70% of the engine's failure cycle.
- Upper bound: floor of 90% of the engine's failure cycle.

Only observations through the selected cutoff were available as model inputs. The ground-truth RUL was calculated as failure cycle minus cutoff cycle.

The 20 validation labels ranged from 21 to 66 cycles.

## 3. Feature and Leakage Controls

The initial candidate feature set contained 19 predictors.

- Six constant sensors were excluded: `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19`.
- `sensor_6` was retained.
- All three operating settings were retained.
- Cycle number was allowed as a predictor.
- Engine identifier (`unit`) was retained only for traceability and excluded from model predictors.

Preprocessing was fitted using the model-training partition only.

The validation cohort used identical engine IDs, cutoff cycles, and observations for every candidate and baseline.

The official test data and labels were not used for feature selection, model fitting, hyperparameter tuning, or candidate comparison.

## 4. Baseline Results

Two baselines were evaluated using information from the model-training partition only.

| Baseline | MAE | RMSE | NASA score sum |
|---|---:|---:|---:|
| Constant median RUL | 64.300000 | 65.599543 | 22,422.692876 |
| Cycle-age baseline | 30.900000 | 34.413660 | 1,023.707930 |

The cycle-age baseline was the primary candidate comparison benchmark.

## 5. Candidate Model Configurations

### 5.1 Linear Regression

A scikit-learn pipeline containing `StandardScaler` followed by `LinearRegression` was used. The scaler was fitted on the model-training partition only. Default Linear Regression settings were retained.

### 5.2 Random Forest Regressor

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 12 |
| `min_samples_leaf` | 5 |
| `max_features` | 0.8 |
| `random_state` | 42 |
| `n_jobs` | 1 |

### 5.3 Gradient Boosting Regressor

| Parameter | Value |
|---|---:|
| `n_estimators` | 150 |
| `learning_rate` | 0.05 |
| `max_depth` | 2 |
| `min_samples_leaf` | 5 |
| `loss` | `squared_error` |
| `random_state` | 42 |

No hyperparameter tuning was performed.

## 6. Candidate Validation Results

Lower values are better for all three reported metrics.

| Model | MAE | RMSE | NASA score sum |
|---|---:|---:|---:|
| Cycle-age baseline | 30.900000 | 34.413660 | 1,023.707930 |
| Linear Regression | 26.107840 | 30.897672 | 994.697490 |
| Random Forest | 16.033244 | 22.733283 | 784.382162 |
| Gradient Boosting | **15.665212** | **20.711708** | **261.154413** |

Gradient Boosting had the best observed aggregate metrics on this validation cohort.

Its MAE was approximately 49.3% lower than the cycle-age baseline on these 20 validation engines. This is a descriptive result for this particular validation experiment, not evidence of expected production performance.

## 7. Engine-Level Comparison

All three candidates were compared on the same 20 validation engines.

| Measure | Linear Regression | Random Forest | Gradient Boosting |
|---|---:|---:|---:|
| Mean signed error (bias) | +21.949341 | +10.498744 | +8.787976 |
| Underpredictions | 3 | 7 | 8 |
| Overpredictions | 17 | 13 | 12 |
| Engines beating cycle-age baseline | 11 | 15 | 15 |
| Engines losing to cycle-age baseline | 9 | 5 | 5 |

Random Forest and Gradient Boosting each beat the cycle-age baseline on 15 engines and lost on the same five engines: 1, 31, 34, 40, and 78.

Between the two finalists:

- Gradient Boosting had lower absolute error on 9 engines.
- Random Forest had lower absolute error on 11 engines.
- There were no ties.
- Gradient Boosting's aggregate advantage was partly influenced by its better results on engines 31 and 78.

These engine-level results do not show that either finalist consistently dominates the other.

## 8. Gradient Boosting Error Analysis

Gradient Boosting produced:

| Measure | Result |
|---|---:|
| Validation engines | 20 |
| Mean signed error | +8.787976 cycles |
| Underpredictions | 8 |
| Overpredictions | 12 |
| Predictions within 10 cycles | 10 of 20 |
| Predictions within 20 cycles | 13 of 20 |
| Predictions within 30 cycles | 17 of 20 |
| Predictions within 40 cycles | 18 of 20 |

The five largest absolute errors were:

| Engine | Actual RUL | Predicted RUL | Signed error | Baseline absolute error |
|---|---:|---:|---:|---:|
| 31 | 66 | 111.20 | +45.20 | 35 |
| 1 | 54 | 96.47 | +42.47 | 7 |
| 78 | 46 | 85.95 | +39.95 | 32 |
| 45 | 31 | 57.75 | +26.75 | 41 |
| 40 | 53 | 27.54 | -25.46 | 11 |

The positive mean signed error indicates an overall tendency to overpredict RUL in this validation cohort. The largest individual errors also show why aggregate metrics alone are insufficient for assessing maintenance risk.

## 9. Paired Random Forest vs Gradient Boosting Bootstrap

A paired bootstrap comparison was conducted to assess the uncertainty in the difference between the two finalists.

### Method

- Resampling unit: validation engine.
- Number of repetitions: 10,000.
- Random seed: 42.
- Resampling: paired sampling with replacement.
- Both models used the same sampled engine indices in each repetition.
- Difference definition: Gradient Boosting metric minus Random Forest metric.
- Confidence intervals: 95% percentile intervals.
- No model retraining or hyperparameter tuning was performed.

### Results

| Metric difference (GB − RF) | Observed difference | 95% confidence interval | Bootstrap proportion GB lower |
|---|---:|---:|---:|
| MAE | -0.368032 | [-3.294531, 2.355856] | 0.5904 |
| RMSE | -2.021575 | [-6.243856, 3.027610] | 0.7646 |

A negative observed difference favors Gradient Boosting.

However, both confidence intervals include zero. The observed aggregate differences are therefore not sufficiently conclusive to establish superiority between the two finalists.

The bootstrap proportions describe the fraction of resamples in which Gradient Boosting had a lower metric. They are not posterior probabilities that Gradient Boosting is superior.

### Bootstrap Decision

**INCONCLUSIVE**

The available validation sample does not establish a reliable winner between Random Forest and Gradient Boosting.

## 10. Reproducibility Audit

A separate read-only reproducibility audit was completed on 2026-11-27.

The audit checked:

- The 20 unique paired validation engines.
- Identical actual RUL labels between model predictions.
- Finite model predictions.
- Recalculated observed MAE and RMSE differences.
- The 10,000-repetition bootstrap configuration.
- Random seed 42 and paired resampling.
- Recalculated confidence intervals and bootstrap proportions.
- Agreement with the saved bootstrap results.
- No official test-set access.
- No model retraining or hyperparameter tuning.
- Consistency of the inconclusive decision with the confidence intervals.

**Audit result: 13/13 PASS, 0 failures.**

The saved audit status is `PASS`. This confirms reproducibility of the tested calculations and recorded experiment configuration; it does not establish model superiority or external validity.

## 11. Evidence Artifacts

The following experiment outputs were preserved:

| Artifact | Purpose |
|---|---|
| `artifacts/fd001/candidate_results/candidate_metrics.json` | Candidate and baseline metrics |
| `artifacts/fd001/candidate_results/candidate_predictions.csv` | Predictions for all candidates |
| `artifacts/fd001/candidate_results/gradient_boosting_error_analysis.csv` | Gradient Boosting error analysis |
| `artifacts/fd001/candidate_results/three_model_engine_comparison.csv` | Engine-level candidate comparison |
| `artifacts/fd001/candidate_results/rf_gb_paired_comparison.csv` | Paired finalist comparison |
| `artifacts/fd001/candidate_results/rf_gb_paired_bootstrap_results.json` | Bootstrap configuration and results |
| `artifacts/fd001/candidate_results/rf_gb_bootstrap_reproducibility_audit.json` | Independent reproducibility audit |
| `artifacts/fd001/models/linear_regression.joblib` | Trained Linear Regression pipeline |
| `artifacts/fd001/models/random_forest.joblib` | Trained Random Forest model |
| `artifacts/fd001/models/gradient_boosting.joblib` | Trained Gradient Boosting model |

The approved experiment specification and split/preparation evidence remain separate project records.

## 12. Limitations

1. The validation cohort contains only 20 engines. Results may be sensitive to individual engine trajectories.
2. The validation experiment uses one pre-failure cutoff per engine, not a broad set of independent operating scenarios.
3. The paired bootstrap resamples only the 20 observed validation engines; it cannot compensate for a small validation cohort or guarantee generalization.
4. The dataset represents simulated turbofan degradation, not live industrial sensor streams.
5. The results do not establish real-world maintenance effectiveness, deployment readiness, or performance on other C-MAPSS subsets.
6. No official FD001 test-set evaluation has been performed.

## 13. Final Model-Selection Decision

**Decision: INCONCLUSIVE — retain Random Forest and Gradient Boosting as finalists.**

Gradient Boosting leads on the observed aggregate validation metrics. However, its paired bootstrap confidence intervals against Random Forest include zero for both MAE and RMSE.

Consequently:

- Do not declare Gradient Boosting the statistically superior model.
- Do not discard Random Forest.
- Keep Linear Regression as a documented comparison candidate.
- Do not use official test results to retroactively tune or select model configurations.
- Preserve the current model configurations and validation evidence.

## 14. Next Controlled Stage

Before accessing the official FD001 test set:

1. Review and freeze the model-selection protocol and finalist decision.
2. Decide explicitly how the inconclusive finalist comparison will be handled.
3. Freeze the selected model configuration and feature list before official test evaluation.
4. Refit the selected pipeline using all 100 FD001 training engines.
5. Generate exactly one RUL prediction for each of the 100 official test engines, using its last observed cycle.
6. Evaluate once against the provided official RUL labels.
7. Preserve predictions, metrics, configuration, software versions, and hashes.

The official test set must remain a final evaluation set, not a source for model tuning.

---

**Report conclusion:** The FD001 candidate experiment and paired bootstrap reproducibility audit are complete. Gradient Boosting has the best observed aggregate validation metrics, but the RF-versus-GB model-selection result remains INCONCLUSIVE. The official test set remains untouched.
