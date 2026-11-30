# MaintainIQ ? FD001 Final Evaluation Report

**Project:** MaintainIQ ? Predictive Maintenance Intelligence Platform  
**Dataset:** NASA C-MAPSS FD001  
**Evaluation date:** 2026-11-27  
**Status:** FINAL EVALUATION COMPLETED AND INDEPENDENTLY VERIFIED

---

## 1. Executive Summary

The MaintainIQ FD001 predictive-maintenance experiment completed its
official held-out evaluation using a frozen Gradient Boosting Regressor.

The final model was fitted on all 100 FD001 training engines and evaluated
once against the official test set containing 100 engines. One RUL
prediction was generated for each test engine.

Official test results:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 19.107357 cycles |
| Root Mean Squared Error (RMSE) | 25.445884 cycles |
| NASA asymmetric score ? sum | 5,697.675009 |
| NASA asymmetric score ? mean | 56.976750 |

The saved predictions, model artifact, metadata, hashes, and independently
recomputed metrics passed 18 out of 18 verification checks.

The evaluation is complete. The official test results were not used for
hyperparameter tuning or model selection.

## 2. Dataset and Prediction Objective

NASA C-MAPSS is a simulated turbofan engine degradation dataset. FD001
contains one operating condition and one fault mode.

The FD001 files used in this experiment contain:

- Training observations: 20,631 rows.
- Training engines: 100.
- Official test observations: 13,096 rows.
- Official test engines: 100.
- Sensor and operating-setting measurements: 24 columns, alongside
  engine ID and cycle.
- Training RUL target: uncapped remaining useful life in cycles.

For training observations, RUL was calculated as the engine's final
observed training cycle minus the current cycle.

For official test evaluation, one prediction was generated from the final
available observation of each test engine. The supplied official RUL
labels were used for final scoring.

These data represent simulated degradation trajectories, not live
industrial sensor streams.

## 3. Data Quality and Feature Policy

The FD001 structural audit established:

- No missing values in the audited train or test datasets.
- No duplicate training rows.
- 100 training engines and 100 test engines.
- Training engine cycle sequences were continuous.
- Training engine IDs and test engine IDs were 1 through 100.

The initial predictor policy was frozen using training data only.

The 19 predictors were:

- Cycle number.
- Three operating settings.
- Sensors retained after excluding six constant sensors.

The six excluded constant sensors were:

- sensor_1
- sensor_5
- sensor_10
- sensor_16
- sensor_18
- sensor_19

sensor_6 was retained despite having only two unique values.
The engine identifier (`unit`) was excluded from model predictors.

All raw source files were preserved.

## 4. Validation and Experimental Design

The validation design used an engine-level 80/20 split:

- 80 training engines.
- 20 validation engines.
- Fixed split seed: 42.

No engine's observations were divided between the training and
validation partitions.

Because complete training trajectories end at RUL zero, validation
predictions were constructed using pre-failure cutoffs. For each
validation engine, one cutoff was selected between 70% and 90% of its
failure cycle, inclusive, using a separate NumPy random generator with
seed 42.

Only observations up to the selected cutoff were made available as model
inputs. Ground-truth validation RUL was calculated from the full
training trajectory, not exposed as a predictor.

All candidate models used the same 20 validation engines and the same
frozen cutoff observations.

### Validation baseline and candidate results

| Model | MAE | RMSE | NASA score sum |
|---|---:|---:|---:|
| Constant median baseline | 64.300000 | 65.599543 | 22,422.692876 |
| Cycle-age baseline | 30.900000 | 34.413660 | 1,023.707930 |
| Linear Regression | 26.107840 | 30.897672 | 994.697490 |
| Random Forest | 16.033244 | 22.733283 | 784.382162 |
| Gradient Boosting | 15.665212 | 20.711708 | 261.154413 |

Gradient Boosting had the best observed aggregate validation metrics
among the three candidate models.

### Paired Random Forest versus Gradient Boosting comparison

A paired bootstrap comparison used 10,000 repetitions, seed 42, and
resampled the same validation engines for both models.

| Difference (GB minus RF) | Observed difference | 95% percentile CI |
|---|---:|---:|
| MAE | -0.368032 | [-3.294531, 2.355856] |
| RMSE | -2.021575 | [-6.243856, 3.027610] |

Both confidence intervals included zero. The paired comparison was
therefore classified as INCONCLUSIVE.

Gradient Boosting was selected as the practical primary model with
explicit user approval based on its observed aggregate validation
results. This decision does not establish statistical superiority over
Random Forest. Random Forest remains the documented alternative.

## 5. Frozen Final Model

The final selected model was a
`GradientBoostingRegressor`.

Frozen configuration:

| Parameter | Value |
|---|---|
| n_estimators | 150 |
| learning_rate | 0.05 |
| max_depth | 2 |
| min_samples_leaf | 5 |
| loss | squared_error |
| random_state | 42 |

The 19-predictor feature policy was unchanged.

After model selection was frozen, the final estimator was fitted on all
100 FD001 training engines and their 20,631 observations.

No hyperparameter tuning was performed using official test results.

## 6. Official Test Evaluation

The final model generated exactly one prediction for each of the 100
official test engines.

### Final metrics

| Metric | Official test result |
|---|---:|
| MAE | 19.1073568599 cycles |
| RMSE | 25.4458843283 cycles |
| NASA score sum | 5,697.6750086659 |
| NASA score mean | 56.9767500867 |

The MAE represents the mean absolute difference between predicted and
actual RUL. RMSE penalizes larger errors more heavily.

The NASA asymmetric score penalizes underprediction and overprediction
differently. For error `d = predicted RUL - actual RUL`, the penalty is:

- If d < 0: `exp(-d / 13) - 1`
- If d >= 0: `exp(d / 10) - 1`

Lower values indicate better performance.

### Validation versus official test

| Metric | Validation (20 engines) | Official test (100 engines) |
|---|---:|---:|
| MAE | 15.665212 | 19.107357 |
| RMSE | 20.711708 | 25.445884 |
| NASA score sum | 261.154413 | 5,697.675009 |
| NASA score mean | 13.057721 | 56.976750 |

The validation and official test protocols differ: validation used
simulated pre-failure cutoffs from complete training trajectories,
whereas official test predictions used each test engine's final
available observation. Their results should not be treated as identical
evaluation cohorts or directly interchangeable estimates.

The official test result is the final held-out evaluation for this
frozen configuration.

## 7. Official Test Error Analysis

The following analysis was calculated from the saved 100 test predictions.

| Diagnostic | Result |
|---|---:|
| Test engines | 100 |
| Mean signed error (bias) | +10.535695 cycles |
| Median absolute error | 15.170088 cycles |
| Underpredictions | 32 |
| Overpredictions | 68 |
| Exact predictions | 0 |
| Within 10 cycles | 39 (39%) |
| Within 20 cycles | 61 (61%) |
| Within 30 cycles | 74 (74%) |
| Within 40 cycles | 90 (90%) |

Positive signed error means predicted RUL exceeded actual RUL.

The positive mean bias and 68 overpredictions indicate a tendency to
overestimate remaining useful life on this official test cohort.
This is an important limitation for maintenance-oriented interpretation:
an overestimated RUL could imply more remaining operating time than
the actual label indicates.

### Five largest absolute errors

| Test engine | Last observed cycle | Actual RUL | Predicted RUL | Signed error |
|---:|---:|---:|---:|---:|
| 1 | 31 | 112.000 | 188.832 | +76.832 |
| 15 | 76 | 83.000 | 154.504 | +71.504 |
| 67 | 71 | 77.000 | 143.592 | +66.592 |
| 22 | 39 | 111.000 | 166.785 | +55.785 |
| 50 | 74 | 79.000 | 132.507 | +53.507 |

The five largest errors were all overpredictions. These observations
should be investigated in future research, but must not be used to
retroactively tune or change this final evaluation.

## 8. Independent Verification and Reproducibility

The final artifact verification completed with 18/18 checks passing.

Verified items included:

- Final metadata, prediction CSV, model artifact, and execution marker
  exist.
- Evaluation metadata records completion.
- Exactly 100 predictions are saved.
- Engine IDs are exactly 1 through 100 and correctly ordered.
- Actual and predicted RUL values are finite.
- All saved predictions are non-negative.
- Prediction CSV SHA-256 matches metadata.
- Model artifact SHA-256 matches metadata.
- Training source SHA-256 matches the verified preflight hash.
- Metadata records one official evaluation and no hyperparameter tuning.
- MAE, RMSE, NASA score sum, and NASA score mean were independently
  recomputed from the saved predictions and match the recorded metrics.

Verified training source SHA-256:

`963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`

The final evaluation output directory contains:

- `fd001_test_predictions.csv`
- `gradient_boosting_final.joblib`
- `final_evaluation_metrics.json`
- `execution_started.json`

The execution marker is intentionally retained to prevent accidental
repeat evaluation. Its status indicates that official test access
started; completion is recorded separately in the final evaluation
metadata.

## 9. Limitations and Responsible Interpretation

1. FD001 is a simulated turbofan degradation dataset, not live equipment
   telemetry.
2. The official test cohort contains 100 engines. Results should not be
   assumed to generalize to other engines, fleets, operating conditions,
   or fault modes.
3. The model shows positive RUL prediction bias on this test cohort.
4. The validation cohort contains only 20 engines.
5. The paired RF-versus-GB bootstrap comparison was inconclusive.
6. No calibrated uncertainty intervals or operational safety guarantees
   were established by this experiment.
7. Predictions must not be treated as autonomous maintenance or
   airworthiness decisions.
8. Official test results were used for final reporting only, not for
   tuning or model selection.

## 10. Final Decision

**FD001 status: FINAL EVALUATION COMPLETED AND VERIFIED.**

Gradient Boosting remains the approved primary FD001 model for this
portfolio experiment. Random Forest remains a documented alternative.

The official test metrics are recorded without further tuning or
selection changes. The final evaluation artifacts and report provide
the evidence record for this FD001 experiment.

No additional official FD001 test evaluation is authorized or required.

## 11. Next Project Stages

Recommended future work:

1. Preserve and organize the completed FD001 artifacts.
2. Begin a separate FD002 structural and data-quality audit.
3. Establish a distinct experimental protocol for FD002 before model
   training.
4. Continue to FD003 and FD004 only after their own audits and
   experiment specifications.
5. Build the browser-based MaintainIQ platform after the experimental
   evidence and model interfaces are sufficiently stable.

FD002?FD004 must be treated as separate experimental stages. FD001
results must not be represented as validation of those subsets.

---

**Report prepared:** 2026-11-27  
**Project:** MaintainIQ  
**Experiment:** NASA C-MAPSS FD001
