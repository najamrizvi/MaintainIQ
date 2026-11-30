# MaintainIQ — FD001 Controlled Experiment Specification

**Status:** APPROVED — PREPARED, NOT EXECUTED  
**Dataset:** NASA C-MAPSS FD001  
**Purpose:** Establish a reproducible baseline for Remaining Useful Life (RUL) prediction.

## 1. Objective

Develop and evaluate machine-learning models that estimate the remaining operational cycles of a turbofan engine using its observed operating cycle, operating settings, and sensor measurements.

This experiment uses simulated NASA C-MAPSS data. Results must not be presented as proof of real-world industrial performance.

## 2. Dataset

Source: NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set.

Initial scope: FD001 only.

- Training engines: 100
- Test engines: 100
- Operating conditions: 1
- Fault modes: 1 (HPC degradation)
- Training observations: 20,631
- Test observations: 13,096
- Columns: 26
- Sensor measurements: 21
- Operating settings: 3

The original ZIP archives and extracted source files must remain unchanged.

## 3. Target definition

Primary target: uncapped Remaining Useful Life.

For training engine i at cycle t:

RUL(i,t) = T(i) - t

Where T(i) is the final observed cycle of training engine i.

Verified properties:

- Minimum RUL: 0
- Maximum RUL: 361
- Zero-RUL rows: 100
- Negative-RUL rows: 0
- Every training engine's final row has RUL = 0.

A 125-cycle capped target may be investigated later as a separate experiment. It is not the primary target.

## 4. Feature policy

Preserve all original columns in the raw dataset.

Initial candidate sensor set excludes only the six sensors constant across the complete FD001 training set:

- sensor_1
- sensor_5
- sensor_10
- sensor_16
- sensor_18
- sensor_19

Retain sensor_6, despite its low variability, for the initial candidate feature set.

Retain all three operating settings.

The cycle number may be used as a predictor.

Do not use the engine identifier as a predictive feature.

Feature selection must use training data only. Any later feature-selection experiment must be documented separately.

## 5. Validation design

Use an engine-level 80/20 holdout split of the 100 training engines.

- 80 engines for model fitting.
- 20 separate engines for validation.
- Fixed random seed: 42.
- All observations belonging to one engine must remain in the same partition.
### Primary validation evaluation unit

The primary validation task must simulate the official C-MAPSS test task, where each engine is observed before failure.

For each of the 20 validation engines:

- Determine its true failure cycle from its complete training trajectory. Use this only to establish ground truth, never as model input.
- Use a separate NumPy random-number generator with fixed seed 42 to select an integer cutoff cycle uniformly between the ceiling of 70% and the floor of 90% of that engine's lifetime, inclusive.
- Generate model inputs using observations available only up to and including the selected cutoff.
- Hide all observations after the cutoff from feature construction and prediction.
- Calculate ground-truth RUL as the true failure cycle minus the selected cutoff cycle.
- Generate exactly one primary RUL prediction per validation engine.

The 20 cutoff cycles must be reproducible and recorded in the experiment manifest. Every baseline and candidate model must use the same 20 engines, cutoff cycles, and observations.

Primary validation MAE, RMSE, and NASA score must use these 20 predictions and their corresponding ground-truth RUL labels.

An optional secondary trajectory evaluation may use observations only up to each engine's selected cutoff. Report its metrics and observation count separately. It must not replace or be mixed with the primary evaluation.

The official test evaluation remains one prediction from the last observed cycle of each of the 100 test engines, evaluated against the provided official RUL labels. Never use official test labels for model selection or tuning.
Never randomly split individual rows across training and validation.

Any learned preprocessing, scaling, imputation, or feature transformation must be fitted using the training partition only.

The validation partition is for model comparison and selection, not final test reporting.

## 6. Baselines

Evaluate at least these two baselines:

1. Constant baseline: predict the median RUL calculated from the model-training partition.
2. Cycle-age baseline: estimate RUL using the median final training cycle minus the observed cycle, with negative estimates clipped to zero.

All baseline parameters must be calculated using the model-training partition only.

## 7. Candidate models

Consider the following model families:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Additional models, such as XGBoost, require a documented justification and reproducible configuration.

Use identical validation engines and evaluation observations for every candidate model.

Do not tune models against the official test set.

## 8. Evaluation metrics

Primary metrics:

- Mean Absolute Error (MAE), measured in cycles.
- Root Mean Squared Error (RMSE), measured in cycles.

Additional metric:

NASA asymmetric RUL scoring function.

For prediction error d = predicted RUL - actual RUL:

- If d < 0: score contribution = exp(-d/13) - 1.
- If d >= 0: score contribution = exp(d/10) - 1.

Lower scores are better.

Report the metric aggregation method and observation counts. Do not compare results calculated on different validation cohorts.

## 9. Leakage safeguards

- Keep all observations from an engine in one partition.
- Do not use future sensor observations to predict an earlier cycle.
- Derive training targets from training engine failure cycles only.
- Never use official test RUL labels for feature selection or model tuning.
- Do not fit preprocessing on validation or test data.
- Do not use engine identifiers as predictive features.
- Preserve the official test set until model selection is frozen.

## 10. Official test evaluation

After model selection:

1. Freeze the feature set and model configuration.
2. Refit the selected pipeline using all 100 training engines.
3. Evaluate once against the official FD001 test set.
4. Compare predictions with the 100 supplied test RUL labels.
5. Report MAE, RMSE, and NASA score.
6. Preserve the final predictions and evaluation results.

The official test set must not become a tuning dataset.

## 11. Acceptance criteria

A model cannot be declared successful solely because it achieves a low training error.

The selected model must:

- Beat the relevant baseline on validation MAE.
- Have its validation RMSE and NASA score reported.
- Use the same validation cohort as the baselines.
- Pass the leakage and reproducibility checks.
- Have a recorded configuration and random seed where applicable.

If a candidate does not outperform the baseline, report that result honestly.

No numerical performance threshold is assumed before baseline results are available.

## 12. Reproducibility requirements

Record:

- Dataset source and archive names.
- Dataset audit results.
- Feature definitions.
- Engine-level split and random seed.
- Model parameters.
- Software versions.
- Evaluation metrics.
- Prediction outputs.
- Any deviations from this specification.

Do not overwrite raw source data or silently change experimental settings.

## 13. Scope limitations

FD001 represents simulated turbofan degradation under one operating condition and one fault mode.

It does not establish performance across all real industrial equipment, operating conditions, or failure modes.

FD002, FD003, and FD004 are future expansion experiments and must have their own documented validation.

## 14. Execution status

Dataset download: COMPLETE  
Archive inspection: COMPLETE  
Extraction: COMPLETE  
FD001 structural audit: PASSED  
Sensor variability audit: COMPLETE  
Training RUL validation: PASSED  
Experiment specification: APPROVED  
Model training: NOT STARTED  
Official test evaluation: NOT STARTED

**No model results are claimed at this stage.**
