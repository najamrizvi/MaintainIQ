# MaintainIQ — FD002 Experiment Specification

Status: APPROVED — experimental design frozen
Dataset: NASA C-MAPSS FD002
Stage: Experiment design only; no model training authorized

## 1. Objective

Develop and evaluate Remaining Useful Life (RUL) prediction models
for FD002, which contains multiple changing operating conditions.

FD002 is a separate experiment from FD001. FD001 results and
artifacts must remain unchanged.

## 2. Dataset scope

Use the original extracted FD002 training data:

- train_FD002.txt
- 260 training engines
- 53,759 observations
- 26 numeric columns

Primary target: uncapped RUL.

Training RUL is calculated independently within each engine:

RUL = engine maximum observed training cycle - current cycle

Retain all three operating settings and all 21 sensors initially.
No sensor will be excluded solely because of low cardinality.

The official test files and RUL labels are reserved for final evaluation.
They must not be used for training, model selection, or tuning.

## 3. Frozen validation split

Use an engine-level split:

- 208 training engines (80%)
- 52 validation engines (20%)
- Random seed: 42

Reproducible split procedure:

1. Obtain the unique training engine IDs.
2. Sort the engine IDs in ascending order.
3. Generate a permutation using NumPy
   `default_rng(42).permutation(sorted_engine_ids)`.
4. Assign the first 52 permuted IDs to validation.
5. Assign the remaining 208 IDs to training.
6. Save the exact sorted training and validation engine IDs
   as experiment artifacts.

The split must be generated only once and then frozen.
All observations belonging to an engine must remain in one partition.
No engine may appear in both partitions.

Subsequent experiments must reuse the saved engine assignments.
Do not regenerate the split to obtain more favorable results.

## 4. Validation cutoff design

Use one validation prediction per validation engine.

For each validation engine, select one cutoff cycle uniformly
from the inclusive range:

- Lower bound: ceil(0.70 * engine failure cycle)
- Upper bound: floor(0.90 * engine failure cycle)

Use a separate NumPy random generator with seed 42 for cutoff
selection. Process validation engine IDs in ascending order so
the engine-to-cutoff mapping is reproducible.

Use an inclusive integer sampling operation.

Validation target:

RUL = engine failure cycle - selected cutoff cycle

Only observations at or before the selected cutoff may be used
to construct that engine's prediction features.

Future observations must remain hidden from feature construction.

Save each validation engine's selected cutoff and target as
an experiment artifact.

## 5. Operating-condition coverage safeguards

FD002 operating conditions change throughout individual engine lives.
The audit confirmed that all training and test engines experience
multiple values of setting_1, setting_2, and both setting_3 states.

Before model training, inspect the frozen training/validation split.

Compare operating-condition coverage at three levels:

1. Complete training-engine trajectories.
2. Complete validation-engine trajectories.
3. The 52 selected validation prediction-cutoff observations.

For setting_1, setting_2, and setting_3:

- Report counts, ranges, quantiles, and descriptive distributions.
- Compare training and validation trajectory distributions.
- Separately report the distribution at validation cutoff points.
- Check representation of both setting_3 states in the training
  and validation trajectory populations.
- Report which setting_3 states occur at validation cutoff points.
- Identify meaningful distribution imbalances or coverage gaps.

Do not require exact three-setting combination matches.
Do not create artificial operating-condition labels without
a separately justified and documented method.

Do not silently redraw the frozen split if an imbalance is observed.
If a material coverage problem is identified, pause before training
and document a proposed protocol amendment for review.

All three operating settings must remain available as model features.

## 6. Initial feature policy

The initial experiment uses point-in-time features:

- Engine cycle
- setting_1
- setting_2
- setting_3
- sensor_1 through sensor_21

For each validation engine, construct exactly one feature row
using the readings at its selected cutoff cycle.

Do not use future observations, rolling windows, smoothing,
historical aggregation, or post-cutoff information in this
initial experiment.

Training uses eligible cycle-level observations from the 208
training engines. Each training row receives its RUL target
calculated within its own engine.

No feature selection based on validation outcomes is permitted
without a separately documented experiment.

Any learned preprocessing must be fitted on training data only.
Validation data must not influence preprocessing fit.

## 7. Model comparison plan

The planned comparison includes:

- Constant-median RUL baseline
- Cycle-age-only baseline
- Linear Regression using the initial feature set
- Random Forest using the initial feature set
- Gradient Boosting using the initial feature set

Baseline definitions:

- Constant-median baseline: predict the median RUL of the
  training observations for every validation engine.
- Cycle-age-only baseline: fit a simple linear regression using
  engine cycle as its sole predictor on training observations.
  Evaluate it on the validation cutoff cycle.

Both baselines must use training data only.

FD001's selected model is not automatically assumed to be the
best model for FD002.

Model configurations, preprocessing, and candidate-specific
feature engineering must be documented and frozen before
the corresponding experiment is executed.

## 8. Evaluation metrics and uncertainty

Report at minimum:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- NASA asymmetric scoring function

Report one prediction and one target per validation engine,
along with aggregate metrics and per-engine errors.

Where models are compared, evaluate them on the exact same
52 validation engines and use paired comparisons.

Any bootstrap uncertainty analysis must resample engines as
the independent evaluation units, not individual time-series rows.

Use the same resampled engine indices when comparing models.
Report the bootstrap method, seed, repetitions, confidence
intervals, and valid replicate counts.

### Training and validation weighting clarification

The initial training objective uses eligible cycle-level observations.
Consequently, engines with longer trajectories contribute more
training observations and therefore receive greater weight in the
observation-level training objective.

Validation uses exactly one prediction per engine, giving every
validation engine equal weight in the aggregate evaluation metrics.

This difference is intentional and must be disclosed when reporting
results. Report the number of training observations contributed by
each engine and retain per-engine validation predictions.

Do not describe the training and validation objectives as
equally engine-weighted.

## 9. Leakage safeguards

- Never split individual rows randomly across partitions.
- Never allow an engine to cross the training/validation boundary.
- Never expose observations after a validation cutoff.
- Never calculate training targets using validation-engine data.
- Fit preprocessing on training data only.
- Never use validation outcomes to fit preprocessing.
- Do not use official test outcomes for model selection.
- Do not tune against the official test set.
- Preserve original raw archives and extracted source files.
- Preserve the frozen split and cutoff assignments across experiments.

## 10. Official test evaluation

The official FD002 test set is reserved for one final evaluation
after model selection and configuration are frozen.

The final evaluation must use the provided FD002 test RUL labels
and the final observed row for each test engine.

No retraining or tuning may be performed using official test results.

## 11. Approval requirements

This document is a proposed protocol, not authorization to train.

Before implementation, review and approve:

1. The deterministic 208/52 engine-level split.
2. Saving and reusing the exact engine assignments.
3. The one-cutoff-per-validation-engine approach.
4. The separate deterministic cutoff random generator.
5. The operating-condition coverage checks.
6. The point-in-time feature policy.
7. The uncapped RUL target.
8. The baseline definitions and model comparison plan.
9. The evaluation metrics and engine-level bootstrap policy.
10. The single final official test evaluation safeguard.

No model training or official test evaluation is authorized
until the revised specification is reviewed and approved.


## 12. Approval record

Approval status: APPROVED
Approval date: 2026-11-28

The FD002 experimental design is approved and frozen.

Authorized next stage:
- Implement the deterministic engine-level split.
- Generate and save validation cutoff assignments.
- Verify operating-condition coverage.
- Produce the pre-training validation report.

Model training is NOT yet authorized.
Official test evaluation is NOT yet authorized.

Any change to the approved experimental design requires
documented justification and explicit review.
