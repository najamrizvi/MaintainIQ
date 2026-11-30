# MaintainIQ FD004 — Pre-Training Audit Report

**Date:** 30 November 2026  
**Experiment:** NASA C-MAPSS FD004  
**Status:** READ-ONLY TRAINING PREFLIGHT PASSED — PENDING USER AUTHORIZATION

## 1. Executive Summary

The FD004 experiment specification, implementation, validation design, prepared datasets, and five candidate model configurations have passed the read-only pre-training audit.

The training preflight completed successfully with all 23 checks passing.

**No model training has been performed.** No model predictions, bootstrap execution, or official test evaluation have occurred.

Training remains unauthorized and blocked pending separate explicit user approval.

## 2. Approved Experiment Design

- Dataset: NASA C-MAPSS FD004
- Training source: `data/raw/extracted/train_FD004.txt`
- Training source SHA-256: `27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218`
- Engine split: 80/20, using `default_rng(42)` on sorted engine IDs
- Training engines: 199
- Validation engines: 50
- Validation cutoff range: 70%–90%, inclusive
- Cutoff random seed: 42
- Predictors: all 25 approved features
- Metadata column: `unit`
- Feature exclusions: none

## 3. Prepared Dataset Verification

| Dataset | Rows | Engines | Columns |
|---|---:|---:|---:|
| Training observations | 48,731 | 199 | 27 |
| Validation cutoff | 50 | 50 | 27 |

Training dataset:
- File: `artifacts/fd004/prepared/train_observations.csv.gz`
- SHA-256: `8f93b9ae5ed17ba74caf371fc160013735311fe954823d1d66622febd0aa06a6`

Validation dataset:
- File: `artifacts/fd004/prepared/validation_cutoff.csv.gz`
- SHA-256: `05a106d5110c6fd1309ae6dee2a1967dbb2cffd5d2df7898e518e2537aa6b9ec`

Verified:
- Dataset dimensions and column order
- Dataset hashes against the preparation manifest and proposal
- Training/validation engine separation
- Complete expected engine membership
- Finite numeric values
- Nonnegative RUL values
- Final training RUL equals zero for every training engine
- One validation cutoff row per engine
- No post-cutoff validation observations

## 4. Frozen Candidate Configurations

Five candidates are approved for the proposed validation experiment:

1. `median_baseline` — constant median predictor.
2. `cycle_only_baseline` — StandardScaler and LinearRegression using cycle.
3. `linear_regression` — StandardScaler and LinearRegression using all 25 predictors.
4. `random_forest` — 200 trees, maximum depth 12, minimum leaf size 5, max_features 0.8, random_state 42, n_jobs 1.
5. `gradient_boosting` — 150 estimators, learning rate 0.05, maximum depth 2, minimum leaf size 5, squared_error loss, random_state 42.

No candidate has been fitted.

## 5. Evaluation Plan

Proposed metrics:
- MAE
- RMSE
- NASA score sum
- NASA score mean

Proposed paired bootstrap:
- Sampling unit: validation engine
- Validation engines: 50
- Replications: 5,000
- Random seed: 42
- Confidence interval: 95% percentile
- Same resampled engine indices for each model pair

Bootstrap execution remains unauthorized.

Model selection will require validation comparison, paired-bootstrap interpretation, and separate user approval.

## 6. Read-Only Preflight Results

All 23 preflight checks passed:

- Frozen engine split status
- Frozen validation cutoff status
- Coverage diagnostics status
- Preparation manifest status
- Configuration proposal status
- Training source SHA-256
- Split integrity checks
- Cutoff integrity checks
- Coverage diagnostic integrity checks
- Preparation integrity checks
- Frozen engine partition
- Validation cutoff record count
- Approved 25-predictor policy
- Prepared training dataset SHA-256
- Prepared validation dataset SHA-256
- Prepared dataset dimensions and columns
- Prepared dataset engine partition
- Finite values and RUL integrity
- Five frozen candidate configurations
- Training authorization remains false
- Bootstrap authorization remains false
- Official-test access remains false
- Candidate results directory empty

**Preflight result: PASS**

## 7. Storage Status

At preflight:
- Drive: C:
- Total capacity: 121.17 GB
- Available space: 9.49 GB

Storage-conscious execution remains required:
- Random Forest uses `n_jobs=1`.
- Avoid duplicate model artifacts.
- Do not delete existing files without explicit user approval.
- Recheck available storage before any training.

## 8. Authorization and Safety Status

| Activity | Status |
|---|---|
| Specification approval | APPROVED |
| Implementation and preparation | AUTHORIZED |
| Configuration proposal | AUTHORIZED |
| Read-only training preflight | COMPLETED |
| Model training | NOT AUTHORIZED |
| Model prediction | NOT PERFORMED |
| Bootstrap execution | NOT AUTHORIZED |
| Model selection | PENDING |
| Official test access | NOT PERFORMED |
| Official test evaluation | NOT AUTHORIZED |

The official test files `test_FD004.txt` and `RUL_FD004.txt` were not accessed by the preflight.

No model artifacts were created.

## 9. Audit Artifacts

Key artifacts:

- `artifacts/fd004/validation_design/engine_split.json`
- `artifacts/fd004/validation_design/validation_cutoffs.json`
- `artifacts/fd004/validation_design/coverage_diagnostics.json`
- `artifacts/fd004/prepared/preparation_manifest.json`
- `artifacts/fd004/candidate_experiment/model_configuration_proposal.json`
- `experiments/fd004/06_training_preflight.py`

The preflight script is read-only and does not fit models, generate predictions, execute bootstrap, or write experiment artifacts.

## 10. Final Decision Gate

**FD004 is READY FOR A SEPARATE TRAINING AUTHORIZATION DECISION.**

Readiness is not authorization.

The next step requires the user's explicit approval to train and evaluate the five frozen candidate configurations on the prepared training and validation datasets.

Until that approval is given:
- Do not run model training.
- Do not generate predictions.
- Do not execute paired bootstrap.
- Do not access official test data.
- Do not alter frozen experiment specifications or configurations.

---

**Final status: PRE-TRAINING AUDIT PASSED — STOPPED PENDING USER APPROVAL.**

