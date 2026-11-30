# MaintainIQ — FD002 Model Comparison Report

**Status:** Completed  
**Date:** 2026-11-28  
**Dataset:** NASA C-MAPSS FD002

## 1. Executive Summary

FD002 candidate evaluation compared Linear Regression, Random Forest, and Gradient Boosting against constant-median and cycle-age baselines.

Random Forest achieved the strongest observed validation metrics. However, paired bootstrap comparisons did not establish statistically conclusive superiority over Gradient Boosting. Gradient Boosting was therefore retained as the deployment candidate because its model artifact was dramatically smaller.

The official test set was not accessed during candidate evaluation, baseline comparison, or model selection.

## 2. Experimental Design

- Training engines: 208
- Validation engines: 52
- Training observations: 43,083
- Predictors: 25
- Engine-level split: deterministic NumPy permutation, seed 42
- Validation predictions: one prediction per engine
- Validation cutoff selection: deterministic, separate RNG seed 42
- Training target: uncapped per-engine maximum cycle minus current cycle
- Linear Regression scaling: StandardScaler inside a pipeline, fitted on training data only
- Hyperparameter tuning: not performed

Predictors comprised cycle, three operating settings, and sensors 1–21. Engine identifier was excluded.

## 3. Baseline and Candidate Results

All metrics below are validation results over the same 52 engines. Lower values are better.

| Model | MAE | RMSE | NASA score mean |
|---|---:|---:|---:|
| Constant Median | 63.4038 | 65.0380 | 1222.3060 |
| Cycle-age Baseline | 40.0485 | 45.8201 | 316.5571 |
| Linear Regression | 29.0284 | 33.8187 | 80.1322 |
| Random Forest | 16.7065 | 21.8279 | 14.6879 |
| Gradient Boosting | 19.1267 | 24.3580 | 24.7519 |

Both tree-based candidates substantially improved on the baselines. Random Forest had the best observed validation score on all three metrics.

## 4. Paired Bootstrap Comparison

A paired nonparametric bootstrap was performed using:

- Resampling unit: validation engine
- Validation engines: 52
- Repetitions: 10,000
- Random seed: 42
- Confidence intervals: 95% percentile intervals
- Pairing: identical resampled engine indices for every model
- Difference convention: model A minus model B
- Lower metric values indicate better performance.

### Random Forest versus Gradient Boosting

| Metric | RF − GB | 95% confidence interval |
|---|---:|---:|
| MAE | -2.4202 | [-6.1490, 1.3614] |
| RMSE | -2.5301 | [-6.2006, 1.3756] |
| NASA score mean | -10.0641 | [-27.4897, 2.0720] |

All three intervals include zero. Therefore, although Random Forest had better observed validation metrics, the bootstrap comparison did not establish a conclusive difference between Random Forest and Gradient Boosting.

The bootstrap proportion is a descriptive fraction of replicates favoring one model, not a posterior probability.

### Comparison with Baselines

The 95% confidence intervals for Random Forest and Gradient Boosting versus both baselines excluded zero for MAE, RMSE, and NASA score mean. This supports the conclusion that both tree-based candidates outperformed the baselines on this validation sample.

## 5. Artifact Size and Deployment Considerations

| Candidate | Artifact size |
|---|---:|
| Linear Regression | 2,681 bytes |
| Gradient Boosting | 175,224 bytes |
| Random Forest | 1,096,388,737 bytes |

The Random Forest artifact was approximately 1.10 GB, while the Gradient Boosting artifact was approximately 171.1 KiB.

This substantial storage difference was a material deployment consideration. The Random Forest artifact is retained; deletion was not authorized.

## 6. Reproducibility and Test Isolation

The paired-bootstrap summary records:

- Status: PAIRED_BOOTSTRAP_COMPLETED
- Candidate prediction and baseline prediction inputs hashed
- Validation targets hashed
- Candidate metrics input hashed
- 30 pairwise metric comparisons generated
- Models not retrained during bootstrap
- Hyperparameter tuning not performed
- Official test not accessed

Software versions:

- Python 3.12.3
- NumPy 2.2.6
- pandas 2.2.3
- scikit-learn 1.6.1
- joblib 1.4.2

## 7. Decision

Gradient Boosting was selected as the FD002 deployment candidate because it provided strong validation performance, substantially outperformed both baselines, and had a dramatically smaller artifact than Random Forest.

This is a practical deployment decision, not a claim that Gradient Boosting had better observed predictive metrics. Random Forest had better observed validation metrics, but the paired bootstrap did not establish statistically conclusive superiority.

The candidate comparison and model selection were completed without accessing the official test set.

## 8. Evidence Artifacts

- `artifacts/fd002/candidate_experiment/results/candidate_metrics.json`
- `artifacts/fd002/candidate_experiment/results/candidate_predictions.csv`
- `artifacts/fd002/paired_bootstrap/paired_bootstrap_summary.json`
- `artifacts/fd002/paired_bootstrap/paired_bootstrap_comparisons.csv`
- `artifacts/fd002/candidate_experiment/fd002_model_selection_decision.json`

---
**MaintainIQ | FD002 Model Comparison**
