# MaintainIQ — FD004 Final Evaluation Report

**Status:** OFFICIAL TEST EVALUATION COMPLETED AND INDEPENDENTLY VERIFIED  
**Date:** 2026-11-30

## 1. Executive Summary

The MaintainIQ FD004 predictive maintenance experiment completed its validation, paired-bootstrap comparison, approved model selection, and one-time official test evaluation.

The selected model was a Random Forest Regressor. It was fitted on all 249 FD004 training engines and evaluated against all 248 official test engines.

Independent recomputation verified all four final evaluation metrics.

## 2. Source Data and Integrity

| Dataset | Rows | Engines |
|---|---:|---:|
| FD004 training | 61,249 | 249 |
| FD004 official test | 41,214 | 248 |
| Official RUL labels | 248 | 248 |

All source files passed SHA-256 verification.

| Source file | SHA-256 |
|---|---|
| train_FD004.txt | `27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218` |
| test_FD004.txt | `1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5` |
| RUL_FD004.txt | `196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1` |

The official test preflight verified:
- 41,214 rows and 26 columns.
- Engine IDs 1–248.
- Continuous cycle sequences.
- Finite source values.
- 248 finite, nonnegative RUL labels.
- Test/RUL engine-count alignment.

All 25 predictors were retained.

## 3. Experimental Design

- Engine-level validation split: 199 training engines and 50 validation engines.
- Random seed: 42.
- Validation cutoff range: 70–90% of each engine trajectory, inclusive.
- One validation cutoff per validation engine.
- Training RUL derived from each training engine's terminal cycle.
- Validation and training engine groups remained disjoint.
- Official test data was withheld during candidate training, validation, bootstrap, and model selection.

## 4. Validation Candidate Results

| Candidate | MAE | RMSE | NASA score mean |
|---|---:|---:|---:|
| Median baseline | 73.620000 | 77.275999 | 5673.267912 |
| Cycle-only baseline | 62.546574 | 70.639864 | 8498.805180 |
| Linear regression | 35.910462 | 41.711991 | 412.826068 |
| Random Forest | 21.749333 | 26.949718 | 49.833191 |
| Gradient Boosting | 28.853745 | 33.622462 | 79.676193 |

Lower values are better for all reported metrics.

## 5. Paired Bootstrap and Model Selection

The paired bootstrap used:
- 5,000 replications.
- Random seed 42.
- 50 validation engines.
- 95% percentile confidence intervals.
- Shared engine-resampling indices for paired model comparisons.

Independent verification reproduced the candidate confidence intervals and all 30 pairwise metric comparisons.

Random Forest versus Gradient Boosting:
- MAE difference (RF minus GB): -7.104412; 95% CI [-11.033800, -3.260001].
- RMSE difference: -6.672744; 95% CI [-11.437654, -1.880724].
- NASA mean-score difference: -29.843003; 95% CI [-84.412322, 28.123748].

The MAE and RMSE intervals favored Random Forest. The NASA score interval included zero, so that comparison was inconclusive.

Random Forest was also significantly better than the median, cycle-only, and linear regression candidates on the three compared metrics under the unadjusted paired-bootstrap intervals.

Following review of the validation results and bootstrap evidence, the user explicitly approved Random Forest as the selected FD004 model.

## 6. Frozen Final Model Configuration

**Model:** RandomForestRegressor

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| max_depth | 12 |
| min_samples_leaf | 5 |
| max_features | 0.8 |
| random_state | 42 |
| n_jobs | 1 |

The configuration was not changed during official test evaluation.

## 7. Official Test Evaluation

Following explicit user authorization, the selected Random Forest was fitted on all 61,249 training observations from 249 engines.

One prediction was generated from the final observed row of each of the 248 official test engines. The corresponding official RUL labels were used for the one-time final evaluation.

### Final official test metrics

| Metric | Result |
|---|---:|
| MAE | **27.936324010** |
| RMSE | **38.538907458** |
| NASA score sum | **903006.656921016** |
| NASA score mean | **3641.155874682** |

## 8. Independent Verification

The saved prediction CSV and metrics JSON were independently checked.

| Verification | Result |
|---|---|
| Prediction rows | 248 — PASS |
| Unique engine IDs | 248 — PASS |
| Engine ordering | PASS |
| Actual RUL alignment with official labels | PASS |
| Finite predictions | PASS |
| MAE recomputation | PASS |
| RMSE recomputation | PASS |
| NASA score sum recomputation | PASS |
| NASA score mean recomputation | PASS |
| Frozen model configuration | PASS |
| Final evaluation status | PASS |

The independently recomputed NASA score sum was 903006.656921015, compared with the recorded 903006.656921016. The negligible floating-point difference passed the verification tolerance.

### Final output artifact hashes

| Artifact | SHA-256 |
|---|---|
| fd004_final_test_predictions.csv | `d067b65fc565ddfcb545729594830768d140a4c0ba267062c1009b04c1772385` |
| fd004_final_test_metrics.json | `b654c4b284f00c830a5ec4b5ade98a3f1e72b46d2d6628ff85457840074f123a` |

## 9. Output Locations

- Predictions: `artifacts/fd004/final_evaluation/fd004_final_test_predictions.csv`
- Metrics: `artifacts/fd004/final_evaluation/fd004_final_test_metrics.json`
- Validation results: `artifacts/fd004/candidate_experiment/results/`
- Paired bootstrap results: `artifacts/fd004/paired_bootstrap/`
- Model selection decision: `reports/FD004_MODEL_SELECTION_DECISION.md`
- This report: `reports/FD004_FINAL_EVALUATION_REPORT.md`

## 10. Governance and Safeguards

- Candidate training and validation were explicitly authorized.
- Paired bootstrap was explicitly authorized.
- Random Forest selection was explicitly approved.
- Official test preflight was explicitly authorized.
- Final training and official test evaluation were explicitly authorized.
- Official test results were not used to change model selection or tune parameters.
- Final evaluation was performed once.
- No model binary was saved.
- No existing artifacts were deleted.
- Independent verification did not retrain the model, generate new predictions, or repeat the official evaluation.

## 11. Final Project Status

**FD004: COMPLETED**

The FD004 validation experiment, paired-bootstrap analysis, approved model selection, one-time official test evaluation, and independent metric verification are complete.

The final Random Forest achieved an official test MAE of 27.936324010 and RMSE of 38.538907458.

---

*MaintainIQ — Predictive Maintenance Intelligence Platform*
