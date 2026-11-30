# MaintainIQ — FD003 Final Evaluation Report

**Status:** OFFICIAL TEST EVALUATION COMPLETED
**Date:** 2026-11-30
**Dataset:** NASA C-MAPSS FD003

## 1. Executive Summary

The MaintainIQ FD003 experiment completed validation, paired-bootstrap comparison, approved model selection, and one-time official test evaluation.

The user-approved selected model was Gradient Boosting Regressor. It was fitted using all 100 FD003 training engines and evaluated on all 100 official test engines.

The official evaluation record reports the final metrics and confirms that the evaluation was completed once. Independent verification of the official predictions and metrics passed.

## 2. Source Data and Integrity

| Dataset | Rows | Engines |
|---|---:|---:|
| FD003 training | 24,720 | 100 |
| FD003 official test input | 16,596 | 100 |
| Official RUL labels | 100 | 100 |

Source SHA-256:

| Source | SHA-256 |
|---|---|
| Training | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| Test input | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| Official RUL | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |

## 3. Predictor Policy

The final model used 19 predictors:

- `cycle`
- `setting_1`, `setting_2`
- `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`
- `sensor_8`, `sensor_9`, `sensor_10`, `sensor_11`, `sensor_12`
- `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`
- `sensor_20`, `sensor_21`

Constant predictors excluded under the approved policy were `setting_3`, `sensor_1`, `sensor_5`, `sensor_16`, `sensor_18`, and `sensor_19`.

## 4. Selected Model Configuration

**Algorithm:** `sklearn.ensemble.GradientBoostingRegressor`

| Parameter | Value |
|---|---:|
| n_estimators | 150 |
| learning_rate | 0.05 |
| max_depth | 2 |
| min_samples_leaf | 5 |
| loss | `squared_error` |
| random_state | 42 |

The model selection decision was approved on 2026-11-29 using validation evidence. The official test results were not used to change the selected model or its configuration.

## 5. Official Test Evaluation

One prediction was generated from the final observed cycle of each official test engine.

| Metric | Result |
|---|---:|
| MAE | **31.819927298** |
| RMSE | **42.527149502** |
| NASA score sum | **658364.245007479** |
| NASA score mean | **6583.642450075** |

The official evaluation record identifies the evaluation status as `COMPLETED_ONCE`.

## 6. Independent Verification

The project verification record confirms that independent verification of the FD003 official evaluation passed 13 checks.

The saved official prediction file contains the final predictions:

`artifacts/fd003/final_evaluation/FD003_official_test_predictions.csv`

The structured final evaluation record is:

`artifacts/fd003/final_evaluation/FD003_FINAL_EVALUATION_REPORT.json`

## 7. Software Versions

| Package | Version |
|---|---|
| NumPy | 2.2.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |

## 8. Governance and Safeguards

- Validation experiment and paired-bootstrap comparison were completed before final evaluation.
- Gradient Boosting was explicitly approved as the selected FD003 model.
- Official test evaluation was separately authorized.
- Official test evaluation was completed once.
- Official test results did not influence model selection or tuning.
- No final model binary was saved.
- Existing validation and official evaluation artifacts were preserved.

## 9. Final Project Status

**FD003: COMPLETED**

The validation experiment, paired-bootstrap comparison, approved model selection, one-time official test evaluation, and independent verification are complete.

---

*MaintainIQ — Predictive Maintenance Intelligence Platform*
