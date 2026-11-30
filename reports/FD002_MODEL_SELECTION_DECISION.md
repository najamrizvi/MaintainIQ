# MaintainIQ — FD002 Model Selection Decision

**Decision date:** 2026-11-28  
**Experiment:** NASA C-MAPSS FD002  
**Decision status:** FINAL_MODEL_SELECTED_TEST_EVALUATION_AUTHORIZED

## 1. Selected Model

**Gradient Boosting Regressor**

Frozen configuration:

- n_estimators: 150
- learning_rate: 0.05
- max_depth: 2
- min_samples_leaf: 5
- loss: squared_error
- random_state: 42

## 2. Validation Evidence

Validation results across 52 engines:

| Metric | Gradient Boosting |
|---|---:|
| MAE | 19.1267 |
| RMSE | 24.3580 |
| NASA score mean | 24.7519 |

Random Forest achieved better observed validation metrics:

| Metric | Random Forest | Gradient Boosting |
|---|---:|---:|
| MAE | 16.7065 | 19.1267 |
| RMSE | 21.8279 | 24.3580 |
| NASA score mean | 14.6879 | 24.7519 |

## 3. Statistical Comparison

The 10,000-repetition paired bootstrap used the same resampled validation-engine indices for both candidates.

| Difference (RF − GB) | 95% percentile interval |
|---|---:|
| MAE | [-6.1490, 1.3614] |
| RMSE | [-6.2006, 1.3756] |
| NASA score mean | [-27.4897, 2.0720] |

All intervals include zero. The evidence does not establish statistically conclusive superiority of Random Forest over Gradient Boosting.

## 4. Deployment Practicality

| Candidate | Serialized artifact |
|---|---:|
| Random Forest | 1,096,388,737 bytes |
| Gradient Boosting | 175,224 bytes |

Gradient Boosting provides a substantially smaller artifact. This matters for storage and deployment practicality.

Random Forest's artifact is retained. Its deletion has not been authorized.

## 5. Decision Rationale

Gradient Boosting was selected as the practical deployment candidate because:

1. It substantially outperformed both validation baselines.
2. Its validation performance was competitive with Random Forest.
3. Paired bootstrap intervals did not establish conclusive Random Forest superiority.
4. Its serialized artifact was dramatically smaller.

This decision does not imply that Gradient Boosting achieved the lowest observed validation errors. Random Forest did. The selection reflects the combined statistical evidence and practical storage constraints.

## 6. Test Isolation and Authorization

At the time of this decision:

- Official test data had not been accessed.
- Hyperparameter tuning was not authorized.
- Further test-based model selection was not authorized.
- Official test evaluation was authorized exactly once.
- Random Forest artifact deletion was not authorized.

The selected configuration was frozen before official test evaluation.

## 7. Final Decision

**Selected candidate:** Gradient Boosting Regressor  
**Configuration:** Frozen as specified above  
**Official test evaluation:** Authorized once  
**Further test-based selection:** Not authorized  
**Hyperparameter tuning:** Not authorized

---
**MaintainIQ | FD002 Model Selection Decision**
