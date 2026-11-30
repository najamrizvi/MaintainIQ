# MaintainIQ FD004 ? Model Selection Decision

## Decision

**Selected model: Random Forest Regressor**

Selection status: APPROVED BY USER  
Decision stage: Validation-stage model selection  
Dataset: NASA C-MAPSS FD004

## Frozen configuration

- n_estimators: 200
- max_depth: 12
- min_samples_leaf: 5
- max_features: 0.8
- random_state: 42
- n_jobs: 1

No configuration changes were made.

## Validation results

| Candidate | MAE | RMSE | NASA score mean |
|---|---:|---:|---:|
| Median baseline | 73.620000 | 77.275999 | 5673.267912 |
| Cycle-only baseline | 62.546574 | 70.639864 | 8498.805180 |
| Linear regression | 35.910462 | 41.711991 | 412.826068 |
| Random Forest | 21.749333 | 26.949718 | 49.833191 |
| Gradient Boosting | 28.853745 | 33.622462 | 79.676193 |

Lower values are better.

## Paired bootstrap evidence

- Replications: 5,000
- Random seed: 42
- Sampling unit: validation engine
- Validation engines: 50
- Confidence intervals: 95% percentile
- All 15 model-level metric intervals independently reproduced.
- All 30 pairwise comparisons independently reproduced.

### Random Forest minus competing model

| Opponent | Metric | Difference | 95% confidence interval | Result |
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

## Rationale

Random Forest achieved the lowest observed MAE, RMSE, and NASA score mean among the five validation candidates.

The paired bootstrap indicates lower MAE and RMSE than every competing candidate. Its NASA score advantage over Gradient Boosting is inconclusive because the confidence interval includes zero.

The selection is based on the combined validation evidence and explicit user approval. The percentile intervals are not adjusted for multiple comparisons and should not be interpreted as definitive proof of generalization.

## Authorization and safeguards

- Validation training and evaluation: completed with explicit approval.
- Paired bootstrap: completed with explicit approval.
- Independent validation metric verification: PASS.
- Independent bootstrap verification: PASS.
- Model selection: APPROVED.
- Official test accessed: NO.
- Official test evaluation: NOT PERFORMED.
- Model artifacts saved: NO.
- Final deployment/generalization claim: NOT ESTABLISHED.

Official test evaluation requires separate explicit user authorization.
