# MaintainIQ ? FD002 Pre-Training Validation Report

**Report date:** 2026-11-28

**Status: PRE-TRAINING VALIDATION PASSED**

Model training is not authorized by this report.
Official test evaluation has not been performed.

## 1. Approved experiment specification

- Document: `FD002_EXPERIMENT_SPEC_DRAFT.md`
- Approval status: APPROVED ? experimental design frozen
- Approval date: 2026-11-28
- Dataset: NASA C-MAPSS FD002
- Primary target: uncapped RUL

## 2. Frozen engine-level split

- Training engines: 208
- Validation engines: 52
- Split RNG: NumPy `default_rng(42)`
- Engine IDs sorted before permutation: yes
- Exact assignments saved: yes
- Engine overlap: none
- Training source SHA-256: `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f`
- Split artifact SHA-256: `e8d8818efd1e626f74e7859d509e91c43480d0cf5e104f91e300fc7878d42b0a`

Artifact: `artifacts/fd002/validation_design/engine_split.json`

## 3. Frozen validation cutoffs

- Validation predictions: one per engine
- Cutoff RNG: separate NumPy `default_rng(42)`
- Cutoff range: inclusive 70%?90% of failure cycle
- Engine processing order: ascending ID
- Cutoff assignments: 52
- Target RUL minimum: 19
- Target RUL maximum: 75
- Target RUL mean: 39.5962

Artifact: `artifacts/fd002/validation_design/validation_cutoffs.json`

## 4. Operating-condition coverage

- training_trajectories: 43,083 observations
- validation_trajectories: 10,676 observations
- validation_cutoff_points: 52 observations

### Setting 1

- Training vs validation trajectory KS: 0.008772
- Training vs validation cutoff KS: 0.092345

### Setting 2

- Training vs validation trajectory KS: 0.011737
- Training vs validation cutoff KS: 0.097773

KS distances are descriptive distribution comparisons. They are not standalone pass/fail significance tests.

### Setting 3

- training_trajectories: {'60.0': 6417, '100.0': 36666}
- validation_trajectories: {'60.0': 1585, '100.0': 9091}
- validation_cutoff_points: {'60.0': 9, '100.0': 43}

- States represented at validation cutoffs: [60.0, 100.0]
- Both states represented at cutoff points: yes

## 5. Structural verification

- [x] source_hash_matches_frozen_artifacts
- [x] training_engines_exactly_208
- [x] validation_engines_exactly_52
- [x] no_engine_overlap
- [x] all_260_engines_accounted_for
- [x] 52_unique_cutoff_observations
- [x] both_setting_3_states_in_training
- [x] both_setting_3_states_in_validation_trajectories

**Structural checks passed: 8/8**

## 6. Assessment

The frozen engine split has complete engine coverage and no overlap. All 52 validation engines have reproducible cutoff assignments. The training and validation trajectory distributions for setting_1 and setting_2 are closely aligned in the recorded diagnostics. Both setting_3 states occur in the training and validation trajectories and at the selected validation cutoff points.

No material operating-condition coverage issue was identified that requires regenerating the frozen split.

## 7. Scope and authorization

- Dataset audits and validation-design checks: completed.
- Frozen split and cutoff artifacts: verified.
- Model training: NOT PERFORMED.
- Model tuning or selection: NOT PERFORMED.
- Official FD002 test data: NOT ACCESSED in this validation stage.
- Official test evaluation: NOT PERFORMED.

The next stage may prepare and verify the training implementation under the approved specification. Model training still requires explicit authorization.

FD001 remains formally closed and unchanged.
