# MaintainIQ — Artifact Structure and Integration Standard

**Document status:** Established  
**Date:** 2026-11-29  
**Completed datasets:** FD001 and FD002  
**Upcoming datasets:** FD003 and FD004

## 1. Purpose

This document records the artifact organization used by MaintainIQ, preserves the historical FD001 and FD002 layouts, and establishes a consistent directory convention for future experiments.

The objective is reproducibility, clear evidence separation, and storage-efficient project maintenance.

## 2. Completed Experiment Status

FD001 and FD002 have completed their official test evaluations.

Both datasets have:
- A documented model comparison.
- A documented model-selection decision.
- A final evaluation report.
- Saved candidate and baseline evidence.
- A frozen final model and official test predictions.
- Recorded evaluation metrics and reproducibility metadata.

FD002 additionally has a dedicated pre-training validation report.

Neither completed experiment is to be retrained, retuned, or subjected to further official-test evaluation as part of routine project progression.

## 3. Existing FD001 Structure

FD001 currently uses:

artifacts/fd001/
- baselines/
- candidate_results/
- figures/
- final_evaluation/
- models/
- predictions/
- prepared/
- split_manifest.json
- split_manifest.pre-cutoff.json

Candidate model files are stored in `models/`, while comparison results and associated evidence are stored in `candidate_results/`.

The final model, predictions, and metrics are stored in `final_evaluation/`.

## 4. Existing FD002 Structure

FD002 currently uses:

artifacts/fd002/
- baselines/
- candidate_experiment/
  - results/
- final_evaluation/
- paired_bootstrap/
- prepared/
- validation_design/

Candidate configuration and model-selection decision metadata are stored under `candidate_experiment/`. Candidate models, predictions, and metrics are under its `results/` directory.

Paired-bootstrap evidence and validation-design artifacts have dedicated directories.

## 5. Canonical Structure for FD003 and FD004

Future experiments will use the following standard:

artifacts/fd003/
- validation_design/
- prepared/
- baselines/
- candidate_experiment/
  - results/
- paired_bootstrap/
- final_evaluation/

FD004 will follow the same structure.

### Directory responsibilities

| Directory | Responsibility |
|---|---|
| validation_design/ | Engine splits, cutoffs, coverage checks, design manifests |
| prepared/ | Prepared features, targets, and preparation metadata |
| baselines/ | Baseline metrics and predictions |
| candidate_experiment/ | Candidate configuration and experiment decisions |
| candidate_experiment/results/ | Candidate models, metrics, and predictions |
| paired_bootstrap/ | Paired comparison summaries and confidence intervals |
| final_evaluation/ | One-time official test evaluation, predictions, metrics, and final model |

The canonical structure is intended for future experiments. It does not require reorganizing completed datasets.

## 6. Preservation and Storage Rules

The following rules apply:

1. Existing FD001 and FD002 artifacts must remain at their current paths.
2. No model, dataset, prediction, or evidence artifact may be deleted without explicit user approval.
3. Do not duplicate large model files merely to standardize directory names.
4. Do not copy prepared datasets unnecessarily.
5. Avoid unnecessary model serialization and duplicate archives.
6. Keep official test evaluation outputs isolated from validation evidence.
7. Preserve execution markers and integrity metadata.
8. Record hashes for important inputs and outputs where the experiment workflow supports them.
9. Maintain storage headroom before creating large artifacts.
10. Prefer reusing verified artifacts over regenerating them.

The FD001 and FD002 Random Forest artifacts are explicitly preserved.

## 7. Official Test Isolation

For each dataset:

- Validation is used for candidate comparison and model selection.
- The final model configuration must be frozen before official test evaluation.
- Official test evaluation is performed exactly once.
- Test results must not be used for hyperparameter tuning or further model selection.
- Final evaluation artifacts must be retained as immutable evidence.

FD001 and FD002 official test evaluations are already complete. Their test data and results must not be accessed again for model-selection purposes.

## 8. Documentation Convention

The reports directory uses the following core report names:

- `FD00X_MODEL_COMPARISON_REPORT.md`
- `FD00X_MODEL_SELECTION_DECISION.md`
- `FD00X_FINAL_EVALUATION_REPORT.md`

A pre-training validation report is also retained where applicable.

The root-level integration document records project-wide organizational decisions without changing experiment-specific evidence.

## 9. Current Integration Assessment

FD001 and FD002 have equivalent core experimental stages and documentation, but their historical directory organizations differ.

This is an accepted historical difference, not a reason to move or duplicate files.

FD003 and FD004 will adopt the canonical structure defined in this document.

No artifact relocation or deletion is required to establish this convention.

## 10. Next Milestones

1. Complete the FD001–FD002 documentation and organization review.
2. Begin FD003 with dataset structural inspection and experiment-scope validation.
3. Establish FD003 validation design before training.
4. Complete FD003 under the canonical structure.
5. Inspect FD004 and establish its validation design before training.
6. Complete FD004 under the same structure.
7. Perform a project-wide final audit after all four datasets are complete.

---
**MaintainIQ | Artifact Structure and Integration Standard**
