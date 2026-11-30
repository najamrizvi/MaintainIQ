# MaintainIQ — Predictive Maintenance Intelligence Platform

An end-to-end machine-learning research project for predicting remaining useful life (RUL) of aircraft turbofan engines using NASA's C-MAPSS dataset.

MaintainIQ explores predictive maintenance through engine-level validation, model comparison, paired-bootstrap analysis, and independent evaluation on official test data.

## Project Overview

Unexpected equipment failure can cause costly downtime and operational disruption. Predictive maintenance uses historical sensor measurements to estimate when equipment may require maintenance.

MaintainIQ investigates this problem using four NASA C-MAPSS datasets:

- FD001
- FD002
- FD003
- FD004

Each dataset represents a different operating-condition and fault-mode configuration.

## Project Status

**Machine-learning experiments: Completed for FD001–FD004**

| Dataset | Selected validation model | Official test MAE | Official test RMSE |
|---|---|---:|---:|
| FD001 | Gradient Boosting | 19.107357 | 25.445884 |
| FD002 | Gradient Boosting | 25.468969 | 31.994768 |
| FD003 | Gradient Boosting | 31.819927 | Not reported here |
| FD004 | Random Forest | 27.936324 | 38.538907 |

The selected model for each dataset was determined using validation evidence and an explicit model-selection decision. Official test results were evaluated separately and were not used to tune or select the models.

### Additional evaluation results

| Dataset | Official NASA score sum | Official NASA score mean |
|---|---:|---:|
| FD001 | 5,697.675009 | 56.976750 |
| FD002 | 23,461.681724 | 90.585644 |
| FD003 | 658,364.245007 | 6,583.642450 |
| FD004 | 903,006.656921 | 3,641.155875 |

Lower values are better for MAE, RMSE, and NASA score.

Results are dataset-specific. They should not be interpreted as directly comparable measures of difficulty or generalization across different FD subsets.

## Methodology

The project follows a structured experimental workflow:

1. Source-data inspection and integrity checks.
2. Engine-level training and validation partitioning.
3. Validation cutoff design.
4. Predictor and sensor coverage diagnostics where applicable.
5. Dataset preparation and integrity verification.
6. Baseline evaluation.
7. Candidate model training and comparison.
8. Paired-bootstrap analysis of model differences.
9. Explicit model-selection approval.
10. One-time official test evaluation.
11. Independent verification of final metrics.

Validation and official test evaluation are treated as separate stages to reduce the risk of test-set leakage into model selection.

## Models

The experiments compare baseline and machine-learning approaches, including:

- Median baseline
- Cycle-only baseline
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The selected configurations differ by dataset and are documented in the corresponding model-selection reports.

## Repository Structure

```text
MaintainIQ/
├── experiments/
│   ├── fd001/
│   ├── fd002/
│   ├── fd003/
│   └── fd004/
├── reports/
│   ├── FD001_FINAL_EVALUATION_REPORT.md
│   ├── FD001_MODEL_COMPARISON_REPORT.md
│   ├── FD001_MODEL_SELECTION_DECISION.md
│   ├── FD002_FINAL_EVALUATION_REPORT.md
│   ├── FD002_MODEL_COMPARISON_REPORT.md
│   ├── FD002_MODEL_SELECTION_DECISION.md
│   ├── FD003_FINAL_EVALUATION_REPORT.md
│   ├── FD003_MODEL_COMPARISON_REPORT.md
│   ├── FD003_MODEL_SELECTION_DECISION.md
│   ├── FD004_FINAL_EVALUATION_REPORT.md
│   ├── FD004_MODEL_COMPARISON_REPORT.md
│   └── FD004_MODEL_SELECTION_DECISION.md
├── requirements-experiment.txt
├── .gitignore
└── README.md
```

Local datasets, generated artifacts, model binaries, virtual environments, and temporary files are intentionally excluded from the initial public repository.

## Technology Stack

- Python 3
- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib
- Joblib

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MaintainIQ.git
cd MaintainIQ
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements-experiment.txt
```

### 4. Obtain the dataset

Obtain the NASA C-MAPSS dataset from the official NASA Prognostics Data Repository.

Place the extracted dataset files under:

```text
data/
└── raw/
    └── extracted/
        ├── train_FD001.txt
        ├── test_FD001.txt
        ├── RUL_FD001.txt
        └── ...
```

The raw dataset is not included in this repository. Follow the applicable NASA data-use and attribution requirements.

### 5. Explore the experiments

The experiment scripts are organized by dataset under `experiments/fd001/` through `experiments/fd004/`.

Read the relevant experiment specifications and reports before running scripts. The scripts represent the recorded research workflow; a clean-environment reproduction should be verified separately.

## Research Reports

The `reports/` directory contains the experiment documentation, including:

- Final official test evaluation reports.
- Candidate model comparison reports.
- Model-selection decisions.
- Pre-training validation and audit documentation where applicable.
- Artifact structure and integration documentation.

These reports document the experimental design, decisions, metrics, and verification evidence.

## Current Scope and Limitations

MaintainIQ currently represents a Python-based machine-learning research and experimentation project.

The following are future development milestones, not currently implemented features:

- Backend API.
- Interactive frontend dashboard.
- Live equipment telemetry integration.
- Real-time RUL prediction service.
- Production model-serving infrastructure.
- Deployment and monitoring.

The reported results are based on the NASA C-MAPSS benchmark. They do not establish performance on real-world aircraft engines or guarantee operational maintenance outcomes.

## Future Roadmap

- [x] Complete FD001 experiments and final evaluation.
- [x] Complete FD002 experiments and final evaluation.
- [x] Complete FD003 experiments and final evaluation.
- [x] Complete FD004 experiments and final evaluation.
- [x] Document model comparisons and selection decisions.
- [ ] Public repository release.
- [ ] Develop a prediction API.
- [ ] Develop an interactive frontend.
- [ ] Integrate model serving and monitoring.

## Acknowledgment

This project uses the NASA C-MAPSS turbofan engine degradation benchmark.

Dataset source: NASA Prognostics Data Repository.

## License

A project license has not yet been selected. Until a license is added, do not assume that the source code is available for unrestricted reuse.

---

**MaintainIQ — Predictive Maintenance Intelligence Platform**
