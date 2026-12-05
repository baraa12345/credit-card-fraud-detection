# Credit Card Fraud Detection Using Machine Learning
**A Leakage-Free Comparison of Class-Imbalance Strategies for Logistic Regression, Random Forest, and XGBoost**

CS4082 Machine Learning research project, Effat University (Instructor: Dr. Malak Abdullah).
Authors: **AL-Baraa Mashaab** (S23108699) and **Omar Atif** (S23108671).

[Final IEEE paper (PDF)](paper/CS4082_Final_IEEE_Paper.pdf) · [Presentation (PDF)](presentation/CS4082_Final_Presentation.pdf)

## Overview
Fraud makes up only 0.17% of the public ULB credit card dataset, so accuracy is meaningless: a model that never predicts fraud is 99.83% accurate. We compare **three classifiers** (Logistic Regression, Random Forest, XGBoost) under **three imbalance strategies** (no resampling, class weighting, SMOTE), giving nine configurations, under a **leakage-free protocol**:

- Scaling and SMOTE are refitted inside every training fold.
- Hyperparameters, the primary model and decision thresholds are chosen by 5-fold cross-validation on training data only.
- The nine frozen models get a **single main evaluation** on a locked test set (56,746 transactions, 95 frauds). Intervals come from 50,000 stratified bootstrap resamples, and 18 pre-specified paired comparisons use a Bonferroni adjustment.
- A separate, pre-specified demonstration (**RQ3**) measures how much a deliberately contaminated SMOTE step changes the measured PR-AUC on the same test rows.

## Main results (locked test set)
Primary metric: PR-AUC (average precision). TP / FP / FN are counted at each configuration's frozen out-of-fold threshold. **C8** is the primary model, chosen by cross-validation before the test set was opened.

| ID | Classifier | Strategy | CV AP | Test AP [95% CI] | ROC-AUC | TP / FP / FN |
|---|---|---|---|---|---|---|
| C1 | Logistic Regression | None | 0.7553 | 0.688 [0.590, 0.786] | 0.958 | 72 / 15 / 23 |
| C2 | Logistic Regression | Class weighting | 0.7396 | 0.672 [0.568, 0.779] | 0.966 | 72 / 12 / 23 |
| C3 | Logistic Regression | SMOTE | 0.7555 | 0.689 [0.589, 0.791] | 0.965 | 73 / 15 / 22 |
| C4 | Random Forest | None | 0.8374 | 0.787 [0.705, 0.864] | 0.965 | 71 / 6 / 24 |
| C5 | Random Forest | Class weighting | 0.8353 | 0.808 [0.728, 0.881] | 0.934 | 70 / 3 / 25 |
| C6 | Random Forest | SMOTE | 0.8474 | 0.819 [0.740, 0.891] | 0.963 | 72 / 3 / 23 |
| C7 | XGBoost | None | 0.8516 | 0.835 [0.763, 0.902] | 0.975 | 74 / 4 / 21 |
| **C8** | XGBoost | Class weighting | 0.8578 | **0.827 [0.750, 0.897]** | 0.974 | 72 / 3 / 23 |
| C9 | XGBoost | SMOTE | 0.8531 | 0.819 [0.743, 0.889] | 0.973 | 69 / 1 / 26 |

- **RQ1:** 7 of 9 classifier comparisons are distinguishable. Both tree ensembles beat Logistic Regression under every strategy.
- **RQ2:** 0 of 9 strategy comparisons are distinguishable. Class weighting and SMOTE did not change PR-AUC reliably.
- **RQ3 (contaminated procedure, not a valid performance estimate):** adding the 95 test frauds to SMOTE's seed pool changed mean test AP by -0.001 (LR), +0.162 (RF) and +0.175 (XGBoost) over 5 seeds. The classifier settings, the number of synthetic samples and the real rows were held fixed; the seed pool, and therefore the synthetic distribution, changed.

## Repository structure
| Path | Contents |
|---|---|
| `Credit_Card_Fraud_Detection.ipynb` | Phases 1–3: data verification, EDA, de-duplication, stratified split, leakage checks |
| `figures/`, `reports/` | EDA figures and phase summaries (JSON/Markdown) |
| `fraud_experiments/` | Experiment package: `src/fraudexp` (pipelines, CV runner with checkpoints, selection, thresholds, evaluation, RQ3, test-access controller), `scripts/`, `config/`, 87 tests, preparation notebook |
| `experiment_outputs/` | Real results: CV results, selected configurations, thresholds, frozen models, test metrics, bootstrap CIs, paired comparisons, RQ3 outputs, figures, logs, SHA-256 manifest |
| `paper/` | IEEE LaTeX source (`main.tex`, `references.bib`, figures) and final PDF |
| `presentation/` | Final slides (PPTX/PDF), speaker notes, Q&A preparation |
| `data/` | Empty: see `data/README.md` to download the dataset |

## Reproducing
```bash
pip install -r fraud_experiments/requirements.txt
# 1) download creditcard.csv into data/raw/ (see data/README.md)
# 2) run Credit_Card_Fraud_Detection.ipynb (Phases 1-3) to create data/processed/
cd fraud_experiments
bash scripts/run_tests.sh                  # synthetic-data tests
python scripts/preflight.py                # SHA-256 + data validation
python scripts/make_folds.py
python scripts/run_cv.py                   # 300 CV fits; re-run to resume
python scripts/run_selection.py
python scripts/run_final_refit_and_freeze.py
python scripts/run_test_evaluation.py      # single main evaluation
python scripts/run_bootstrap_revision.py   # 50,000-resample statistics
python scripts/run_rq3.py && python scripts/finalize_rq3.py --finish
```
Seeds are fixed (42; RQ3 SMOTE seeds 42–46). Input and output files are checked against SHA-256 hashes.

**Left out of this repository because of size:**
- the dataset (public on Kaggle);
- the CV fold checkpoints;
- `oof_predictions.npz` (72 MB);
- `reports/rq3/rq3_test_predictions.csv` (30 MB); the same predictions are in `reports/rq3/runs/`.

The scripts regenerate all of these, and `experiment_outputs/manifest.json` still lists their hashes.

## Dataset and citation
Dataset: Machine Learning Group – ULB, *Credit Card Fraud Detection*, Kaggle, https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (A. Dal Pozzolo *et al.*, IEEE SSCI 2015).

If you use this work, please cite: A. Mashaab and O. Atif, "Credit Card Fraud Detection Using Machine Learning: A Leakage-Free Comparison of Class-Imbalance Strategies for Logistic Regression, Random Forest, and XGBoost," CS4082 research paper, Effat University, 2026.
