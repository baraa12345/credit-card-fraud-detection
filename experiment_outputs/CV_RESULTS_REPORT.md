# Cross-Validation Results (training data only)
CS4082 Credit Card Fraud Detection · Methodology v2.1 · generated from saved outputs

**Scope:** 5-fold stratified cross-validation on the 226,980 training rows (378 frauds). The test set was not loaded. No test evaluation and no RQ3 run were performed.

## Primary model (selected by training-only CV)
**C8 — XGBoost + Class weighting**, candidate `C8_k02`, settings `{"learning_rate": 0.05, "max_depth": 6}`. Mean CV AP = 0.8578 (SD 0.0337). Configurations within 0.001 of the best: C8; tie-break used: False.

## Selected candidate per configuration
| ID | Classifier | Strategy | Selected | Settings | CV AP mean ± SD | Fold APs | CV ROC-AUC | Tie-break |
|---|---|---|---|---|---|---|---|---|
| C1 | Logistic Regression | None | `C1_k01` | {"C": 0.1} | 0.7553 ± 0.0337 | 0.750, 0.749, 0.707, 0.770, 0.800 | 0.9789 | no |
| C2 | Logistic Regression | Class weighting | `C2_k02` | {"C": 1} | 0.7396 ± 0.0299 | 0.747, 0.735, 0.690, 0.762, 0.764 | 0.9815 | no |
| C3 | Logistic Regression | SMOTE | `C3_k03` | {"C": 0.1}, r=0.1 | 0.7555 ± 0.0271 | 0.761, 0.741, 0.720, 0.762, 0.793 | 0.9801 | yes |
| C4 | Random Forest | None | `C4_k01` | {"max_depth": 12, "min_samples_leaf": 1} | 0.8374 ± 0.0348 | 0.826, 0.861, 0.781, 0.866, 0.852 | 0.9780 | no |
| C5 | Random Forest | Class weighting | `C5_k03` | {"max_depth": null, "min_samples_leaf": 1} | 0.8353 ± 0.0342 | 0.836, 0.867, 0.779, 0.837, 0.858 | 0.9552 | no |
| C6 | Random Forest | SMOTE | `C6_k06` | {"max_depth": null, "min_samples_leaf": 5}, r=0.1 | 0.8474 ± 0.0328 | 0.844, 0.870, 0.792, 0.865, 0.866 | 0.9776 | yes |
| C7 | XGBoost | None | `C7_k03` | {"learning_rate": 0.1, "max_depth": 6} | 0.8516 ± 0.0296 | 0.844, 0.868, 0.803, 0.868, 0.875 | 0.9822 | no |
| C8 | XGBoost | Class weighting | `C8_k02` | {"learning_rate": 0.05, "max_depth": 6} | 0.8578 ± 0.0337 | 0.854, 0.875, 0.801, 0.881, 0.878 | 0.9832 | no |
| C9 | XGBoost | SMOTE | `C9_k09` | {"learning_rate": 0.1, "max_depth": 6}, r=0.1 | 0.8531 ± 0.0338 | 0.829, 0.875, 0.807, 0.886, 0.868 | 0.9780 | no |

CV results are descriptive (fold scores share training data and are not independent); no significance test is applied to them.

## Frozen thresholds (maximum OOF F1; ties to the higher threshold)
| ID | t* | OOF precision | OOF recall | OOF F1 | OOF MCC | TP | FP | FN | OOF AP | At 0.5: precision / recall / F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 0.068510 | 0.7683 | 0.8069 | 0.7871 | 0.7870 | 305 | 92 | 73 | 0.7544 | 0.864 / 0.603 / 0.710 |
| C2 | 0.999999 | 0.8429 | 0.7804 | 0.8104 | 0.8107 | 295 | 55 | 83 | 0.7381 | 0.060 / 0.918 / 0.112 |
| C3 | 0.966797 | 0.7789 | 0.8016 | 0.7901 | 0.7898 | 303 | 86 | 75 | 0.7529 | 0.404 / 0.865 / 0.551 |
| C4 | 0.365676 | 0.9167 | 0.8148 | 0.8627 | 0.8640 | 308 | 28 | 70 | 0.8371 | 0.942 / 0.770 / 0.847 |
| C5 | 0.440000 | 0.9139 | 0.8148 | 0.8615 | 0.8627 | 308 | 29 | 70 | 0.8330 | 0.923 / 0.796 / 0.855 |
| C6 | 0.648398 | 0.9219 | 0.8122 | 0.8636 | 0.8651 | 307 | 26 | 71 | 0.8446 | 0.847 / 0.833 / 0.840 |
| C7 | 0.167908 | 0.9267 | 0.8360 | 0.8790 | 0.8800 | 316 | 25 | 62 | 0.8497 | 0.941 / 0.799 / 0.864 |
| C8 | 0.835421 | 0.9281 | 0.8201 | 0.8708 | 0.8723 | 310 | 24 | 68 | 0.8553 | 0.889 / 0.828 / 0.858 |
| C9 | 0.895968 | 0.9503 | 0.8095 | 0.8743 | 0.8769 | 306 | 16 | 72 | 0.8515 | 0.867 / 0.828 / 0.847 |

OOF AP is computed on the pooled out-of-fold vector, so it can differ slightly from the mean of the five fold APs.

## All 60 candidates
| Candidate | Config | Settings | SMOTE r | Mean AP | SD AP | Mean ROC-AUC | Total fit time (s) |
|---|---|---|---|---|---|---|---|
| C1_k00 | C1 | {"C": 0.01} |  | 0.7521 | 0.0299 | 0.9847 | 1.4 |
| C1_k01 | C1 | {"C": 0.1} |  | 0.7553 | 0.0337 | 0.9789 | 1.7 |
| C1_k02 | C1 | {"C": 1} |  | 0.7527 | 0.0349 | 0.9764 | 1.8 |
| C1_k03 | C1 | {"C": 10} |  | 0.7538 | 0.0348 | 0.9767 | 1.8 |
| C2_k00 | C2 | {"C": 0.01} |  | 0.7364 | 0.0277 | 0.9816 | 2.4 |
| C2_k01 | C2 | {"C": 0.1} |  | 0.7362 | 0.0282 | 0.9815 | 3.0 |
| C2_k02 | C2 | {"C": 1} |  | 0.7396 | 0.0299 | 0.9815 | 3.2 |
| C2_k03 | C2 | {"C": 10} |  | 0.7396 | 0.0299 | 0.9815 | 3.2 |
| C3_k00 | C3 | {"C": 0.01} | 0.1 | 0.7530 | 0.0270 | 0.9813 | 2.4 |
| C3_k01 | C3 | {"C": 0.01} | 0.5 | 0.7426 | 0.0280 | 0.9811 | 3.5 |
| C3_k02 | C3 | {"C": 0.01} | 1.0 | 0.7348 | 0.0231 | 0.9812 | 5.7 |
| C3_k03 | C3 | {"C": 0.1} | 0.1 | 0.7555 | 0.0271 | 0.9801 | 2.6 |
| C3_k04 | C3 | {"C": 0.1} | 0.5 | 0.7383 | 0.0251 | 0.9809 | 3.7 |
| C3_k05 | C3 | {"C": 0.1} | 1.0 | 0.7402 | 0.0304 | 0.9811 | 6.7 |
| C3_k06 | C3 | {"C": 1} | 0.1 | 0.7556 | 0.0271 | 0.9799 | 2.1 |
| C3_k07 | C3 | {"C": 1} | 0.5 | 0.7390 | 0.0253 | 0.9809 | 3.3 |
| C3_k08 | C3 | {"C": 1} | 1.0 | 0.7423 | 0.0313 | 0.9810 | 5.4 |
| C3_k09 | C3 | {"C": 10} | 0.1 | 0.7560 | 0.0276 | 0.9799 | 2.2 |
| C3_k10 | C3 | {"C": 10} | 0.5 | 0.7389 | 0.0253 | 0.9809 | 3.4 |
| C3_k11 | C3 | {"C": 10} | 1.0 | 0.7422 | 0.0311 | 0.9811 | 5.8 |
| C4_k00 | C4 | {"max_depth": 12, "min_samples_leaf": 5} |  | 0.8333 | 0.0414 | 0.9771 | 176.1 |
| C4_k01 | C4 | {"max_depth": 12, "min_samples_leaf": 1} |  | 0.8374 | 0.0348 | 0.9780 | 181.4 |
| C4_k02 | C4 | {"max_depth": null, "min_samples_leaf": 5} |  | 0.8358 | 0.0386 | 0.9570 | 228.9 |
| C4_k03 | C4 | {"max_depth": null, "min_samples_leaf": 1} |  | 0.8334 | 0.0347 | 0.9401 | 231.2 |
| C5_k00 | C5 | {"max_depth": 12, "min_samples_leaf": 5} |  | 0.8277 | 0.0457 | 0.9766 | 84.8 |
| C5_k01 | C5 | {"max_depth": 12, "min_samples_leaf": 1} |  | 0.8250 | 0.0371 | 0.9749 | 86.1 |
| C5_k02 | C5 | {"max_depth": null, "min_samples_leaf": 5} |  | 0.8339 | 0.0406 | 0.9673 | 84.0 |
| C5_k03 | C5 | {"max_depth": null, "min_samples_leaf": 1} |  | 0.8353 | 0.0342 | 0.9552 | 91.0 |
| C6_k00 | C6 | {"max_depth": 12, "min_samples_leaf": 5} | 0.1 | 0.8418 | 0.0327 | 0.9827 | 185.0 |
| C6_k01 | C6 | {"max_depth": 12, "min_samples_leaf": 5} | 0.5 | 0.8299 | 0.0364 | 0.9831 | 251.1 |
| C6_k02 | C6 | {"max_depth": 12, "min_samples_leaf": 5} | 1.0 | 0.8195 | 0.0360 | 0.9810 | 344.9 |
| C6_k03 | C6 | {"max_depth": 12, "min_samples_leaf": 1} | 0.1 | 0.8430 | 0.0313 | 0.9818 | 181.7 |
| C6_k04 | C6 | {"max_depth": 12, "min_samples_leaf": 1} | 0.5 | 0.8253 | 0.0385 | 0.9818 | 248.2 |
| C6_k05 | C6 | {"max_depth": 12, "min_samples_leaf": 1} | 1.0 | 0.8208 | 0.0385 | 0.9818 | 447.4 |
| C6_k06 | C6 | {"max_depth": null, "min_samples_leaf": 5} | 0.1 | 0.8474 | 0.0328 | 0.9776 | 280.6 |
| C6_k07 | C6 | {"max_depth": null, "min_samples_leaf": 5} | 0.5 | 0.8483 | 0.0332 | 0.9778 | 360.6 |
| C6_k08 | C6 | {"max_depth": null, "min_samples_leaf": 5} | 1.0 | 0.8436 | 0.0318 | 0.9819 | 539.0 |
| C6_k09 | C6 | {"max_depth": null, "min_samples_leaf": 1} | 0.1 | 0.8447 | 0.0324 | 0.9774 | 289.8 |
| C6_k10 | C6 | {"max_depth": null, "min_samples_leaf": 1} | 0.5 | 0.8390 | 0.0356 | 0.9724 | 372.8 |
| C6_k11 | C6 | {"max_depth": null, "min_samples_leaf": 1} | 1.0 | 0.8340 | 0.0327 | 0.9741 | 557.9 |
| C7_k00 | C7 | {"learning_rate": 0.05, "max_depth": 3} |  | 0.8442 | 0.0362 | 0.9841 | 14.3 |
| C7_k01 | C7 | {"learning_rate": 0.1, "max_depth": 3} |  | 0.8439 | 0.0321 | 0.9788 | 14.4 |
| C7_k02 | C7 | {"learning_rate": 0.05, "max_depth": 6} |  | 0.8492 | 0.0295 | 0.9840 | 18.1 |
| C7_k03 | C7 | {"learning_rate": 0.1, "max_depth": 6} |  | 0.8516 | 0.0296 | 0.9822 | 16.7 |
| C8_k00 | C8 | {"learning_rate": 0.05, "max_depth": 3} |  | 0.8003 | 0.0359 | 0.9830 | 13.8 |
| C8_k01 | C8 | {"learning_rate": 0.1, "max_depth": 3} |  | 0.8342 | 0.0358 | 0.9799 | 14.7 |
| C8_k02 | C8 | {"learning_rate": 0.05, "max_depth": 6} |  | 0.8578 | 0.0337 | 0.9832 | 19.1 |
| C8_k03 | C8 | {"learning_rate": 0.1, "max_depth": 6} |  | 0.8571 | 0.0342 | 0.9854 | 19.5 |
| C9_k00 | C9 | {"learning_rate": 0.05, "max_depth": 3} | 0.1 | 0.8321 | 0.0317 | 0.9785 | 15.0 |
| C9_k01 | C9 | {"learning_rate": 0.05, "max_depth": 3} | 0.5 | 0.8044 | 0.0277 | 0.9799 | 18.5 |
| C9_k02 | C9 | {"learning_rate": 0.05, "max_depth": 3} | 1.0 | 0.7958 | 0.0297 | 0.9787 | 24.8 |
| C9_k03 | C9 | {"learning_rate": 0.1, "max_depth": 3} | 0.1 | 0.8383 | 0.0366 | 0.9762 | 15.1 |
| C9_k04 | C9 | {"learning_rate": 0.1, "max_depth": 3} | 0.5 | 0.8245 | 0.0381 | 0.9748 | 18.9 |
| C9_k05 | C9 | {"learning_rate": 0.1, "max_depth": 3} | 1.0 | 0.8316 | 0.0385 | 0.9763 | 25.6 |
| C9_k06 | C9 | {"learning_rate": 0.05, "max_depth": 6} | 0.1 | 0.8506 | 0.0350 | 0.9778 | 20.6 |
| C9_k07 | C9 | {"learning_rate": 0.05, "max_depth": 6} | 0.5 | 0.8465 | 0.0344 | 0.9771 | 26.4 |
| C9_k08 | C9 | {"learning_rate": 0.05, "max_depth": 6} | 1.0 | 0.8439 | 0.0367 | 0.9758 | 33.9 |
| C9_k09 | C9 | {"learning_rate": 0.1, "max_depth": 6} | 0.1 | 0.8531 | 0.0338 | 0.9780 | 20.0 |
| C9_k10 | C9 | {"learning_rate": 0.1, "max_depth": 6} | 0.5 | 0.8516 | 0.0376 | 0.9786 | 26.7 |
| C9_k11 | C9 | {"learning_rate": 0.1, "max_depth": 6} | 1.0 | 0.8506 | 0.0378 | 0.9764 | 34.2 |

## Execution record
- Started 2026-12-05T02:43:17; resumes: 1.
- Runtime probe (fold 0, most flexible non-SMOTE candidate): LR 0.353 s, RF 43.837 s, XGB 2.64 s → projected 1.715 h (limit 8.0 h).
- SMOTE fallback applied: no.
- Total fit time across 300 fits: 1.58 h; by classifier: LR 0.02 h, RF 1.45 h, XGB 0.11 h
- Records invalidated and refitted: 0.
- Selection input validation: {"plan": "full", "candidates": 60, "records": 300, "unique_candidate_folds": 300}.
- XGBoost fold weights (C8): fold 0: 598.29, fold 1: 598.29, fold 2: 600.27, fold 3: 600.27, fold 4: 600.27
- SMOTE synthetic rows per fold: r=0.1: 17825, 17825, 17826, 17826, 17826; r=0.5: 90337, 90337, 90339, 90339, 90339; r=1.0: 180978, 180978, 180980, 180980, 180980

## Execution problems, deviations and observations
1. **Environment restart, resumed with checkpoints.** The cloud environment restarted at about 03:30, after 166 of 300 fits; the fold in progress (`C6_k05`, fold 0) had not been recorded. Running `scripts/run_cv.py` again resumed the run (`"resume"` in `experiment_log.jsonl`, `resumed: 1` in `run_state.json`). It kept all 166 verified records, invalidated none, and fitted the remaining 134. No fold was fitted twice and no record is duplicated.
2. **No runtime fallback.** The real-data probe projected 1.715 h, below the 8 h limit, so all 60 candidates and 300 fits were run as planned. No deviation from Methodology v2.1 was recorded.
3. **Tie-breaks (0.001 rule) were used in C3 and C6.** In both cases a simpler candidate within 0.001 of the highest mean AP was selected, as pre-specified (details in `selected_configs.json`). The primary model was chosen without a tie-break: only C8 was within 0.001 of the best.
4. **C2 threshold close to 1.** For Logistic Regression with class weighting, t* = 0.999999 (F1 maximum on the OOF predictions). Class weighting pushes the fraud probabilities upward, and 185 OOF predictions equal exactly 1.0 in floating point. The threshold follows the pre-specified rule and was not changed. Because it sits near the top of the probability range, small shifts in the probability scale of the refitted final model could change C2's alert count noticeably on the test set. This is a case of the known threshold-transfer limitation (Methodology §7) and will be reported with C2's test results.
5. **Warnings.** None recorded in the run output. FutureWarnings were filtered for readability; they concern only the scikit-learn API.
6. **Integrity.** Before selection: 60 candidates, 300 records, 300 unique candidate/fold pairs. All OOF hashes, lengths and validation-row fingerprints matched; the OOF archive matched every fold file. `cv_folds.csv` SHA-256 `20f1dfbe…7e9a6` (unchanged).
7. **Test set.** Not loaded or evaluated. `test_access_log.jsonl` still holds only the one refused request from the preparation step. The access controller is in stage DEVELOPMENT.
