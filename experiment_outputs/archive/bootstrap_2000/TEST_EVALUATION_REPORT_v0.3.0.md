# Main Test Evaluation Report
CS4082 Credit Card Fraud Detection · Methodology v2.1 · generated from saved outputs

**Primary model (chosen by training-only CV before test access): C8 — XGBoost + class weighting.** Test AP 0.8268 [0.7482, 0.8949], ROC-AUC 0.9744 [0.9542, 0.9905]; at the frozen t* = 0.8354: precision 0.960, recall 0.758, F1 0.847, MCC 0.853 (TP 72, FP 3, FN 23, TN 56,648).

Test set: 56,746 rows, 95 frauds (prevalence 0.00167). All intervals: stratified bootstrap (frauds and legitimate resampled separately), 2,000 resamples, numpy default_rng(42), percentile intervals (95%).

## 1. Ranking metrics
| ID | Classifier | Strategy | CV AP (mean) | Test AP [95% CI] | Test ROC-AUC [95% CI] |
|---|---|---|---|---|---|
| C1 | LR | None | 0.7553 | 0.6882 [0.5883, 0.7841] | 0.9584 [0.9318, 0.9810] |
| C2 | LR | Class weighting | 0.7396 | 0.6719 [0.5665, 0.7786] | 0.9657 [0.9395, 0.9870] |
| C3 | LR | SMOTE | 0.7555 | 0.6889 [0.5871, 0.7886] | 0.9649 [0.9419, 0.9853] |
| C4 | RF | None | 0.8374 | 0.7875 [0.7065, 0.8616] | 0.9650 [0.9372, 0.9868] |
| C5 | RF | Class weighting | 0.8353 | 0.8078 [0.7293, 0.8795] | 0.9335 [0.9002, 0.9664] |
| C6 | RF | SMOTE | 0.8474 | 0.8188 [0.7389, 0.8885] | 0.9634 [0.9353, 0.9874] |
| C7 | XGB | None | 0.8516 | 0.8353 [0.7631, 0.9014] | 0.9749 [0.9569, 0.9906] |
| C8 **(primary)** | XGB | Class weighting | 0.8578 | 0.8268 [0.7482, 0.8949] | 0.9744 [0.9542, 0.9905] |
| C9 | XGB | SMOTE | 0.8531 | 0.8189 [0.7447, 0.8867] | 0.9731 [0.9521, 0.9890] |

## 2. Threshold metrics at the frozen OOF threshold t*
| ID | t* | Precision [CI] | Recall [CI] | F1 [CI] | MCC [CI] | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 0.068510 | 0.828 [0.750, 0.901] | 0.758 [0.674, 0.842] | 0.791 [0.723, 0.851] | 0.792 [0.725, 0.851] | 72 | 15 | 23 | 56,636 |
| C2 | 0.999999 | 0.857 [0.783, 0.924] | 0.758 [0.674, 0.842] | 0.804 [0.736, 0.865] | 0.806 [0.741, 0.866] | 72 | 12 | 23 | 56,639 |
| C3 | 0.966797 | 0.830 [0.753, 0.902] | 0.768 [0.684, 0.853] | 0.798 [0.728, 0.854] | 0.798 [0.730, 0.854] | 73 | 15 | 22 | 56,636 |
| C4 | 0.365676 | 0.922 [0.863, 0.974] | 0.747 [0.653, 0.832] | 0.826 [0.760, 0.884] | 0.830 [0.769, 0.885] | 71 | 6 | 24 | 56,645 |
| C5 | 0.440000 | 0.959 [0.912, 1.000] | 0.737 [0.642, 0.821] | 0.833 [0.770, 0.886] | 0.840 [0.782, 0.889] | 70 | 3 | 25 | 56,648 |
| C6 | 0.648398 | 0.960 [0.915, 1.000] | 0.758 [0.674, 0.842] | 0.847 [0.787, 0.900] | 0.853 [0.798, 0.901] | 72 | 3 | 23 | 56,648 |
| C7 | 0.167908 | 0.949 [0.899, 0.987] | 0.779 [0.695, 0.863] | 0.855 [0.795, 0.905] | 0.859 [0.803, 0.907] | 74 | 4 | 21 | 56,647 |
| C8 | 0.835421 | 0.960 [0.914, 1.000] | 0.758 [0.674, 0.842] | 0.847 [0.785, 0.902] | 0.853 [0.796, 0.906] | 72 | 3 | 23 | 56,648 |
| C9 | 0.895968 | 0.986 [0.955, 1.000] | 0.726 [0.632, 0.811] | 0.836 [0.774, 0.890] | 0.846 [0.789, 0.894] | 69 | 1 | 26 | 56,650 |

## 3. Reference threshold 0.5 (comparison only)
| ID | Precision [CI] | Recall [CI] | F1 [CI] | MCC [CI] | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| C1 | 0.846 [0.761, 0.927] | 0.579 [0.474, 0.674] | 0.688 [0.600, 0.765] | 0.700 [0.619, 0.774] | 55 | 10 | 40 |
| C2 | 0.056 [0.051, 0.061] | 0.874 [0.811, 0.937] | 0.106 [0.096, 0.115] | 0.218 [0.200, 0.235] | 83 | 1393 | 12 |
| C3 | 0.406 [0.357, 0.463] | 0.800 [0.716, 0.874] | 0.539 [0.485, 0.597] | 0.569 [0.514, 0.627] | 76 | 111 | 19 |
| C4 | 0.986 [0.955, 1.000] | 0.726 [0.632, 0.811] | 0.836 [0.769, 0.890] | 0.846 [0.788, 0.894] | 69 | 1 | 26 |
| C5 | 0.958 [0.910, 1.000] | 0.726 [0.632, 0.811] | 0.826 [0.759, 0.882] | 0.834 [0.775, 0.888] | 69 | 3 | 26 |
| C6 | 0.900 [0.833, 0.961] | 0.758 [0.674, 0.842] | 0.823 [0.761, 0.879] | 0.826 [0.765, 0.880] | 72 | 8 | 23 |
| C7 | 0.958 [0.907, 1.000] | 0.716 [0.621, 0.800] | 0.819 [0.748, 0.877] | 0.828 [0.763, 0.882] | 68 | 3 | 27 |
| C8 | 0.916 [0.855, 0.973] | 0.800 [0.716, 0.874] | 0.854 [0.798, 0.901] | 0.856 [0.800, 0.902] | 76 | 7 | 19 |
| C9 | 0.892 [0.826, 0.953] | 0.779 [0.695, 0.853] | 0.831 [0.767, 0.886] | 0.833 [0.771, 0.887] | 74 | 9 | 21 |

## 4. The 18 pre-specified paired comparisons (AP difference B − A, same bootstrap resamples)
Bonferroni level 1 − 0.05/18 = 99.7222%. 'Distinguishable' = adjusted interval excludes 0.

| RQ | Comparison | A | B | ΔAP (B−A) | 95% CI | Bonferroni CI | Distinguishable |
|---|---|---|---|---|---|---|---|
| RQ1 | RF - LR | strategy=none | C1 | C4 | +0.0993 | [+0.0380, +0.1641] | [+0.0089, +0.2014] | **yes** |
| RQ1 | XGB - LR | strategy=none | C1 | C7 | +0.1471 | [+0.0807, +0.2203] | [+0.0514, +0.2622] | **yes** |
| RQ1 | XGB - RF | strategy=none | C4 | C7 | +0.0478 | [+0.0179, +0.0822] | [+0.0081, +0.1074] | **yes** |
| RQ1 | RF - LR | strategy=class_weight | C2 | C5 | +0.1358 | [+0.0620, +0.2120] | [+0.0317, +0.2700] | **yes** |
| RQ1 | XGB - LR | strategy=class_weight | C2 | C8 | +0.1549 | [+0.0815, +0.2340] | [+0.0509, +0.2846] | **yes** |
| RQ1 | XGB - RF | strategy=class_weight | C5 | C8 | +0.0191 | [-0.0029, +0.0422] | [-0.0117, +0.0574] | no |
| RQ1 | RF - LR | strategy=smote | C3 | C6 | +0.1298 | [+0.0609, +0.2048] | [+0.0272, +0.2503] | **yes** |
| RQ1 | XGB - LR | strategy=smote | C3 | C9 | +0.1300 | [+0.0594, +0.2070] | [+0.0296, +0.2586] | **yes** |
| RQ1 | XGB - RF | strategy=smote | C6 | C9 | +0.0001 | [-0.0224, +0.0278] | [-0.0321, +0.0446] | no |
| RQ2 | class_weight - none | classifier=LR | C1 | C2 | -0.0162 | [-0.0485, +0.0157] | [-0.0648, +0.0341] | no |
| RQ2 | smote - none | classifier=LR | C1 | C3 | +0.0008 | [-0.0194, +0.0219] | [-0.0322, +0.0333] | no |
| RQ2 | smote - class_weight | classifier=LR | C2 | C3 | +0.0170 | [-0.0090, +0.0452] | [-0.0222, +0.0583] | no |
| RQ2 | class_weight - none | classifier=RF | C4 | C5 | +0.0203 | [-0.0022, +0.0492] | [-0.0132, +0.0693] | no |
| RQ2 | smote - none | classifier=RF | C4 | C6 | +0.0313 | [+0.0003, +0.0662] | [-0.0167, +0.0869] | no |
| RQ2 | smote - class_weight | classifier=RF | C5 | C6 | +0.0110 | [-0.0117, +0.0314] | [-0.0224, +0.0446] | no |
| RQ2 | class_weight - none | classifier=XGB | C7 | C8 | -0.0085 | [-0.0270, +0.0076] | [-0.0437, +0.0160] | no |
| RQ2 | smote - none | classifier=XGB | C7 | C9 | -0.0164 | [-0.0375, +0.0007] | [-0.0514, +0.0090] | no |
| RQ2 | smote - class_weight | classifier=XGB | C8 | C9 | -0.0079 | [-0.0301, +0.0165] | [-0.0418, +0.0291] | no |

Distinguishable: RQ1 7/9, RQ2 0/9.

## 5. Descriptive test ranking (changes no decision)
By test AP: C7 (0.8353) > C8 (0.8268) > C9 (0.8189) > C6 (0.8188) > C5 (0.8078) > C4 (0.7875) > C3 (0.6889) > C1 (0.6882) > C2 (0.6719).

The test ranking differs from the CV ranking: C7 (XGBoost, no resampling) has the highest test AP, 0.8353, against 0.8268 for the primary model C8. This pair is one of the pre-specified comparisons (RQ2, class_weight − none within XGBoost): ΔAP = −0.0085, with a Bonferroni interval that contains 0. As pre-specified, C8 remains the primary model, and no model, setting or threshold was changed.

## 6. Reading against the pre-specified rules (for review; final wording is for the paper)
- **RQ1 / H1 (classifiers within each strategy).** Both tree ensembles have a statistically distinguishable higher AP than Logistic Regression under all three strategies: 6 of 6 comparisons, adjusted intervals above 0. XGBoost and Random Forest are distinguishable only without resampling (XGB − RF = +0.048). With class weighting and with SMOTE, their difference is not distinguishable.
- **RQ2 / H2 (strategies within each classifier).** None of the 9 strategy comparisons is distinguishable at the Bonferroni level. The point estimates do differ in direction between classifiers: resampling or weighting is slightly positive for Random Forest (+0.011 to +0.031), and slightly negative or near zero for XGBoost (−0.016 to −0.008) and Logistic Regression (−0.016 to +0.017). Under the pre-specified rule, these direction differences are reported descriptively, not as a demonstrated interaction. Only one unadjusted 95% interval excludes 0: RF SMOTE − none, +0.031 [+0.0003, +0.066]. Its adjusted interval does not, so it is not called distinguishable.

## 7. Observations and execution notes
1. **CV versus test.** Test AP is lower than mean CV AP for every configuration. The drop is smallest for the tree ensembles (about −0.01 to −0.05) and largest for Logistic Regression (about −0.07). The test set has only 95 frauds, which the wide intervals reflect (AP interval width about 0.14–0.21).
2. **C2's near-1 threshold carried over to the test set.** With t* = 0.999999, C2 flagged 84 transactions (72 TP, 12 FP). At 0.5 it would have flagged about 1,500 (precision 0.056), which shows how much class weighting shifts the probability scale.
3. **C5 has the lowest ROC-AUC (0.934) despite a mid-range AP.** The full-depth, balanced Random Forest gives exactly 0 to 54,508 test rows, 12 of them frauds. These ties produce the long straight segment in its ROC curve. AP is less affected because it depends on the top of the ranking. (C6 has 41,556 zero scores, 4 of them frauds; C4 has none.)
4. **The frozen thresholds beat 0.5 by F1 for 7 of 9 configurations.** The exceptions are C4, where 0.5 gives F1 0.836 against 0.826, and C8, where 0.5 gives 0.854 against 0.847. Both are reported as observed; t* stays the pre-specified operating point.
5. **Figures.** The original figures are in `figures/`, hashed and read-only. `figures_v2/` holds cosmetic re-renders made only from the saved `test_predictions.csv`, fixing the legend/label overlap and showing C2's t* to 6 decimals. No test-file access and no numbers changed (logged as `figures_rerendered`).
6. **No deviations from Methodology v2.1.** RQ3 has not been run. The controller is in MAIN_EVALUATED, which allows only `rq3` and `reproduce_main`.

## Final models (refitted on all 226,980 training rows)
| ID | Candidate | Fit time (s) | SMOTE synthetic rows (actual) | SHA-256 |
|---|---|---|---|---|
| C1 | C1_k01 | 0.579 | — | `57ebcc152a164775…` |
| C2 | C2_k02 | 1.111 | — | `c1605bf7150d2feb…` |
| C3 | C3_k03 | 0.859 | 22282 | `ccb74e81b4e0ace5…` |
| C4 | C4_k01 | 69.261 | — | `651b566bf3ad438c…` |
| C5 | C5_k03 | 33.965 | — | `ddf13ddc7349e37a…` |
| C6 | C6_k06 | 80.432 | 22282 | `d4fe17910482d35f…` |
| C7 | C7_k03 | 4.894 | — | `024f5c03a2ed6a8b…` |
| C8 | C8_k02 | 5.167 | — | `0ec8f0495822afbb…` |
| C9 | C9_k09 | 5.352 | 22282 | `a8313a50c6b37871…` |

## Access and integrity record
- 2026-12-05T02:27:30 — open_test `main` in stage DEVELOPMENT: **refused** purpose 'main' not allowed in stage DEVELOPMENT
- 2026-12-05T15:06:15 — freeze `-` in stage FROZEN: **allowed** 
- 2026-12-05T15:06:54 — open_test `main` in stage FROZEN: **allowed** 
- 2026-12-05T15:12:13 — finish `main` in stage MAIN_EVALUATED: **allowed** 
- Controller stage now: **MAIN_EVALUATED**. Frozen artifacts re-verified after evaluation: 19/19 unchanged. Manifest (41 entries) verification: all match.
- Bootstrap resample-index fingerprint: `b8796ac19f8c4d757c89dc41aecd665ed625bbf1c5c1db92142a9c9919443771`.
