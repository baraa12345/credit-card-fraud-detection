# RQ3 — Controlled SMOTE Contamination Demonstration (Methodology v2.1, Section 9)

> Every Arm L number below is a **contaminated procedure – not a valid performance estimate**. No RQ3 result was used for model selection, tuning or threshold choice. The nine main models, their settings and their thresholds are unchanged.

**RQ3:** When the SMOTE procedure is deliberately contaminated by including the held-out test-set fraud cases in its minority seed pool, with every other setting fixed, in which direction and by how much does PR-AUC on the identical real held-out test set differ from that of the valid SMOTE procedure?

## Design as executed
- **Configurations:** C3, C6 and C9 (frozen settings and ratio r = 0.1). **SMOTE seeds:** 42–46. **Classifier random_state:** 42 in both arms.
- **N** = 22,282 synthetic frauds per arm, read from the logged final Arm A SMOTE fits of the main experiment. Both arms used an explicit SMOTE dictionary target (`{1: n_minority + N}`), so the counts are exactly equal.
- **Arm A pool:** the 378 training frauds. **Arm L pool:** the same 378 training frauds plus the 95 test frauds, scaled with the scaler fitted on training data only. The 56,651 legitimate test rows were never used.
- **Training rows:** both arms trained on the same 226,980 real rows plus N synthetic rows, i.e. 249,262 rows and 22,660 frauds. The 95 test frauds were never training rows.
- **Evaluation:** both arms were scored on the identical locked test set (56,746 rows, 95 frauds). Threshold metrics use the frozen t* of Arm A's configuration.
- **Uncertainty:** paired stratified bootstrap, identical resamples for Arm A and Arm L and for all runs; same 50,000-resample stream as the main analysis (default_rng(42)); percentile 95% intervals. Resample-index SHA-256 `ef2de827ac836409…`, identical to the main analysis. Methodology §9.3 specified 2,000 resamples; the approved 50,000-resample stream contains those 2,000 as its first resamples, and the 2,000-resample intervals are also given in `rq3_results.csv`.

## Integrity validation (all assertions passed before every fit)
- **Assertions:** 15 of 15 arm pairs built and verified. Each arm has 249,262 rows and 22,660 frauds, every synthetic row is labelled 1, the real rows are identical across arms, and no test fraud appears as a training row.
- **Seed-42 check:** the Arm A synthetic rows at seed 42 are identical to the main final model's SMOTE rows: {'C3': True, 'C6': True, 'C9': True}. Arm A's seed-42 test predictions match the main experiment's predictions with maximum absolute difference {'C3_s42': 0.0, 'C6_s42': 1.1102230246251565e-16, 'C9_s42': 0.0}. So Arm A at seed 42 *is* the main-experiment model.
- **Distinct synthetic sets:** each arm's synthetic set has its own SHA-256 in `rq3_integrity_log.jsonl`. The Arm A and Arm L sets differ for every run.

## Results: ΔAP = AP(Arm L) − AP(Arm A)
| Config | Seed | AP Arm A | AP Arm L † | ΔAP | 95% CI (50,000) | 95% CI (first 2,000) | Share of resamples L > A |
|---|---|---|---|---|---|---|---|
| C3 | 42 | 0.6889 | 0.6861 | -0.0029 | [-0.0128, +0.0056] | [-0.0129, +0.0057] | 0.320 |
| C3 | 43 | 0.6884 | 0.6875 | -0.0009 | [-0.0110, +0.0081] | [-0.0112, +0.0082] | 0.494 |
| C3 | 44 | 0.6879 | 0.6869 | -0.0010 | [-0.0116, +0.0086] | [-0.0114, +0.0085] | 0.477 |
| C3 | 45 | 0.6894 | 0.6882 | -0.0012 | [-0.0114, +0.0081] | [-0.0113, +0.0079] | 0.457 |
| C3 | 46 | 0.6875 | 0.6864 | -0.0011 | [-0.0120, +0.0095] | [-0.0117, +0.0091] | 0.460 |
| C6 | 42 | 0.8188 | 0.9721 | +0.1533 | [+0.0881, +0.2251] | [+0.0903, +0.2243] | 1.000 |
| C6 | 43 | 0.8167 | 0.9767 | +0.1600 | [+0.0886, +0.2371] | [+0.0882, +0.2358] | 1.000 |
| C6 | 44 | 0.8138 | 0.9877 | +0.1739 | [+0.1069, +0.2467] | [+0.1080, +0.2455] | 1.000 |
| C6 | 45 | 0.8265 | 0.9749 | +0.1484 | [+0.0764, +0.2248] | [+0.0759, +0.2237] | 1.000 |
| C6 | 46 | 0.8152 | 0.9892 | +0.1739 | [+0.1067, +0.2464] | [+0.1095, +0.2464] | 1.000 |
| C9 | 42 | 0.8189 | 0.9873 | +0.1684 | [+0.1015, +0.2416] | [+0.1015, +0.2404] | 1.000 |
| C9 | 43 | 0.8148 | 0.9854 | +0.1705 | [+0.1004, +0.2469] | [+0.1011, +0.2460] | 1.000 |
| C9 | 44 | 0.8149 | 0.9946 | +0.1797 | [+0.1095, +0.2559] | [+0.1108, +0.2548] | 1.000 |
| C9 | 45 | 0.8124 | 0.9941 | +0.1817 | [+0.1120, +0.2570] | [+0.1135, +0.2569] | 1.000 |
| C9 | 46 | 0.8155 | 0.9898 | +0.1743 | [+0.1066, +0.2481] | [+0.1077, +0.2478] | 1.000 |

† contaminated procedure – not a valid performance estimate.

| Config | Mean ΔAP over 5 seeds | Range of ΔAP | Supplementary 95% CI of seed-mean ΔAP | Arm A AP range over seeds | Seeds whose CI excludes 0 |
|---|---|---|---|---|---|
| C3 | -0.0014 | [-0.0029, -0.0009] | [-0.0116, +0.0077] | [0.6875, 0.6894] | 0/5 |
| C6 | +0.1619 | [+0.1484, +0.1739] | [+0.0959, +0.2340] | [0.8138, 0.8265] | 5/5 |
| C9 | +0.1749 | [+0.1684, +0.1817] | [+0.1064, +0.2494] | [0.8124, 0.8189] | 5/5 |

## Secondary differences (Arm L − Arm A; threshold metrics at Arm A's frozen t*)
| Config | Seed | ΔROC-AUC [95% CI] | ΔPrecision [CI] | ΔRecall [CI] | ΔMCC [CI] | TP/FP/FN A → L |
|---|---|---|---|---|---|---|
| C3 | 42 | +0.0113 [+0.0040, +0.0211] | -0.002 [-0.007, +0.000] | -0.011 [-0.032, +0.000] | -0.006 [-0.020, +0.000] | 73/15/22 → 72/15/23 |
| C3 | 43 | +0.0102 [+0.0037, +0.0192] | -0.002 [-0.007, +0.000] | -0.011 [-0.032, +0.000] | -0.006 [-0.020, +0.000] | 73/15/22 → 72/15/23 |
| C3 | 44 | +0.0120 [+0.0045, +0.0220] | -0.002 [-0.007, +0.000] | -0.011 [-0.032, +0.000] | -0.006 [-0.020, +0.000] | 73/15/22 → 72/15/23 |
| C3 | 45 | +0.0112 [+0.0039, +0.0207] | -0.002 [-0.007, +0.000] | -0.011 [-0.032, +0.000] | -0.006 [-0.020, +0.000] | 73/15/22 → 72/15/23 |
| C3 | 46 | +0.0105 [+0.0035, +0.0195] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 72/15/23 → 72/15/23 |
| C6 | 42 | +0.0366 [+0.0132, +0.0655] | +0.008 [+0.000, +0.020] | +0.211 [+0.137, +0.295] | +0.116 [+0.072, +0.167] | 72/3/23 → 92/3/3 |
| C6 | 43 | +0.0270 [+0.0097, +0.0494] | -0.001 [-0.027, +0.018] | +0.221 [+0.137, +0.305] | +0.117 [+0.070, +0.171] | 70/3/25 → 91/4/4 |
| C6 | 44 | +0.0368 [+0.0149, +0.0638] | +0.012 [+0.002, +0.025] | +0.221 [+0.137, +0.305] | +0.122 [+0.075, +0.175] | 71/4/24 → 92/4/3 |
| C6 | 45 | +0.0312 [+0.0108, +0.0570] | -0.000 [-0.026, +0.019] | +0.242 [+0.158, +0.326] | +0.128 [+0.080, +0.183] | 70/3/25 → 93/4/2 |
| C6 | 46 | +0.0343 [+0.0115, +0.0627] | +0.011 [+0.002, +0.024] | +0.200 [+0.126, +0.284] | +0.111 [+0.068, +0.162] | 71/4/24 → 90/4/5 |
| C9 | 42 | +0.0268 [+0.0107, +0.0478] | +0.004 [+0.000, +0.012] | +0.242 [+0.158, +0.326] | +0.133 [+0.084, +0.187] | 69/1/26 → 92/1/3 |
| C9 | 43 | +0.0267 [+0.0109, +0.0457] | +0.003 [+0.000, +0.012] | +0.232 [+0.147, +0.316] | +0.127 [+0.080, +0.180] | 69/1/26 → 91/1/4 |
| C9 | 44 | +0.0254 [+0.0096, +0.0453] | +0.003 [+0.000, +0.011] | +0.221 [+0.137, +0.305] | +0.120 [+0.074, +0.172] | 71/1/24 → 92/1/3 |
| C9 | 45 | +0.0319 [+0.0125, +0.0560] | +0.017 [+0.000, +0.048] | +0.211 [+0.137, +0.295] | +0.121 [+0.074, +0.173] | 71/2/24 → 91/1/4 |
| C9 | 46 | +0.0266 [+0.0103, +0.0472] | -0.007 [-0.032, +0.009] | +0.221 [+0.137, +0.305] | +0.116 [+0.068, +0.169] | 70/1/25 → 91/2/4 |

## Interpretation (no direction was assumed in advance; Methodology §9.3)
- **Answer to RQ3, as observed.** The direction and size of the PR-AUC difference depend on the classifier.
  - **Tree ensembles (C6, C9):** the contaminated procedure gave a large, consistent increase on the identical real test rows. Mean ΔAP was **+0.162** for Random Forest + SMOTE (range +0.148 to +0.174 over five seeds) and **+0.175** for XGBoost + SMOTE (range +0.168 to +0.182). Every one of the 10 per-seed 95% intervals excludes 0, and Arm L scored higher than Arm A in at least 99.996% of the 50,000 resamples in every run.
  - **Logistic Regression (C3):** no detectable change. Mean ΔAP was −0.0014 (range −0.0029 to −0.0009), and every per-seed interval contains 0.
- **Size relative to other sources of variation.** For C6 and C9, ΔAP is roughly 13 times (C6) and 27 times (C9) the spread of valid Arm A AP across SMOTE seeds (0.013 and 0.007). It is also larger than any between-classifier difference in the main experiment, the largest being +0.155 for XGBoost versus LR with class weighting. Under the contaminated procedure, Arm L's AP reached 0.97–0.99.
- **Threshold metrics (at Arm A's frozen t\*).** For C6 and C9 the gain is almost entirely in recall: +0.20 to +0.24, with 90–93 of 95 test frauds detected instead of 69–72. False positives are essentially unchanged (≤ 1 extra). ROC-AUC rose by +0.025 to +0.037 for the ensembles and by +0.010 to +0.012 for C3. For C3, the threshold metrics changed by at most one detected fraud.
- **How to read Δ (no causal overclaim).** Δ measures the effect of the deliberately contaminated SMOTE *procedure* as a whole, not a pure causal effect of "information leakage". Arm L differs from Arm A in several coupled ways (§9.4):
  - its synthetic frauds are spread over a different region of feature space (473 seeds instead of 378);
  - test frauds become neighbours of training frauds and change their interpolations;
  - many synthetic points lie on segments that end at a test fraud, close to the very rows that are later scored.

  The pattern is consistent with this mechanism. Flexible, locally adaptive learners (deep trees, boosted trees) can fit tight regions around those synthetic points and so effectively around the test frauds, whereas a linear decision boundary cannot. The experiment does not separate these components, so this explanation is offered as a plausible reading, not a demonstrated cause.
- **What this means for the main results.** The valid results are the main experiment's alone. Arm L figures show how far a single procedural error (letting test frauds into SMOTE's seed pool) can inflate apparent performance on this dataset, by an amount larger than every methodological comparison the study was designed to detect. This supports the leakage-safe protocol, and agrees with the over-optimism that the related work reports for SMOTE-before-split pipelines.

## Limitations of this demonstration (Methodology §9.4)
- **Coupled changes:** the synthetic distribution and the neighbour structure both change in Arm L, so Δ is not attributable to test-case information alone.
- **Unoptimised threshold for Arm L:** Arm L reuses Arm A's t\*, so its threshold metrics are not optimised. AP and ROC-AUC are unaffected by this.
- **Limited power:** only 95 test frauds and 5 seeds. The ensemble effects are large enough to be clearly distinguishable; small effects (as for C3) cannot be distinguished from zero.
- **Narrow scope:** one dataset, one contamination type, three SMOTE configurations at r = 0.1, and one fixed classifier setting each.
- **Seed-mean interval:** this interval (supplementary) treats the five seeds as fixed replicates on the same resamples; it is not a test across independent datasets.
- **Optional §9.5 example not run:** the optional "traditional leaky pipeline" descriptive example (SMOTE before the split) was not requested and was not run.

