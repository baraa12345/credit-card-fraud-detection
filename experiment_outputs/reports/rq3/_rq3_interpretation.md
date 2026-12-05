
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
