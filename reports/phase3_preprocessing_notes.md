# Phase 3 — Preprocessing decisions and problems encountered

## Results (from the executed notebook, real data)
- Duplicate rows removed: **1,081** (legitimate 1,062, fraud 19)
- Shape after removal: **283,726 × 31** (473 frauds, 0.1667%)
- Train: X **(226980, 30)**, 226,602 legitimate / 378 fraud (0.1665%)
- Test:  X **(56746, 30)**, 56,651 legitimate / 95 fraud (0.1674%)
- RobustScaler on Time and Amount, fitted on X_train only: centre (train medians) Time 84816.0, Amount 22.08; scale (train IQRs) Time 85122.5, Amount 72.16
- Leakage / integrity checks: **12 of 12 passed**; identical transactions shared by train and test: 0

## Decisions
1. **Duplicates removed before the split** (`drop_duplicates(keep="first")`). Identical copies could otherwise appear in both train and test (leakage). Labels never conflicted (Phase 1), so no information is lost.
2. **Outliers kept.** 97% of frauds are IQR outliers (Phase 2); removing them would delete the signal.
3. **All 30 features kept; none added.** Selecting features from full-data EDA would be data snooping. No hour-of-day feature, because the midnight start time is unconfirmed and the data covers only 2 days.
4. **Stratified 80/20 split, random_state=42.** Both sets keep the ~0.167% fraud rate. The test set is held out until Phase 6; model selection will use cross-validation inside the training set.
5. **RobustScaler on Time and Amount only, fitted on the training set.** Median/IQR resist extreme values; V1–V28 are already PCA-centred. The test set is transformed with training statistics only.
6. **No SMOTE / undersampling.** Deferred to Phase 4, training set only.

## Problems encountered and how they were solved
1. **Wrong JSON key (my bug).** The first Phase 3 run stopped with `KeyError: 'duplicate_rows'`. The approved phase1_summary.json stores the count under `duplicate_investigation.extra_copies`. I fixed the Phase 3 code; Phase 1 was not touched.
2. **CSV reload check failed at first.** pandas' default CSV parser can change the last digit of a float (about 1e-16), and whole-number `Time` values reload as integers. I fixed it by reading with `float_precision="round_trip"` and comparing values as floats. All 4 files now reload bit-identical.
3. **Re-running the notebook re-runs Phases 1–2.** I verified that their outputs are unchanged: phase1/phase2 JSON content is identical apart from the `completed_at` timestamp, and all 8 Phase 2 figures are byte-identical. The approved JSON files, with their original timestamps, are the ones included. The notebook's printed Phase 1–2 JSON shows the re-run timestamp.

## Limitation
A random stratified split assumes transactions are independent. A time-based split would be more realistic but, with only 2 days of data, would make the test set mostly one part of the daily cycle.
