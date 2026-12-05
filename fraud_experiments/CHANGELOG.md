# Change log — fraud_experiments

## v0.5.0 (5 Dec 2026) — RQ3 controlled SMOTE contamination demonstration (authorised)
- `rq3.py`: `smote_synthetic_only` (explicit dictionary target; asserts originals first and exact count) and `build_arms`. The latter asserts equal rows (249,262) and frauds (22,660) per arm, synthetic rows all labelled 1, identical real rows across arms, no test fraud as a training row, and distinct synthetic sets.
- `run_rq3.py`: C3, C6 and C9 × seeds 42–46 × arms A/L (30 fits) under controller purpose `rq3`.
  - **Inputs and checks:** N = 22,282 read from the logged final fits. The scaler refit is verified equal to the frozen one. Arm A at seed 42 is verified identical to the main final model's SMOTE rows and predictions (≤ 1.1e-16).
  - **Checkpoints and bootstrap:** per-run checkpoints; paired bootstrap on the same 50,000-resample stream as the main analysis (fingerprint verified), with first-2,000 intervals for traceability.
- `finalize_rq3.py`: figures, `RQ3_REPORT.md`, manifest, `finish('rq3')` → stage **RQ3_DONE**.
- The frozen main models, settings, thresholds and main outputs were only read; all 19 frozen hashes and all main-output hashes are unchanged.
- Tests: 82 → **87** (RQ3 arm construction on synthetic data).
- **Not run:** the optional §9.5 descriptive "traditional leaky pipeline" example.

## v0.4.0 (5 Dec 2026) — statistical recalculation (review of the main test evaluation)
**Bootstrap resamples increased from 2,000 to 50,000.** With 18 Bonferroni-adjusted comparisons (level 99.722%), 2,000 resamples left about 2.8 observations per tail; 50,000 leaves about 69.4.
- **Unchanged:** models, predictions, thresholds, point estimates, primary model and every selection decision. No training was run and the test file was not opened.
- **Source:** the saved full-precision `test_predictions.csv`, read with a correctly rounded parser; its AP and ROC-AUC values are bit-identical to `test_metrics.json`.
- **Resampling:** same stratified rule and same stream (`numpy.random.default_rng(42)`), with identical resample indices for all nine models (paired). The first 2,000 resamples reproduce the original run: index SHA-256 `b8796ac1…` matches, and the metrics agree within 4.4e-16.
- **Fingerprint:** SHA-256 of all 50,000 index arrays: `ef2de827ac836409a865df5e8341fde76605a7f23d5a4abe2112937f971ee8ab`.
- New `evaluation.fast_bootstrap`: count-weighted AP, ROC-AUC and threshold metrics, equivalent to scikit-learn on the materialised resample (tests: agreement within 1e-12 with heavy ties; spot checks on the real predictions within 3.3e-16). It took 605 s instead of an estimated 2.2 h.
- New `TestAccessController.supersede()`. It replaces a registered main-evaluation output only in stage MAIN_EVALUATED, never touches frozen model artifacts, copies the original (hash-verified) to an archive, keeps both hashed and read-only, and logs the action. Used for `bootstrap_ci.json`, `paired_comparisons.csv` and `bootstrap_samples.npz`; the originals are in `archive/bootstrap_2000/`, along with the v0.3.0 report.
- `paired_comparisons.csv` gains `mc_halves_max_bound_diff` (largest adjusted-bound difference between the two halves of 25,000 resamples; at most 0.0044) and `n_resamples`.
- **Result:** no comparison changed category. Still 7/9 distinguishable for RQ1 and 0/9 for RQ2. The adjusted bounds moved by at most about 0.02.

**C2 AP discrepancy explained (no value changed).** 0.671918 comes from reading the CSV with pandas' default float parser, which is not correctly rounded. Two pairs of C2 scores just below 1.0 collapse into ties, one of them merging a fraud/legitimate group. Reading with `float_precision="round_trip"` reproduces 0.671939 exactly. Details in TEST_EVALUATION_REPORT.md, section 9.

- Tests: 79 → **82** (fast-bootstrap equivalence, nested resample stream, supersede).

## v0.3.0 (5 Dec 2026) — final refit and main test evaluation (authorised)
- `evaluation.py`: point metrics; the stratified bootstrap (2,000 resamples, seed 42, one shared set of resamples for all nine models); percentile intervals; the 18 pre-specified paired AP comparisons with Bonferroni intervals (1 − 0.05/18).
- `final_models.py`: records the **actual** SMOTE synthetic count (re-runs the fitted SMOTE on the same scaled data and asserts it equals the rule; N = 22,282 for C3, C6 and C9). Also records each model's SHA-256.
- `access.py`: `freeze(extra=...)` freezes additional files (config copy, environment, CV outputs, folds); new `verify_frozen()`.
- Scripts:
  - `run_final_refit_and_freeze.py` (refit, fingerprint, freeze; 19 frozen files);
  - `run_test_evaluation.py` (single `main` access, predictions, metrics, bootstrap, comparisons, figures, `finish('main')`);
  - `rerender_test_figures.py` (cosmetic re-render from the saved predictions only, into `figures_v2/`);
  - `make_test_report.py`.
- Tests: 74 → **79**. Adds 5 evaluation tests. The three authorisation tests now set the flag on a private config copy, because the live flag is `true` since training was authorised.

## v0.2.0 (5 Dec 2026) — fixes for the two review findings
**Issue 1 — duplicate CV records after checkpoint recovery**
- New `results.py`. A record is valid only if its OOF file exists, its SHA-256 matches the stored hash, its length equals `n_val`, and its new `val_rows_sha256` matches the frozen fold.
- Before every run or resume, the runner reconciles `cv_results.csv`:
  - an invalid record is removed;
  - every record of a duplicated (candidate, fold) is removed;
  - removed records are archived with the reason in `cv_results_invalidated.csv`, logged as `record_invalidated`, and their stale OOF files are deleted;
  - the CSV is rewritten atomically.
- Storing a result now **replaces** any earlier record for the same (candidate, fold). It used to append. Result: exactly one authoritative record per key.
- `summarise_candidates` refuses duplicate (candidate, fold) records and requires exactly 5 records per candidate.

**Issue 2 — incomplete candidate-grid validation**
- New `validate_for_selection`, run before any selection statistic is computed. It fails with `ResultsIntegrityError` and never repairs anything:
  - expected grid taken from the frozen config and `run_state.json`: 60 × 5 = 300 under the full plan, or 48 × 5 = 240 under the recorded SMOTE fallback;
  - config hash must equal the one recorded at run time;
  - fallback decision and deviation record must agree;
  - `cv_folds.csv` must equal the fold assignment recorded at run time (content fingerprint);
  - no duplicate, missing, unexpected or out-of-range (candidate, fold) records;
  - each record's metadata must equal the frozen candidate definition;
  - every OOF hash, length and validation-row fingerprint is checked;
  - `oof_predictions.npz` must hold exactly the verified candidates, row order and folds, and equal every verified fold file bit for bit.
- A refused selection is logged (`selection_refused`) and writes no output.

**Related fix found while testing**
- Candidate IDs are now assigned on the full grid before fallback ratios are removed. Previously, `C3_k02` named different settings under the full and fallback plans. The validation already refused such records; the IDs are now stable.

**Other**
- `CVRunner` no longer takes `folds_hash`. It computes a content fingerprint of the folds and stores a copy of `cv_folds.csv` in the run folder; on resume it checks that the copy is unchanged.
- OOF archive now also stores the `fold` array.
- Tests: 55 → **74** (18 regression tests for the two issues, plus 1 for stable candidate IDs).
- Notebook: adds a recovery demonstration (corrupted checkpoint + injected stale duplicate → refused → recovered → validated).

## v0.1.0 (5 Dec 2026) — preparation step (reviewed)
Initial package: config, nine pipelines, 60 candidates, fixed folds, logging, checkpoint/resume, runtime rule, selection, thresholds, access controller, 55 synthetic tests.
