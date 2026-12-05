# Readiness Report — Experiment Implementation (Preparation Step), v0.2.0
CS4082 Credit Card Fraud Detection · AL-Baraa Mashaab & Omar Atif · 5 Dec 2026 · Methodology v2.1

**v0.2.0 corrects the two review findings: (1) duplicate CV records after checkpoint recovery, and (2) incomplete grid validation before selection. See `CHANGELOG.md`. The four implementation decisions were approved and are unchanged.**

## Status
**Ready for the main experiment, pending your authorisation.**
- Models trained on real data: **0**.
- Real test set: **never parsed**. Its file was hashed at byte level only, and one request to open it was made deliberately to check that the controller refuses. That request was refused and logged.
- Real-data training is blocked in code by `authorized_to_train_on_real_data: false`.

## What was done on real data (no model fitting)
| Check | Result |
|---|---|
| SHA-256: train_unscaled.csv | `311d65e2…bd66110` — matches phase3_summary.json |
| SHA-256: test_unscaled.csv (bytes only) | `1981edd7…6f3f` — matches |
| SHA-256: creditcard.csv (raw) | `76274b69…8551a89` — matches |
| Training data validation | 226,980 rows, 378 frauds (0.1665%), 30 features + row_id; no missing values, duplicates or non-finite values; unique row_id |
| Fixed folds (`cv_folds.csv`) | StratifiedKFold(5, shuffle, 42); 45,396 rows per validation fold; frauds 75/75/76/76/76; SHA-256 `20f1dfbe…7e9a6`; regenerating the folds gives the same hash |
| Implied per-fold values | scale_pos_weight 598.29–600.27; SMOTE adds about 17.8k, 90.3k or 181.0k synthetic frauds per fold at r = 0.1 / 0.5 / 1.0 |
| Environment | Python 3.13.18; scikit-learn 1.9.1; imbalanced-learn 0.14.2; XGBoost 3.4.1; 2 CPUs; 7.8 GB RAM (`environment.json`) |

## Implemented
| Requirement | Where | Verified by |
|---|---|---|
| Nine leakage-safe pipelines: scaler → [SMOTE] → classifier, refitted per fold | `pipelines.py` | step order, settings, scaler fitted on the training fold only, no resampling at prediction |
| 60 candidates; 4 (non-SMOTE) vs 12 (SMOTE); 300 fits | `grids.py`, config | counts test; same four classifier settings for every strategy |
| Fold-wise XGBoost class weight | `FoldWeightedXGB` | value differs between folds and equals n_neg/n_pos of each fold |
| Fixed 5-fold split, saved once, re-checked on load | `cv.py` | determinism, stratification, each row validated exactly once, overwrite refused |
| Experiment log (JSON lines, fsync) | `logs.py` | one `fold_done` line per fit |
| Checkpoint/resume | `cv_runner.py`, `results.py` | interrupted after 23 (tests) or 120 (notebook) fits, resumed with no refits or duplicates; a corrupted, missing or duplicated record is invalidated, archived with the reason, and its fold refitted, leaving **exactly one** verified record per (candidate, fold); resume refused if config, data or folds change |
| Runtime rule (> 8 h → drop r = 1.0 for C3, C6 and C9 together) | `cv_runner.py` | fallback applied to all three, recorded as a deviation |
| Grid validation before selection | `selection.py`, `results.py` | 60 × 5 = 300 (full) or 48 × 5 = 240 (recorded fallback); refuses duplicate, missing, unexpected or invalid-fold records, metadata mismatches, OOF hash/length/fold mismatches, a changed fold file or config, an inconsistent fallback record, and an OOF archive that differs from the verified fold files; never repairs |
| Training-only selection, tie rule, primary model | `selection.py` | tie within 0.001 → simplest; primary tie order; mean AP equals an independent recomputation from the verified OOF files after recovery; written once |
| Threshold t* = max OOF F1, ties → higher | `thresholds.py` | matches a brute-force search on 5 random cases; tie case |
| Final refits (prepared, not run on real data) | `final_models.py` | synthetic only; real data refused |
| 4-stage test-access controller | `access.py` | full stage sequence; main once; RQ3 only after main; tamper and hash checks; read-only artifacts |
| Static guard: only `access.py` reads the test file | test | passes |

**Tests:** 74 of 74 passed on synthetic data (full output in `TEST_OUTPUT.txt`), including 18 regression tests for the two review findings. **Notebook dry run:** the unmodified settings (100 RF trees, 300 XGBoost rounds) on 3,000 synthetic rows ran the full 300 fits, the interruption and resume, a checkpoint-recovery check (corrupted fold and injected stale duplicate: refused, then 2 folds refitted, then validated 60 candidates / 300 unique records), selection, thresholds, nine final refits and the controller stages in about 1.5 minutes.

## Implementation decisions (approved 5 Dec 2026)
1. **Tie-break order within SMOTE configurations.** Classifier setting is the outer loop and ratio r the inner loop. So "simplest" means simplest classifier first, then smallest r. The methodology lists both orders but not how they combine.
2. **L2 penalty for Logistic Regression.** It is written as `l1_ratio=0`, because scikit-learn 1.9 deprecates `penalty="l2"`. A test confirms the fitted coefficients are identical.
3. **Runtime probe.** For each classifier, the most flexible non-SMOTE candidate is timed on fold 0. This gives a conservative (upper) estimate. SMOTE fits are scaled by their larger row count. The probe fits count as the real fold-0 results, so nothing is refitted.
4. **Synthetic count in the log.** The number logged per fit comes from the imbalanced-learn rule, int(r·n_neg − n_pos). Tests check that rule against actual `fit_resample` output for all three ratios.
5. **Test-file hash in preflight.** The test file is hashed at byte level, as Methodology §1 requires for both processed files. It is never read into memory as data.
6. **Not yet implemented** (later steps): test-set evaluation, the bootstrap intervals and 18 paired comparisons, and the RQ3 two-arm procedure.

## Confirmations (v0.2.0)
- `authorized_to_train_on_real_data` is **false** in `config/experiment_config.json`.
- Real test set: **not parsed or used**. The only references to it outside `access.py` are the byte-level hash in `data.py` and the loader guard that refuses it. `test_access_log.jsonl` holds one entry: the deliberate request, which was refused.
- Models trained on real data: **0**. The fold file was regenerated from a clean folder and has the same SHA-256 (`20f1dfbe…7e9a6`).

## Known risk for the next step
The compute budget (about 4–5 h, mostly Random Forest with SMOTE r = 1.0 on about 362k rows per fit) is still an estimate from synthetic timings. The real figure comes from the runtime probe when the experiment starts, and the predetermined fallback applies automatically if needed.

## To start the experiments (after your approval)
Set `authorized_to_train_on_real_data` to `true`, then run `scripts/run_cv.py` (re-run the same command to resume), then `scripts/run_selection.py`.
