# fraud_experiments — CS4082 Credit Card Fraud Detection (Methodology v2.1)

Leakage-safe implementation of the approved main experiment (nine configurations, 60 candidates,
300 cross-validation fits). **Preparation step only. No model has been trained on the real data,
and the real test set has never been parsed.**

## Layout
```
config/experiment_config.json   all settings (grids, seeds, tolerances); authorisation flag = false
src/fraudexp/                   library code
  config.py  hashing.py  data.py        config, SHA-256 + manifest, training-only loader/validation
  grids.py   pipelines.py               60 candidates (simplest-first); 9 pipelines; FoldWeightedXGB
  cv.py      cv_runner.py  logs.py      fixed folds; CV with checkpoint/resume + runtime rule; JSONL log
  results.py                            one verified record per (candidate, fold); strict grid validation
  selection.py thresholds.py            per-config selection, primary model, OOF-F1 thresholds
  final_models.py                       refit of the 9 selected pipelines (not run on real data yet)
  access.py  environment.py             4-stage test-access controller; environment record
scripts/                        preflight.py, make_folds.py, run_cv.py, run_selection.py, run_tests.sh
tests/                          74 pytest tests, synthetic data only
notebooks/Experiment_Preparation.ipynb   executed preparation notebook
```
The package expects to sit inside the project folder next to `data/` and `reports/`
(`paths.project_root = ".."`). Outputs go to `../experiment_outputs/`.

## Use
```
pip install -r requirements.txt
bash scripts/run_tests.sh                 # synthetic tests
python scripts/preflight.py               # hashes, training-data validation, environment
python scripts/make_folds.py              # creates cv_folds.csv once (already done)
# --- next step, after team authorisation (set authorized_to_train_on_real_data: true) ---
python scripts/run_cv.py                  # re-run the same command to resume after an interruption
python scripts/run_selection.py           # selected_configs.json, thresholds.json (training data only)
```
