"""Step 4 (after CV): select per configuration, choose the primary model, freeze OOF thresholds.
Training data only; writes selected_configs.json and thresholds.json once."""
import argparse
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.hashing import Manifest
from fraudexp.logs import ExperimentLogger
from fraudexp.selection import run_selection

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(DEFAULT_CONFIG)); a = ap.parse_args()
cfg = load_config(a.config)
out = resolve(cfg, "output_dir")
res = run_selection(out, cfg, ExperimentLogger(out / "experiment_log.jsonl"))
m = Manifest(out / "manifest.json")
for f in ("cv_results.csv", "oof_predictions.npz", "candidate_summary.csv", "selected_configs.json", "thresholds.json"):
    m.add(out / f)
print("primary model:", res["primary"]["config_id"])
