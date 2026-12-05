"""Step 2: generate and save the fixed fold assignment (once). Usage: python scripts/make_folds.py"""
import argparse
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.cv import make_folds, save_folds, load_folds
from fraudexp.data import load_training_data
from fraudexp.hashing import Manifest
from fraudexp.logs import ExperimentLogger

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(DEFAULT_CONFIG)); a = ap.parse_args()
cfg = load_config(a.config)
out = resolve(cfg, "output_dir"); out.mkdir(parents=True, exist_ok=True)
rid, _, y, _ = load_training_data(cfg)
path = out / "cv_folds.csv"
if path.exists():
    load_folds(path, rid, y, cfg); print("cv_folds.csv exists and is valid; not regenerated")
else:
    h = save_folds(make_folds(rid, y, cfg), path)
    Manifest(out / "manifest.json").add(path, "fixed StratifiedKFold(5, shuffle, 42) assignment")
    ExperimentLogger(out / "experiment_log.jsonl").log("folds_created", sha256=h)
    print("saved", path, h)
