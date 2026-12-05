"""Step 3 (NOT YET AUTHORISED): cross-validate all 60 candidates with checkpoint/resume.
Refuses to start unless authorized_to_train_on_real_data is true in the config.
Usage: python scripts/run_cv.py [--max-fits N]   (re-run the same command to resume)"""
import argparse
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.cv import load_folds
from fraudexp.cv_runner import CVRunner
from fraudexp.data import load_training_data, expected_hashes

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(DEFAULT_CONFIG))
ap.add_argument("--max-fits", type=int, default=None); a = ap.parse_args()
cfg = load_config(a.config)
if not cfg["authorized_to_train_on_real_data"]:
    raise SystemExit("Refused: real-data training has not been authorised (config flag is false).")
out = resolve(cfg, "output_dir")
rid, X, y, _ = load_training_data(cfg)
folds = load_folds(out / "cv_folds.csv", rid, y, cfg)
r = CVRunner(cfg, X, y, rid, folds, out, real_data=True, data_hash=expected_hashes(cfg)["train_unscaled.csv"],
             echo=True)
print("new fits:", r.run(max_fits=a.max_fits))
