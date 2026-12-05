"""Final step before test access (Methodology v2.1 §8 step 1, §10.1 stage FROZEN):
re-verify the CV results, refit the nine selected pipelines on all training rows, save and fingerprint
them, freeze selections/thresholds/models/settings via the access controller. Does NOT open the test set."""
import json, shutil, sys
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG, config_hash
from fraudexp.data import load_training_data, expected_hashes
from fraudexp.final_models import fit_final_models
from fraudexp.selection import validate_for_selection
from fraudexp.access import TestAccessController
from fraudexp.hashing import Manifest
from fraudexp.logs import ExperimentLogger
from fraudexp.environment import save_environment

cfg = load_config(DEFAULT_CONFIG)
out = resolve(cfg, "output_dir")
log = ExperimentLogger(out / "experiment_log.jsonl", echo=False)
ctl = TestAccessController(out, resolve(cfg, "test_file"), expected_hashes(cfg)["test_unscaled.csv"])
if ctl.stage != "DEVELOPMENT":
    sys.exit(f"Refused: controller is already in stage {ctl.stage}")
_, _, rep = validate_for_selection(out, cfg)                 # CV results still intact
log.log("prefreeze_cv_validation", **rep)
rid, X, y, summary = load_training_data(cfg)                 # verifies the training SHA-256
log.log("final_refit_start", **summary)
info = fit_final_models(cfg, X, y, out, real_data=True, logger=log)
(out / "final_models.json").write_text(json.dumps(info, indent=1))
shutil.copy(cfg["_config_path"], out / "frozen_experiment_config.json")
save_environment(out / "environment_final.json")
extra = ["final_models.json", "frozen_experiment_config.json", "environment_final.json", "cv_results.csv",
         "candidate_summary.csv", "oof_predictions.npz", "run_state.json", "cv_folds.csv"]
m = Manifest(out / "manifest.json")
for f in [f"models/final_C{i}.joblib" for i in range(1, 10)] + extra:
    m.add(out / f, "frozen before test access")
ctl.freeze(extra=extra)
check = ctl.verify_frozen()
log.log("frozen", stage=ctl.stage, config_hash=config_hash(cfg), frozen_files=len(check),
        all_ok=all(v == "ok" for v in check.values()))
print(json.dumps({"stage": ctl.stage, "frozen_files": len(check), "verify": set(check.values()) == {"ok"},
                  "models": {k: {kk: v[kk] for kk in ("fit_seconds", "sha256")} | (
                      {"smote_N": v["synthetic_count_actual"]} if "synthetic_count_actual" in v else {})
                             for k, v in info.items()}}, indent=1))
