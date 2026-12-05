"""Step 1: verify recorded hashes, validate the training data, record the environment.
Usage: python scripts/preflight.py [--config config/experiment_config.json]"""
import argparse, json
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.data import verify_recorded_hashes, load_training_data
from fraudexp.environment import save_environment
from fraudexp.logs import ExperimentLogger

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(DEFAULT_CONFIG)); a = ap.parse_args()
cfg = load_config(a.config)
out = resolve(cfg, "output_dir"); out.mkdir(parents=True, exist_ok=True)
log = ExperimentLogger(out / "experiment_log.jsonl", echo=True)
hashes = verify_recorded_hashes(cfg)                     # test file: byte hash only, never parsed
log.log("hash_check", files={k: v["sha256"] for k, v in hashes.items()}, all_match=True)
_, X, y, summary = load_training_data(cfg)
log.log("train_validated", **summary)
env = save_environment(out / "environment.json")
log.log("environment_recorded", python=env["python"], cpu_count=env["cpu_count"], packages=env["packages"])
print(json.dumps({"hashes": {k: "match" for k in hashes}, "train": summary}, indent=1))
