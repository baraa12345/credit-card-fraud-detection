"""Load the experiment configuration and resolve paths."""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]          # fraud_experiments/
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "experiment_config.json"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = json.load(f)
    cfg["_config_path"] = str(path)
    root = (path.parent.parent / cfg["paths"]["project_root"]).resolve()
    cfg["_project_root"] = str(root)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Absolute path for cfg['paths'][key]."""
    return Path(cfg["_project_root"]) / cfg["paths"][key]


def config_hash(cfg: dict) -> str:
    """Hash of the scientific settings (ignores private keys, paths and the authorisation flag)."""
    c = {k: v for k, v in copy.deepcopy(cfg).items()
         if not k.startswith("_") and k not in ("paths", "authorized_to_train_on_real_data")}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
