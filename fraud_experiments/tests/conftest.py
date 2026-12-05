"""Shared fixtures. ALL data in the test suite is synthetic; no project data file is opened."""
import copy, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraudexp.config import load_config  # noqa: E402
from fraudexp.data import EXPECTED_FEATURES  # noqa: E402


def make_synth_df(n=2000, n_pos=60, seed=0, id_start=0):
    """Synthetic transactions with the project's column layout (row_id, Time, V1..V28, Amount, Class)."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_pos, replace=False)] = 1
    V = rng.normal(size=(n, 28))
    V[y == 1, :4] += 2.0                       # learnable but imperfect signal
    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
    df["Amount"] = rng.lognormal(3, 1.2, n).round(2)
    df.insert(0, "row_id", np.arange(id_start, id_start + n))
    df["Class"] = y
    return df[["row_id"] + EXPECTED_FEATURES + ["Class"]]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def base_cfg():
    return load_config()


@pytest.fixture
def synth_project(tmp_path, base_cfg):
    """A temporary project tree with synthetic train/test files and a matching phase3_summary.json."""
    root = tmp_path / "project"
    (root / "data" / "processed").mkdir(parents=True)
    (root / "reports").mkdir()
    tr = make_synth_df(2000, 60, seed=1)
    te = make_synth_df(500, 15, seed=2, id_start=10_000)
    tr.to_csv(root / "data/processed/train_unscaled.csv", index=False)
    te.to_csv(root / "data/processed/test_unscaled.csv", index=False)
    summary = {"raw_file": {"sha256": "0" * 64},
               "output_files": {"train_unscaled.csv": {"sha256": sha(root / "data/processed/train_unscaled.csv")},
                                "test_unscaled.csv": {"sha256": sha(root / "data/processed/test_unscaled.csv")}}}
    (root / "reports/phase3_summary.json").write_text(json.dumps(summary))
    cfg = copy.deepcopy(base_cfg)
    cfg["_project_root"] = str(root)
    cfg["paths"]["raw_file"] = "data/raw/absent.csv"
    cfg["data"]["expected_train_rows"] = 2000
    cfg["data"]["expected_train_frauds"] = 60
    return cfg, root, tr, te


@pytest.fixture
def fast_cfg(base_cfg):
    """Same grid structure as the real config; only tree counts reduced so the suite runs in minutes.
    Used for workflow tests; pipeline-structure tests use the unmodified config."""
    cfg = copy.deepcopy(base_cfg)
    cfg["classifiers"]["RF"]["fixed"]["n_estimators"] = 10
    cfg["classifiers"]["XGB"]["fixed"]["n_estimators"] = 20
    return cfg
