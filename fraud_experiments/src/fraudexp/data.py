"""Training-data loading and validation. This module cannot load the test file."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .hashing import verify_hash
from .config import resolve

EXPECTED_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class DataValidationError(RuntimeError):
    pass


def expected_hashes(cfg: dict) -> dict:
    s = json.loads(resolve(cfg, "phase3_summary").read_text())
    out = {name: meta["sha256"] for name, meta in s["output_files"].items()}
    out["creditcard.csv"] = s["raw_file"]["sha256"]
    return out


def verify_recorded_hashes(cfg: dict, include_test_bytes: bool = True, include_raw: bool = True) -> dict:
    """Recompute SHA-256 of the input files and compare with phase3_summary.json.

    The test file is checked at byte level only (opened in binary mode and hashed);
    it is never parsed, so no test value reaches Python objects.
    """
    exp = expected_hashes(cfg)
    files = {"train_unscaled.csv": resolve(cfg, "train_file")}
    if include_test_bytes:
        files["test_unscaled.csv"] = resolve(cfg, "test_file")
    if include_raw and resolve(cfg, "raw_file").exists():
        files["creditcard.csv"] = resolve(cfg, "raw_file")
    return {name: {"path": str(p), "sha256": verify_hash(p, exp[name]), "match": True}
            for name, p in files.items()}


def validate_frame(df: pd.DataFrame, cfg: dict) -> dict:
    d = cfg["data"]
    cols = [d["id_column"]] + EXPECTED_FEATURES + [d["target"]]
    problems = []
    if list(df.columns) != cols:
        raise DataValidationError(f"columns differ from expected layout: {list(df.columns)}")
    if df.isna().any().any():
        problems.append("missing values present")
    if not df[d["id_column"]].is_unique:
        problems.append("row_id not unique")
    if set(df[d["target"]].unique()) - {0, 1}:
        problems.append("target not binary")
    if len(df) != d["expected_train_rows"]:
        problems.append(f"rows {len(df)} != {d['expected_train_rows']}")
    if int(df[d["target"]].sum()) != d["expected_train_frauds"]:
        problems.append(f"frauds {int(df[d['target']].sum())} != {d['expected_train_frauds']}")
    if df.duplicated(subset=EXPECTED_FEATURES + [d["target"]]).any():
        problems.append("duplicate transactions present")
    if not np.isfinite(df[EXPECTED_FEATURES].to_numpy()).all():
        problems.append("non-finite feature values")
    if problems:
        raise DataValidationError("; ".join(problems))
    return {"rows": len(df), "frauds": int(df[d["target"]].sum()),
            "fraud_rate_%": round(float(100 * df[d["target"]].mean()), 4), "n_features": len(EXPECTED_FEATURES)}


def load_training_data(cfg: dict, verify: bool = True):
    """Return (row_id, X, y, summary) for the training file only."""
    path = resolve(cfg, "train_file")
    if Path(path).resolve() == resolve(cfg, "test_file").resolve() or "test" in Path(path).name:
        raise PermissionError("load_training_data refuses the test file")
    if verify:
        verify_hash(path, expected_hashes(cfg)["train_unscaled.csv"])
    df = pd.read_csv(path, float_precision="round_trip")
    summary = validate_frame(df, cfg)
    d = cfg["data"]
    return (df[d["id_column"]].to_numpy(), df[EXPECTED_FEATURES].astype(float),
            df[d["target"]].astype(int).to_numpy(), summary)
