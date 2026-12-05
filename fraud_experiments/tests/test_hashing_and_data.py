import hashlib
import numpy as np
import pytest
from conftest import make_synth_df
from fraudexp.hashing import sha256_file, verify_hash, HashMismatchError, Manifest
from fraudexp.data import (validate_frame, load_training_data, verify_recorded_hashes,
                           DataValidationError)
from fraudexp.config import resolve


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "a.bin"; p.write_bytes(b"x" * 3_000_000)
    assert sha256_file(p) == hashlib.sha256(b"x" * 3_000_000).hexdigest()
    with pytest.raises(HashMismatchError):
        verify_hash(p, "0" * 64)


def test_manifest_detects_change(tmp_path):
    m = Manifest(tmp_path / "manifest.json"); f = tmp_path / "out.csv"; f.write_text("a")
    m.add(f); assert m.verify() == {}
    f.write_text("b"); assert m.verify() == {"out.csv": "changed"}


def test_recorded_hashes_verified(synth_project):
    cfg, root, *_ = synth_project
    res = verify_recorded_hashes(cfg)
    assert set(res) == {"train_unscaled.csv", "test_unscaled.csv"} and all(v["match"] for v in res.values())
    with open(root / "data/processed/train_unscaled.csv", "a") as f:
        f.write("\n")
    with pytest.raises(HashMismatchError):
        verify_recorded_hashes(cfg)


def test_load_training_data(synth_project):
    cfg, root, tr, _ = synth_project
    rid, X, y, s = load_training_data(cfg)
    assert X.shape == (2000, 30) and y.sum() == 60 and np.array_equal(rid, tr.row_id.to_numpy())
    assert s["frauds"] == 60


def test_loader_refuses_test_file(synth_project):
    cfg, *_ = synth_project
    cfg["paths"]["train_file"] = cfg["paths"]["test_file"]
    with pytest.raises(PermissionError):
        load_training_data(cfg, verify=False)


@pytest.mark.parametrize("break_it", ["missing", "dupe", "columns", "count", "label"])
def test_validation_catches_problems(synth_project, break_it):
    cfg, _, tr, _ = synth_project
    df = tr.copy()
    if break_it == "missing": df.loc[3, "V5"] = np.nan
    if break_it == "dupe": df.iloc[5, 1:] = df.iloc[4, 1:].to_numpy()
    if break_it == "columns": df = df.drop(columns="V7")
    if break_it == "count": df = df.iloc[:-1]
    if break_it == "label": df.loc[0, "Class"] = 2
    with pytest.raises(DataValidationError):
        validate_frame(df, cfg)
