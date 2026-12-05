"""Fixed stratified five-fold assignment, generated once, saved, and reused by every candidate."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .hashing import sha256_file


class FoldIntegrityError(RuntimeError):
    pass


def make_folds(row_id, y, cfg: dict) -> pd.DataFrame:
    c = cfg["cv"]
    skf = StratifiedKFold(n_splits=c["n_splits"], shuffle=c["shuffle"], random_state=c["random_state"])
    fold = np.full(len(y), -1, dtype=int)
    for k, (_, val) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold[val] = k
    return pd.DataFrame({"row_id": np.asarray(row_id), "fold": fold})


def save_folds(folds: pd.DataFrame, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} already exists; folds are generated once and never overwritten")
    folds.to_csv(path, index=False)
    return sha256_file(path)


def load_folds(path: str | Path, row_id, y, cfg: dict) -> pd.DataFrame:
    """Load the saved assignment and check it against the current training rows."""
    folds = pd.read_csv(path)
    validate_folds(folds, row_id, y, cfg)
    return folds


def validate_folds(folds: pd.DataFrame, row_id, y, cfg: dict) -> dict:
    k = cfg["cv"]["n_splits"]
    row_id, y = np.asarray(row_id), np.asarray(y)
    if len(folds) != len(row_id) or not np.array_equal(folds["row_id"].to_numpy(), row_id):
        raise FoldIntegrityError("fold file rows do not match the training rows (order or ids differ)")
    f = folds["fold"].to_numpy()
    if set(np.unique(f)) != set(range(k)):
        raise FoldIntegrityError("fold labels are not 0..k-1")
    pos = np.bincount(f[y == 1], minlength=k)
    size = np.bincount(f, minlength=k)
    if pos.max() - pos.min() > 1 or size.max() - size.min() > 1:
        raise FoldIntegrityError(f"folds not stratified: positives {pos}, sizes {size}")
    return {"fold_sizes": size.tolist(), "fold_positives": pos.tolist()}


def fold_indices(folds: pd.DataFrame, k: int):
    f = folds["fold"].to_numpy()
    return np.flatnonzero(f != k), np.flatnonzero(f == k)
