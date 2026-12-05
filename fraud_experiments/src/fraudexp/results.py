"""Authoritative CV results: one verified record per (candidate_id, fold).

A record is valid only if its OOF file exists, its SHA-256 equals the stored hash, its length equals
n_val, and its stored validation-row fingerprint matches the frozen fold assignment.
Used by the runner (to reconcile before resuming) and by selection (strict validation)."""
from __future__ import annotations
import csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from .hashing import sha256_file

CV_FIELDS = ["candidate_id", "config_id", "classifier", "strategy", "order", "params", "smote_ratio",
             "fold", "n_train", "n_train_pos", "n_val", "n_val_pos", "average_precision", "roc_auc",
             "fit_seconds", "synthetic_count", "scale_pos_weight", "val_rows_sha256", "oof_file", "oof_sha256"]


class ResultsIntegrityError(RuntimeError):
    pass


def rows_fingerprint(row_ids) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(row_ids, dtype=np.int64)).tobytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows_atomic(path: Path, rows: list[dict]):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CV_FIELDS)
        w.writeheader()
        w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def check_row(out: Path, r: dict, expected_val_fp: str | None = None) -> str | None:
    """Return None if the record is valid, else the reason it is not."""
    p = Path(out) / r["oof_file"]
    if not p.exists():
        return "oof file missing"
    if sha256_file(p) != r["oof_sha256"]:
        return "oof hash mismatch"
    try:
        n = len(np.load(p))
    except Exception as e:  # unreadable file
        return f"oof unreadable: {e}"
    if n != int(r["n_val"]):
        return "oof length != n_val"
    if expected_val_fp is not None and r.get("val_rows_sha256") != expected_val_fp:
        return "validation rows do not match the frozen fold"
    return None


def reconcile(out: Path, results_path: Path, val_fps: dict, logger=None) -> dict:
    """Runner-side recovery. Keep exactly one valid record per (candidate, fold). Invalid records and
    every record of a duplicated key are removed from cv_results.csv (atomic rewrite) and archived in
    cv_results_invalidated.csv with the reason; their folds will be refitted. Returns the valid map."""
    rows = read_rows(results_path)
    keep, dropped, by_key = [], [], {}
    for r in rows:
        by_key.setdefault((r["candidate_id"], int(r["fold"])), []).append(r)
    for key, rs in by_key.items():
        if len(rs) > 1:
            dropped += [(r, f"duplicate record ({len(rs)} for this candidate/fold)") for r in rs]
            continue
        reason = check_row(out, rs[0], val_fps.get(key[1]))
        (dropped.append((rs[0], reason)) if reason else keep.append(rs[0]))
    if dropped:
        arch = Path(out) / "cv_results_invalidated.csv"
        new = not arch.exists()
        with open(arch, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CV_FIELDS + ["invalidated_reason", "invalidated_at"])
            if new:
                w.writeheader()
            for r, why in dropped:
                w.writerow({**{k: r.get(k, "") for k in CV_FIELDS}, "invalidated_reason": why,
                            "invalidated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        for r, _ in dropped:                       # remove the stale OOF file so it cannot be reused
            p = Path(out) / r["oof_file"]
            if p.exists():
                p.unlink()
        write_rows_atomic(results_path, keep)
        if logger:
            for r, why in dropped:
                logger.log("record_invalidated", candidate_id=r["candidate_id"], fold=int(r["fold"]), reason=why)
    return {(r["candidate_id"], int(r["fold"])): r for r in keep}


def validate_complete_grid(out: Path, cfg: dict, expected_candidates, folds: pd.DataFrame) -> pd.DataFrame:
    """Selection-side strict check. Fails (ResultsIntegrityError) on ANY problem; never repairs."""
    from .cv import fold_indices
    out = Path(out)
    k = cfg["cv"]["n_splits"]
    problems = []
    rows = read_rows(out / "cv_results.csv")
    exp = {c.candidate_id: c for c in expected_candidates}
    if not rows:
        raise ResultsIntegrityError("cv_results.csv is missing or empty")
    keys = [(r["candidate_id"], int(r["fold"])) for r in rows]
    dup = {x for x in keys if keys.count(x) > 1} if len(set(keys)) != len(keys) else set()
    if dup:
        problems.append(f"duplicate candidate/fold records: {sorted(dup)[:10]}")
    unexpected = sorted({c for c, _ in keys} - set(exp))
    if unexpected:
        problems.append(f"unexpected candidates: {unexpected[:10]}")
    bad_fold = sorted({(c, f) for c, f in keys if not 0 <= f < k})
    if bad_fold:
        problems.append(f"invalid fold numbers: {bad_fold[:10]}")
    present = set(keys)
    missing = [(c, f) for c in exp for f in range(k) if (c, f) not in present]
    if missing:
        problems.append(f"missing {len(missing)} candidate/fold results, e.g. {missing[:5]}")
    val_fps = {f: rows_fingerprint(folds["row_id"].to_numpy()[fold_indices(folds, f)[1]]) for f in range(k)}
    for r in rows:
        c = exp.get(r["candidate_id"])
        if c is None:
            continue
        meta = {"config_id": c.config_id, "classifier": c.classifier, "strategy": c.strategy, "order": str(c.order),
                "params": json.dumps(c.params, sort_keys=True),
                "smote_ratio": "" if c.smote_ratio is None else str(c.smote_ratio)}
        diff = {m: (r[m], v) for m, v in meta.items() if r[m] != v}
        if diff:
            problems.append(f"{r['candidate_id']} f{r['fold']}: metadata differs from frozen config {diff}")
        why = check_row(out, r, val_fps.get(int(r["fold"])))
        if why:
            problems.append(f"{r['candidate_id']} f{r['fold']}: {why}")
    n_exp = len(exp)
    if not problems and (len(rows) != n_exp * k):
        problems.append(f"expected {n_exp * k} records, found {len(rows)}")
    if problems:
        raise ResultsIntegrityError("CV results failed validation:\n  - " + "\n  - ".join(problems))
    df = pd.DataFrame(rows)
    for col in ("order", "fold", "n_train", "n_train_pos", "n_val", "n_val_pos"):
        df[col] = df[col].astype(int)
    for col in ("average_precision", "roc_auc", "fit_seconds"):
        df[col] = df[col].astype(float)
    df["smote_ratio"] = pd.to_numeric(df["smote_ratio"], errors="coerce")
    return df


def validate_oof_archive(out: Path, verified: pd.DataFrame, folds: pd.DataFrame, cfg: dict, needed=None):
    """oof_predictions.npz must contain exactly the verified candidates, each equal (bit for bit) to its
    verified fold files placed at the frozen fold positions."""
    from .cv import fold_indices
    out = Path(out)
    z = np.load(out / "oof_predictions.npz")
    cands = sorted(verified.candidate_id.unique())
    stored = sorted(f for f in z.files if f not in ("row_id", "y", "fold"))
    if stored != cands:
        raise ResultsIntegrityError(f"OOF archive candidates differ from verified results "
                                    f"(extra {sorted(set(stored) - set(cands))[:5]}, missing {sorted(set(cands) - set(stored))[:5]})")
    if not np.array_equal(z["row_id"], folds["row_id"].to_numpy()) or not np.array_equal(z["fold"], folds["fold"].to_numpy()):
        raise ResultsIntegrityError("OOF archive row order or fold assignment differs from cv_folds")
    for c in (needed or cands):
        oof = z[c]
        for _, r in verified[verified.candidate_id == c].iterrows():
            _, va = fold_indices(folds, int(r["fold"]))
            if not np.array_equal(oof[va], np.load(out / r["oof_file"])):
                raise ResultsIntegrityError(f"OOF archive for {c} fold {r['fold']} differs from its verified fold file")
    return z
