"""RQ3 controlled SMOTE contamination demonstration (Methodology v2.1, Section 9).

Arm A (valid):        SMOTE seeded on the 378 training frauds.
Arm L (contaminated): SMOTE seeded on the 378 training frauds + 95 test frauds.
Both arms add exactly N synthetic frauds (explicit dictionary target) to the SAME 226,980 real training rows.
The 95 test frauds are SMOTE seeds/neighbours in Arm L only and never training rows.
Every Arm L number is a contaminated procedure, not a valid performance estimate."""
from __future__ import annotations
import hashlib
import numpy as np
from imblearn.over_sampling import SMOTE

CONTAMINATED_LABEL = "contaminated procedure – not a valid performance estimate"


class RQ3AssertionError(AssertionError):
    pass


def _check(cond, msg):
    if not cond:
        raise RQ3AssertionError(msg)


def smote_synthetic_only(X_pool, y_pool, n_new: int, seed: int, k: int = 5):
    """Exactly n_new synthetic minority rows. imbalanced-learn returns the original rows first (asserted),
    so the trailing n_new rows are the synthetic ones."""
    X_pool, y_pool = np.asarray(X_pool), np.asarray(y_pool)
    n_min = int((y_pool == 1).sum())
    Xr, yr = SMOTE(sampling_strategy={1: n_min + n_new}, k_neighbors=k, random_state=seed).fit_resample(X_pool, y_pool)
    _check(np.array_equal(Xr[:len(X_pool)], X_pool) and np.array_equal(yr[:len(y_pool)], y_pool),
           "SMOTE did not return the original rows first, unchanged")
    syn = Xr[len(X_pool):]
    _check(len(syn) == n_new, f"SMOTE created {len(syn)} rows, expected {n_new}")
    _check((yr[len(y_pool):] == 1).all(), "synthetic rows not all labelled 1")
    return syn


def array_sha256(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def build_arms(Xs_train, y_train, Xs_test_frauds, n_new: int, seed: int, k: int = 5) -> dict:
    """Return both matched training sets plus an integrity record. Raises RQ3AssertionError on any failure."""
    Xs_train, y_train = np.asarray(Xs_train, dtype=float), np.asarray(y_train).astype(int)
    Xtf = np.asarray(Xs_test_frauds, dtype=float)
    n_real, n_pos = len(y_train), int(y_train.sum())
    # Arm A: pool = training rows only
    syn_A = smote_synthetic_only(Xs_train, y_train, n_new, seed, k)
    # Arm L: pool = training rows + test frauds (legitimate test rows never included)
    pool_X = np.vstack([Xs_train, Xtf]); pool_y = np.r_[y_train, np.ones(len(Xtf), dtype=int)]
    syn_L = smote_synthetic_only(pool_X, pool_y, n_new, seed, k)
    XA = np.vstack([Xs_train, syn_A]); yA = np.r_[y_train, np.ones(n_new, dtype=int)]
    XL = np.vstack([Xs_train, syn_L]); yL = np.r_[y_train, np.ones(n_new, dtype=int)]
    # ---- assertions (Methodology 9.2) ----
    for name, X_, y_ in (("A", XA, yA), ("L", XL, yL)):
        _check(len(X_) == n_real + n_new and len(y_) == n_real + n_new, f"arm {name}: row count")
        _check(int(y_.sum()) == n_pos + n_new, f"arm {name}: fraud count")
        _check((y_[n_real:] == 1).all(), f"arm {name}: synthetic labels")
    _check(np.array_equal(XA[:n_real], Xs_train) and np.array_equal(XL[:n_real], Xs_train)
           and np.array_equal(yA[:n_real], y_train) and np.array_equal(yL[:n_real], y_train),
           "real training rows differ between arms")
    # test frauds never appear as training rows (exact row match against real and synthetic rows)
    tf = {r.tobytes() for r in Xtf}
    _check(not any(r.tobytes() in tf for r in XA), "a test fraud appears as an Arm A training row")
    _check(not any(r.tobytes() in tf for r in XL), "a test fraud appears as an Arm L training row")
    _check(not np.array_equal(syn_A, syn_L), "arms produced identical synthetic rows (contamination had no effect)")
    record = {"seed": seed, "N": n_new, "n_real_rows": n_real, "n_real_frauds": n_pos,
              "n_test_fraud_seeds_L": len(Xtf), "rows_per_arm": n_real + n_new, "frauds_per_arm": n_pos + n_new,
              "real_rows_identical": True, "synthetic_all_label_1": True, "test_frauds_not_training_rows": True,
              "syn_A_sha256": array_sha256(syn_A), "syn_L_sha256": array_sha256(syn_L),
              "real_rows_sha256": array_sha256(Xs_train)}
    return {"XA": XA, "yA": yA, "XL": XL, "yL": yL, "syn_A": syn_A, "syn_L": syn_L, "record": record}
