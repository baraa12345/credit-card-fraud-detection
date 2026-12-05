"""Synthetic-only tests for the RQ3 arm construction."""
import numpy as np
import pytest
from fraudexp.rq3 import build_arms, smote_synthetic_only, RQ3AssertionError
from imblearn.over_sampling import SMOTE


def data(seed=0, n=3000, pos=40, test_pos=12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)); y = np.zeros(n, dtype=int); y[:pos] = 1; X[:pos] += 1.5
    Xt = rng.normal(size=(test_pos, 6)) + 1.5
    return X, y, Xt


def test_exact_counts_and_separation():
    X, y, Xt = data()
    N = int(0.1 * (y == 0).sum() - y.sum())          # what the ratio rule gives for Arm A
    a = build_arms(X, y, Xt, N, seed=43)
    r = a["record"]
    assert len(a["syn_A"]) == len(a["syn_L"]) == N
    assert r["rows_per_arm"] == len(y) + N and r["frauds_per_arm"] == y.sum() + N
    assert np.array_equal(a["XA"][:len(y)], X) and np.array_equal(a["XL"][:len(y)], X)
    assert r["syn_A_sha256"] != r["syn_L_sha256"]


def test_ratio_setting_would_not_equalise_counts():
    """Why the dictionary target is required: the same ratio on Arm L's larger pool creates fewer rows."""
    X, y, Xt = data()
    _, yA = SMOTE(sampling_strategy=0.1, random_state=42).fit_resample(X, y)
    Xp, yp = np.vstack([X, Xt]), np.r_[y, np.ones(len(Xt), int)]
    _, yL = SMOTE(sampling_strategy=0.1, random_state=42).fit_resample(Xp, yp)
    assert (len(yA) - len(y)) - (len(yL) - len(yp)) == len(Xt)


def test_arm_A_dict_target_equals_ratio_run_for_same_seed():
    """Arm A with {1: n_pos + N} reproduces the ratio-based main-experiment SMOTE rows (same seed)."""
    X, y, Xt = data(1)
    Xr, yr = SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=42).fit_resample(X, y)
    N = len(yr) - len(y)
    assert np.array_equal(smote_synthetic_only(X, y, N, 42), Xr[len(X):])


def test_seeds_differ_and_are_reproducible():
    X, y, Xt = data(2)
    a1, a2, b = build_arms(X, y, Xt, 100, 44), build_arms(X, y, Xt, 100, 44), build_arms(X, y, Xt, 100, 45)
    assert a1["record"]["syn_L_sha256"] == a2["record"]["syn_L_sha256"]
    assert a1["record"]["syn_A_sha256"] != b["record"]["syn_A_sha256"]


def test_test_fraud_as_training_row_is_detected():
    X, y, Xt = data(3)
    X2 = X.copy(); X2[0] = Xt[0]                       # plant a test fraud among the training rows
    with pytest.raises(RQ3AssertionError, match="test fraud appears"):
        build_arms(X2, y, Xt, 50, 42)
