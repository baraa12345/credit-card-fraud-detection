import os
import numpy as np
import pytest
from sklearn.base import clone
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
from conftest import make_synth_df
from fraudexp.grids import enumerate_candidates
from fraudexp.pipelines import (build_pipeline, FoldWeightedXGB, expected_smote_count, fitted_diagnostics,
                                resolve_n_jobs)
from fraudexp.data import EXPECTED_FEATURES


def first(cfg, cid):
    return [c for c in enumerate_candidates(cfg) if c.config_id == cid][0]


def test_nine_pipelines_structure(base_cfg):
    """Unmodified (real) configuration: step order, SMOTE placement, weighting, fixed settings."""
    for cid, spec in base_cfg["configurations"].items():
        p = build_pipeline(base_cfg, first(base_cfg, cid))
        names = [n for n, _ in p.steps]
        assert isinstance(p, Pipeline)
        assert names == (["prep", "smote", "clf"] if spec["strategy"] == "smote" else ["prep", "clf"])
        clf = p.named_steps["clf"]
        if spec["classifier"] in ("LR", "RF"):
            assert clf.class_weight == ("balanced" if spec["strategy"] == "class_weight" else None)
        if spec["classifier"] == "XGB":
            assert isinstance(clf, FoldWeightedXGB) == (spec["strategy"] == "class_weight")
            assert clf.get_params()["n_estimators"] == 300
        if spec["classifier"] == "RF":
            assert clf.n_estimators == 100 and clf.max_features == "sqrt" and clf.n_jobs == os.cpu_count()
        if spec["strategy"] == "smote":
            sm = p.named_steps["smote"]
            assert sm.k_neighbors == 5 and sm.random_state == 42 and sm.sampling_strategy == 0.1
        ct = p.named_steps["prep"]
        assert ct.transformers[0][2] == ["Time", "Amount"] and ct.remainder == "passthrough"


def test_n_jobs_explicit():
    assert resolve_n_jobs(-1) == os.cpu_count() and resolve_n_jobs(2) == 2


def test_scaler_fitted_on_training_fold_only(fast_cfg):
    df = make_synth_df(1500, 50, seed=3)
    X, y = df[EXPECTED_FEATURES], df.Class.to_numpy()
    tr = np.arange(1000)
    p = clone(build_pipeline(fast_cfg, first(fast_cfg, "C1"))).fit(X.iloc[tr], y[tr])
    d = fitted_diagnostics(p, y[tr])
    assert np.allclose(d["scaler_center"], X.iloc[tr][["Time", "Amount"]].median().to_numpy())
    assert not np.allclose(d["scaler_center"], X[["Time", "Amount"]].median().to_numpy())


def test_fold_weighted_xgb_uses_fold_counts():
    df = make_synth_df(1203, 41, seed=4)          # 41 positives -> folds get unequal counts
    X, y = df[EXPECTED_FEATURES].to_numpy(), df.Class.to_numpy()
    from sklearn.model_selection import StratifiedKFold
    vals = []
    for tr, _ in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = FoldWeightedXGB(n_estimators=5, n_jobs=1).fit(X[tr], y[tr])
        vals.append(m.scale_pos_weight_)
        assert m.scale_pos_weight_ == pytest.approx((y[tr] == 0).sum() / (y[tr] == 1).sum())
        assert m.model_.get_params()["scale_pos_weight"] == m.scale_pos_weight_
    assert len(set(np.round(vals, 6))) > 1                       # differs between folds
    full = (y == 0).sum() / (y == 1).sum()
    assert any(abs(v - full) > 1e-9 for v in vals)               # never the full-data value by construction


def test_fold_weighted_xgb_is_clonable():
    m = FoldWeightedXGB(max_depth=6, learning_rate=0.1)
    c = clone(m)
    assert c.get_params() == m.get_params() and not hasattr(c, "model_")


@pytest.mark.parametrize("ratio", [0.1, 0.5, 1.0])
def test_smote_count_rule_matches_library(ratio):
    df = make_synth_df(1600, 48, seed=5)
    X, y = df[EXPECTED_FEATURES].to_numpy(), df.Class.to_numpy()
    Xr, yr = SMOTE(sampling_strategy=ratio, k_neighbors=5, random_state=42).fit_resample(X, y)
    assert len(yr) - len(y) == expected_smote_count(y, ratio)
    assert np.array_equal(Xr[:len(X)], X)                       # originals returned first, unchanged
    assert (yr[len(y):] == 1).all()                              # all synthetic rows are frauds


def test_smote_not_applied_at_prediction(fast_cfg):
    df = make_synth_df(1500, 50, seed=6)
    X, y = df[EXPECTED_FEATURES], df.Class.to_numpy()
    c = [c for c in enumerate_candidates(fast_cfg) if c.config_id == "C3" and c.smote_ratio == 1.0][0]
    p = clone(build_pipeline(fast_cfg, c)).fit(X.iloc[:1000], y[:1000])
    proba = p.predict_proba(X.iloc[1000:])
    assert proba.shape == (500, 2)                               # validation rows not resampled


def test_clone_gives_independent_unfitted_pipelines(fast_cfg):
    df = make_synth_df(800, 30, seed=7)
    X, y = df[EXPECTED_FEATURES], df.Class.to_numpy()
    base = build_pipeline(fast_cfg, first(fast_cfg, "C4"))
    a = clone(base).fit(X.iloc[:400], y[:400])
    b = clone(base)
    assert not hasattr(b.named_steps["clf"], "estimators_") and hasattr(a.named_steps["clf"], "estimators_")


def test_all_nine_fit_and_predict_deterministically(fast_cfg):
    df = make_synth_df(1200, 45, seed=8)
    X, y = df[EXPECTED_FEATURES], df.Class.to_numpy()
    for cid in fast_cfg["configurations"]:
        p1 = clone(build_pipeline(fast_cfg, first(fast_cfg, cid))).fit(X.iloc[:900], y[:900])
        p2 = clone(build_pipeline(fast_cfg, first(fast_cfg, cid))).fit(X.iloc[:900], y[:900])
        a, b = p1.predict_proba(X.iloc[900:])[:, 1], p2.predict_proba(X.iloc[900:])[:, 1]
        assert np.all((a >= 0) & (a <= 1))
        assert np.max(np.abs(a - b)) <= fast_cfg["reproducibility"]["prob_abs_tolerance"], cid


def test_lr_l1_ratio_zero_equals_l2_penalty(base_cfg):
    """Methodology specifies an L2 penalty; config expresses it as l1_ratio=0 (sklearn 1.9 API)."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    df = make_synth_df(600, 40, seed=40)
    X, y = df[EXPECTED_FEATURES].to_numpy(), df.Class.to_numpy()
    ours = build_pipeline(base_cfg, first(base_cfg, "C1")).named_steps["clf"]
    assert ours.l1_ratio == 0.0 and ours.solver == "lbfgs" and ours.max_iter == 5000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ref = LogisticRegression(penalty="l2", C=0.01, solver="lbfgs", max_iter=5000, random_state=42).fit(X, y)
    assert np.allclose(clone(ours).fit(X, y).coef_, ref.coef_, atol=1e-10)
