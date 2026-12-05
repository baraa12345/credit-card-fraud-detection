"""Synthetic-only tests of the final-evaluation code."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score
from fraudexp.evaluation import (planned_comparisons, stratified_bootstrap_indices, bootstrap, paired_comparisons,
                                 percentile_ci, point_metrics, _derived, _threshold_counts)


def test_eighteen_planned_comparisons(base_cfg):
    c = planned_comparisons(base_cfg)
    assert len(c) == 18 and sum(x["rq"] == "RQ1" for x in c) == 9
    assert {(x["A"], x["B"]) for x in c if x["rq"] == "RQ1" and x["within"] == "none"} == {("C1", "C4"), ("C1", "C7"), ("C4", "C7")}
    assert {(x["A"], x["B"]) for x in c if x["rq"] == "RQ2" and x["within"] == "XGB"} == {("C7", "C8"), ("C7", "C9"), ("C8", "C9")}
    assert len({(x["A"], x["B"]) for x in c}) == 18


def test_bootstrap_keeps_prevalence_and_is_reproducible():
    y = np.r_[np.ones(95), np.zeros(5000)].astype(int)
    a = list(stratified_bootstrap_indices(y, 5, 42)); b = list(stratified_bootstrap_indices(y, 5, 42))
    for i, j in zip(a, b):
        assert np.array_equal(i, j) and y[i].sum() == 95 and len(i) == len(y)


def test_threshold_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.05).astype(int); p = rng.random(3000) * 0.5 + 0.4 * y
    pred = p >= 0.45
    pr, rc, f1, mcc = _derived(*_threshold_counts(y, pred))
    assert pr == pytest.approx(precision_score(y, pred)) and rc == pytest.approx(recall_score(y, pred))
    assert f1 == pytest.approx(f1_score(y, pred)) and mcc == pytest.approx(matthews_corrcoef(y, pred))


def test_bootstrap_and_paired_intervals(base_cfg):
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.03).astype(int)
    preds = {f"C{i}": np.clip(rng.normal(0.2 + 0.05 * i * y, 0.15), 0, 1) for i in range(1, 10)}
    thr = {c: 0.4 for c in preds}
    samples, fp = bootstrap(y, preds, thr, n_resamples=60, seed=42)
    samples2, fp2 = bootstrap(y, preds, thr, n_resamples=60, seed=42)
    assert fp == fp2 and np.array_equal(samples["C5"]["average_precision"], samples2["C5"]["average_precision"])
    point = {c: average_precision_score(y, p) for c, p in preds.items()}
    rows = paired_comparisons(base_cfg, point, {c: s["average_precision"] for c, s in samples.items()})
    assert len(rows) == 18
    for r in rows:
        assert r["ciadj_low"] <= r["ci95_low"] <= r["ci95_high"] <= r["ciadj_high"]
        assert r["adj_level"] == pytest.approx(1 - 0.05 / 18)
    # identical predictions -> zero difference in every resample
    same = paired_comparisons(base_cfg, point, {c: samples["C1"]["average_precision"] for c in samples})
    assert all(r["ci95_low"] == r["ci95_high"] == 0 and not r["distinguishable_bonferroni"] for r in same)


def test_point_metrics_structure():
    y = np.array([0, 1, 0, 1, 0]); p = np.array([0.1, 0.9, 0.4, 0.6, 0.2])
    m = point_metrics(y, p, 0.55)
    assert m["at_t_star"]["tp"] == 2 and m["at_t_star"]["fp"] == 0 and m["at_0.5"]["threshold"] == 0.5


def test_fast_bootstrap_matches_sklearn_bootstrap(base_cfg):
    """The count-weighted bootstrap reproduces the materialised (sklearn) bootstrap, including ties."""
    from fraudexp.evaluation import fast_bootstrap
    rng = np.random.default_rng(3)
    y = (rng.random(3000) < 0.03).astype(int)
    preds = {f"C{i}": np.round(np.clip(rng.normal(0.2 + 0.06 * i * y, 0.2), 0, 1), 3 if i % 2 else 12)
             for i in range(1, 10)}                                   # rounding -> many ties
    preds["C2"][:50] = 1.0
    thr = {c: 0.35 for c in preds}
    a, fa = bootstrap(y, preds, thr, n_resamples=80, seed=42)
    b, fb, fpre = fast_bootstrap(y, preds, thr, n_resamples=80, seed=42, fingerprint_prefix=80)
    assert fa == fb == fpre
    for c in preds:
        for k in a[c]:
            assert np.allclose(a[c][k], b[c][k], rtol=0, atol=1e-12), (c, k)


def test_fast_bootstrap_prefix_is_nested():
    from fraudexp.evaluation import fast_bootstrap
    rng = np.random.default_rng(4)
    y = (rng.random(800) < 0.05).astype(int); preds = {"C1": rng.random(800)}
    s20, f20, _ = fast_bootstrap(y, preds, {"C1": 0.5}, 20, 42)
    s50, _, p20 = fast_bootstrap(y, preds, {"C1": 0.5}, 50, 42, fingerprint_prefix=20)
    assert p20 == f20 and np.array_equal(s50["C1"]["average_precision"][:20], s20["C1"]["average_precision"])


def test_supersede_archives_and_rehashes(tmp_path):
    from conftest import make_synth_df, sha
    from fraudexp.access import TestAccessController, TestAccessDenied, REQUIRED_FROZEN
    test = tmp_path / "t.csv"; make_synth_df(200, 8, seed=5).to_csv(test, index=False)
    out = tmp_path / "o"; (out / "models").mkdir(parents=True)
    for r in REQUIRED_FROZEN:
        (out / r).write_text(r)
    c = TestAccessController(out, test, sha(test))
    with pytest.raises(TestAccessDenied):
        c.supersede("x.json", test, "early", "archive")
    c.freeze(); c.open_test("main"); (out / "ci.json").write_text("old")
    c.finish("main", ["ci.json"])
    new = tmp_path / "new.json"; new.write_text("new")
    with pytest.raises(TestAccessDenied):
        c.supersede("thresholds.json", new, "not allowed", "archive")
    arch = c.supersede("ci.json", new, "more resamples", "archive/v1")
    assert (out / arch).read_text() == "old" and (out / "ci.json").read_text() == "new"
    assert c.state["main_output_hashes"]["ci.json"] == sha(out / "ci.json")
    assert c.state["main_output_hashes"][arch] == sha(out / arch)
    c.open_test("rq3")                                   # hashes consistent -> later stages still work
    with pytest.raises(TestAccessDenied):
        c.supersede("ci.json", new, "again", "archive/v1")   # archive target exists
