import json
import numpy as np
import pandas as pd
import pytest
from fraudexp.selection import select_per_config, select_primary, summarise_candidates, run_selection
from fraudexp.thresholds import select_threshold
from sklearn.metrics import f1_score


def summary_rows(cid, clf, strat, aps):
    return [{"candidate_id": f"{cid}_k{i:02d}", "config_id": cid, "classifier": clf, "strategy": strat,
             "order": i, "params": json.dumps({"i": i}), "smote_ratio": np.nan, "mean_ap": a, "sd_ap": 0.01,
             "mean_roc_auc": 0.9} for i, a in enumerate(aps)]


def test_tie_within_tolerance_picks_simplest():
    s = pd.DataFrame(summary_rows("C1", "LR", "none", [0.700, 0.7009, 0.650, 0.701]))
    sel = select_per_config(s, 0.001)["C1"]
    assert sel["candidate_id"] == "C1_k00" and sel["tie_break_used"] and sel["highest_mean_candidate"] == "C1_k03"
    s2 = pd.DataFrame(summary_rows("C1", "LR", "none", [0.690, 0.7012, 0.650, 0.702]))
    assert select_per_config(s2, 0.001)["C1"]["candidate_id"] == "C1_k01"


def test_primary_tie_rule(base_cfg):
    sel = {"C9": {"cv_mean_ap": 0.80, "strategy": "smote", "classifier": "XGB"},
           "C5": {"cv_mean_ap": 0.7995, "strategy": "class_weight", "classifier": "RF"},
           "C7": {"cv_mean_ap": 0.7992, "strategy": "none", "classifier": "XGB"},
           "C1": {"cv_mean_ap": 0.60, "strategy": "none", "classifier": "LR"}}
    p = select_primary(sel, base_cfg)
    assert p["config_id"] == "C7" and set(p["tied_configs"]) == {"C9", "C5", "C7"} and p["tie_break_used"]


def brute_force(y, p):
    best = None
    for t in np.unique(p):
        f = f1_score(y, (p >= t).astype(int))
        if best is None or f > best[1] + 1e-15 or (abs(f - best[1]) <= 1e-15 and t > best[0]):
            best = (t, f)
    return best


@pytest.mark.parametrize("seed", range(5))
def test_threshold_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(400) < 0.08).astype(int)
    p = np.round(np.clip(rng.normal(0.2 + 0.4 * y, 0.2), 0, 1), 2)       # rounding creates ties
    t = select_threshold(y, p)
    tb, fb = brute_force(y, p)
    assert t["threshold"] == pytest.approx(tb) and t["oof_f1"] == pytest.approx(fb)


def test_threshold_tie_goes_to_higher():
    y = np.array([1, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    # t=0.9 -> F1 = 2/3 ; t=0.7 -> TP2 FP1 FN0 -> F1 = 0.8 ; unique best = 0.7
    assert select_threshold(y, p)["threshold"] == 0.7
    y2 = np.array([1, 0, 0, 1]); p2 = np.array([0.9, 0.6, 0.5, 0.4])
    # t=0.9: F1=2/3 ; t=0.4: TP2 FP2 -> F1=2/3 -> tie -> higher (0.9)
    assert select_threshold(y2, p2)["threshold"] == 0.9


def test_incomplete_candidate_blocks_selection():
    cv = pd.DataFrame({"candidate_id": ["C1_k00"] * 4, "config_id": "C1", "classifier": "LR", "strategy": "none",
                       "order": 0, "params": "{}", "smote_ratio": np.nan, "fold": [0, 1, 2, 3],
                       "average_precision": 0.5, "roc_auc": 0.9, "fit_seconds": 1.0})
    with pytest.raises(RuntimeError):
        summarise_candidates(cv, 5)


def test_full_selection_workflow_on_synthetic_run(tmp_path):
    """Run a small real CV, then selection + thresholds; outputs written once and frozen."""
    from fraudexp.config import load_config
    from fraudexp.cv import make_folds
    from fraudexp.cv_runner import CVRunner
    from fraudexp.data import EXPECTED_FEATURES
    from conftest import make_synth_df
    cfg = load_config()
    cfg["classifiers"]["RF"]["fixed"]["n_estimators"] = 8
    cfg["classifiers"]["XGB"]["fixed"]["n_estimators"] = 15
    df = make_synth_df(1200, 45, seed=21)
    folds = make_folds(df.row_id, df.Class, cfg)
    CVRunner(cfg, df[EXPECTED_FEATURES], df.Class.to_numpy(), df.row_id.to_numpy(), folds, tmp_path,
             real_data=False, data_hash="s").run(time_probe=False)
    res = run_selection(tmp_path, cfg)
    assert set(res["selected"]) == {f"C{i}" for i in range(1, 10)}
    assert res["primary"]["config_id"] in res["selected"]
    for cid, t in res["thresholds"].items():
        assert 0 <= t["threshold"] <= 1 and 0 < t["oof_f1"] <= 1
    sel = json.loads((tmp_path / "selected_configs.json").read_text())
    assert sel["source"] == "training cross-validation only"
    with pytest.raises(FileExistsError):
        run_selection(tmp_path, cfg)
    # final refit workflow (synthetic only)
    from fraudexp.final_models import fit_final_models
    info = fit_final_models(cfg, df[EXPECTED_FEATURES], df.Class.to_numpy(), tmp_path, real_data=False)
    assert len(info) == 9 and all((tmp_path / v["path"]).exists() for v in info.values())
    blocked = load_config(); blocked["authorized_to_train_on_real_data"] = False
    with pytest.raises(PermissionError):
        fit_final_models(blocked, df[EXPECTED_FEATURES], df.Class.to_numpy(), tmp_path, real_data=True)
