"""End-to-end CV workflow on synthetic data: logging, checkpoints, resume, OOF integrity, runtime rule."""
import copy, json
import numpy as np
import pandas as pd
import pytest
from conftest import make_synth_df
from fraudexp.cv import make_folds
from fraudexp.cv_runner import CVRunner, ResumeConflictError
from fraudexp.data import EXPECTED_FEATURES
from fraudexp.grids import enumerate_candidates


def setup(cfg, n=1500, pos=50, seed=11):
    df = make_synth_df(n, pos, seed=seed)
    folds = make_folds(df.row_id, df.Class, cfg)
    return df, folds


def runner(cfg, df, folds, out, **kw):
    return CVRunner(cfg, df[EXPECTED_FEATURES], df.Class.to_numpy(), df.row_id.to_numpy(), folds, out,
                    real_data=False, data_hash="synthetic", **kw)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    import sys
    from fraudexp.config import load_config
    cfg = load_config()
    cfg["classifiers"]["RF"]["fixed"]["n_estimators"] = 10
    cfg["classifiers"]["XGB"]["fixed"]["n_estimators"] = 20
    out = tmp_path_factory.mktemp("full")
    df, folds = setup(cfg)
    r = runner(cfg, df, folds, out)
    n = r.run()
    return cfg, df, folds, out, n


def test_full_grid_runs_300_fits(full_run):
    cfg, df, folds, out, n = full_run
    cv = pd.read_csv(out / "cv_results.csv")
    assert n == 300 and len(cv) == 300 and cv.candidate_id.nunique() == 60
    assert (cv.groupby("candidate_id").fold.nunique() == 5).all()
    assert cv[cv.strategy != "smote"].synthetic_count.eq(0).all()
    assert cv[cv.strategy == "smote"].synthetic_count.gt(0).all()
    spw = cv[cv.config_id == "C8"].scale_pos_weight
    assert spw.notna().all() and np.allclose(spw, (cv[cv.config_id == "C8"].n_train - cv[cv.config_id == "C8"].n_train_pos)
                                             / cv[cv.config_id == "C8"].n_train_pos)


def test_oof_every_row_exactly_once(full_run):
    cfg, df, folds, out, _ = full_run
    z = np.load(out / "oof_predictions.npz")
    assert np.array_equal(z["row_id"], df.row_id.to_numpy())
    cands = [k for k in z.files if k not in ("row_id", "y", "fold")]
    assert len(cands) == 60
    for k in cands:
        assert z[k].shape == (len(df),) and np.isfinite(z[k]).all()


def test_log_has_one_line_per_fit(full_run):
    *_, out, _ = full_run
    ev = [json.loads(l)["event"] for l in (out / "experiment_log.jsonl").read_text().splitlines()]
    assert ev.count("fold_done") == 300 and ev[0] == "run_start" and "cv_complete" in ev
    assert "runtime_projection" in ev


def test_resume_after_interruption_does_not_refit(fast_cfg, tmp_path):
    df, folds = setup(fast_cfg, 900, 36, 12)
    cands = [c for c in enumerate_candidates(fast_cfg) if c.config_id in ("C1", "C3")]   # 16 candidates
    r = runner(fast_cfg, df, folds, tmp_path)
    assert r.run(cands, max_fits=23, time_probe=False) == 23                         # "interrupted"
    r2 = runner(fast_cfg, df, folds, tmp_path)                                       # new session
    assert r2.run(cands, time_probe=False) == 80 - 23
    cv = pd.read_csv(tmp_path / "cv_results.csv")
    assert len(cv) == 80 and not cv.duplicated(["candidate_id", "fold"]).any()
    assert json.loads((tmp_path / "run_state.json").read_text())["resumed"] == 1


def test_corrupted_checkpoint_is_refitted_identically(fast_cfg, tmp_path):
    df, folds = setup(fast_cfg, 900, 36, 13)
    cands = [c for c in enumerate_candidates(fast_cfg) if c.config_id == "C4"]
    r = runner(fast_cfg, df, folds, tmp_path)
    r.run(cands, time_probe=False)
    f = tmp_path / "checkpoints/oof/C4_k00_f2.npy"
    original = np.load(f).copy()
    np.save(f, original * 0)                                                         # corrupt one fold
    assert runner(fast_cfg, df, folds, tmp_path).run(cands, time_probe=False) == 1   # only that fold
    assert np.max(np.abs(np.load(f) - original)) <= fast_cfg["reproducibility"]["prob_abs_tolerance"]


def test_resume_refused_when_settings_change(fast_cfg, tmp_path):
    df, folds = setup(fast_cfg, 600, 30, 14)
    runner(fast_cfg, df, folds, tmp_path)
    changed = copy.deepcopy(fast_cfg); changed["smote"]["k_neighbors"] = 3
    with pytest.raises(ResumeConflictError):
        runner(changed, df, folds, tmp_path)
    with pytest.raises(ResumeConflictError):
        CVRunner(fast_cfg, df[EXPECTED_FEATURES], df.Class.to_numpy(), df.row_id.to_numpy(), folds, tmp_path,
                 real_data=False, data_hash="other")


def test_real_data_training_blocked_without_authorisation(base_cfg, tmp_path):
    df, folds = setup(base_cfg, 300, 20, 15)
    base_cfg = copy.deepcopy(base_cfg); base_cfg["authorized_to_train_on_real_data"] = False
    with pytest.raises(PermissionError):
        CVRunner(base_cfg, df[EXPECTED_FEATURES], df.Class.to_numpy(), df.row_id.to_numpy(), folds, tmp_path,
                 real_data=True, data_hash="x")


def test_runtime_rule_applies_fallback_to_all_smote_configs(fast_cfg, tmp_path):
    cfg = copy.deepcopy(fast_cfg); cfg["runtime_guard"]["max_projected_hours"] = 1e-9
    df, folds = setup(cfg, 600, 30, 16)
    r = runner(cfg, df, folds, tmp_path)
    r.run(max_fits=0)                                       # only the timing probes run
    st = json.loads((tmp_path / "run_state.json").read_text())
    assert st["drop_ratios"] == [1.0] and len(st["deviations"]) == 1
    assert st["runtime_projection"]["projected_hours"] > 1e-9
    r2 = runner(cfg, df, folds, tmp_path); r2.run()
    cv = pd.read_csv(tmp_path / "cv_results.csv")
    assert cv.candidate_id.nunique() == 48 and 1.0 not in set(cv.smote_ratio.dropna())


def test_projection_scales_with_smote_rows(fast_cfg, tmp_path):
    df, folds = setup(fast_cfg, 1000, 40, 17)
    r = runner(fast_cfg, df, folds, tmp_path)
    one = {"LR": 1.0, "RF": 1.0, "XGB": 1.0}
    c = enumerate_candidates(fast_cfg)
    h = r.project_runtime(c, one)
    # 36 non-SMOTE candidates x 5 fits + SMOTE candidates weighted by (1 + synthetic/n_train)
    assert h * 3600 > 300 and h * 3600 < 300 * 2.1
