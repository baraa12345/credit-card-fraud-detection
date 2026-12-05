"""Regression tests for the two review findings (5 Dec 2026), synthetic data only.

Issue 1: a recovered (refitted) fold must REPLACE its old record; duplicates or stale records must
         never reach selection statistics.
Issue 2: selection must verify the complete expected grid (60 x 5, or 48 x 5 under the recorded
         SMOTE fallback), the OOF hashes, and the OOF archive, and fail safely otherwise.
"""
import copy, csv, json, shutil
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from conftest import make_synth_df
from fraudexp.config import load_config
from fraudexp.cv import make_folds, fold_indices
from fraudexp.cv_runner import CVRunner
from fraudexp.data import EXPECTED_FEATURES
from fraudexp.grids import enumerate_candidates
from fraudexp.results import ResultsIntegrityError, read_rows, write_rows_atomic
from fraudexp.selection import run_selection, validate_for_selection, summarise_candidates


def tiny_cfg(limit_hours=8.0):
    cfg = load_config()
    cfg["classifiers"]["RF"]["fixed"]["n_estimators"] = 5
    cfg["classifiers"]["XGB"]["fixed"]["n_estimators"] = 10
    cfg["runtime_guard"]["max_projected_hours"] = limit_hours
    return cfg


DF = make_synth_df(800, 30, seed=99)
FOLDS = make_folds(DF.row_id, DF.Class, load_config())


def runner(cfg, out):
    return CVRunner(cfg, DF[EXPECTED_FEATURES], DF.Class.to_numpy(), DF.row_id.to_numpy(), FOLDS, out,
                    real_data=False, data_hash="synthetic")


@pytest.fixture(scope="module")
def full_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("full_grid")
    runner(tiny_cfg(), out).run()
    return out


@pytest.fixture(scope="module")
def fallback_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("fallback_grid")
    runner(tiny_cfg(1e-9), out).run()
    return out


@pytest.fixture
def work(full_dir, tmp_path):
    """A private copy of the completed full-grid run that a test may tamper with."""
    d = tmp_path / "run"
    shutil.copytree(full_dir, d)
    return d


def independent_mean_ap(out, cid):
    """AP per fold recomputed from the verified OOF fold files and the true labels."""
    y = DF.Class.to_numpy()
    aps = []
    for k in range(5):
        _, va = fold_indices(FOLDS, k)
        aps.append(average_precision_score(y[va], np.load(out / f"checkpoints/oof/{cid}_f{k}.npy")))
    return float(np.mean(aps))


# ------------------------------ Issue 1 ------------------------------
def test_corrupted_checkpoint_recovery_leaves_one_record(work):
    f = work / "checkpoints/oof/C4_k00_f2.npy"
    np.save(f, np.zeros_like(np.load(f)))                                  # corrupt
    assert runner(tiny_cfg(), work).run() == 1                             # only that fold refitted
    rows = read_rows(work / "cv_results.csv")
    keys = [(r["candidate_id"], r["fold"]) for r in rows]
    assert len(rows) == 300 and len(set(keys)) == 300
    arch = pd.read_csv(work / "cv_results_invalidated.csv")
    assert len(arch) == 1 and arch.iloc[0].candidate_id == "C4_k00" and arch.iloc[0].fold == 2
    assert arch.iloc[0].invalidated_reason == "oof hash mismatch"
    ev = [json.loads(l) for l in (work / "experiment_log.jsonl").read_text().splitlines()]
    assert any(e["event"] == "record_invalidated" and e["candidate_id"] == "C4_k00" for e in ev)


def test_stale_duplicate_from_old_behaviour_is_removed_and_refitted(work):
    """Reproduces the reported bug: an old record left beside its replacement (with a different AP)."""
    rows = read_rows(work / "cv_results.csv")
    stale = dict(next(r for r in rows if r["candidate_id"] == "C7_k01" and r["fold"] == "3"))
    stale["average_precision"] = "0.0"                                     # would bias the mean
    write_rows_atomic(work / "cv_results.csv", rows + [stale])
    with pytest.raises(ResultsIntegrityError, match="duplicate"):
        validate_for_selection(work, tiny_cfg())                           # selection refuses
    assert runner(tiny_cfg(), work).run() == 1                             # runner reconciles + refits
    rows = read_rows(work / "cv_results.csv")
    c7 = [r for r in rows if r["candidate_id"] == "C7_k01" and r["fold"] == "3"]
    assert len(c7) == 1 and float(c7[0]["average_precision"]) > 0


def test_selection_statistics_correct_after_recovery(work):
    for cid, k in [("C1_k02", 0), ("C6_k05", 4), ("C9_k11", 1)]:
        f = work / f"checkpoints/oof/{cid}_f{k}.npy"
        np.save(f, np.load(f)[::-1].copy())                                # corrupt three folds
    rows = read_rows(work / "cv_results.csv")                              # plus a stale duplicate
    write_rows_atomic(work / "cv_results.csv", rows + [dict(rows[10], average_precision="0.0")])
    assert runner(tiny_cfg(), work).run() == 4
    res = run_selection(work, tiny_cfg())
    assert res["validation"] == {"plan": "full", "candidates": 60, "records": 300, "unique_candidate_folds": 300}
    summ = pd.read_csv(work / "candidate_summary.csv")
    assert len(summ) == 60 and (summ.n_records == 5).all()
    for cid in summ.candidate_id:
        assert summ.set_index("candidate_id").loc[cid, "mean_ap"] == pytest.approx(independent_mean_ap(work, cid), abs=1e-12)
    for cid, v in res["selected"].items():
        assert v["cv_mean_ap"] == pytest.approx(independent_mean_ap(work, v["candidate_id"]), abs=1e-12)


def test_missing_oof_file_triggers_refit(work):
    (work / "checkpoints/oof/C2_k03_f0.npy").unlink()
    with pytest.raises(ResultsIntegrityError, match="oof file missing"):
        validate_for_selection(work, tiny_cfg())
    assert runner(tiny_cfg(), work).run() == 1
    validate_for_selection(work, tiny_cfg())


def test_selection_refuses_hash_mismatch_without_repairing(work):
    f = work / "checkpoints/oof/C5_k01_f1.npy"
    np.save(f, np.load(f) * 0.5)
    before = (work / "cv_results.csv").read_bytes()
    with pytest.raises(ResultsIntegrityError, match="oof hash mismatch"):
        run_selection(work, tiny_cfg())
    assert (work / "cv_results.csv").read_bytes() == before                # selection never repairs
    assert not (work / "selected_configs.json").exists()


def test_summary_refuses_duplicates_directly():
    cv = pd.DataFrame({"candidate_id": ["A"] * 6, "config_id": "C1", "classifier": "LR", "strategy": "none",
                       "order": 0, "params": "{}", "smote_ratio": np.nan, "fold": [0, 1, 2, 3, 4, 4],
                       "average_precision": 0.5, "roc_auc": 0.9, "fit_seconds": 1.0})
    with pytest.raises(ResultsIntegrityError, match="duplicate"):
        summarise_candidates(cv, 5)


# ------------------------------ Issue 2 ------------------------------
def test_full_plan_validates_60_by_5(full_dir):
    cv, oof, rep = validate_for_selection(full_dir, tiny_cfg())
    assert rep == {"plan": "full", "candidates": 60, "records": 300, "unique_candidate_folds": 300}
    assert (cv.groupby("candidate_id").fold.apply(lambda s: sorted(s) == [0, 1, 2, 3, 4])).all()


def test_fallback_plan_validates_48_by_5(fallback_dir, tmp_path):
    st = json.loads((fallback_dir / "run_state.json").read_text())
    assert st["drop_ratios"] == [1.0] and len(st["deviations"]) == 1
    cv, oof, rep = validate_for_selection(fallback_dir, tiny_cfg(1e-9))
    assert rep == {"plan": "fallback (r = 1.0 dropped)", "candidates": 48, "records": 240,
                   "unique_candidate_folds": 240}
    assert 1.0 not in set(cv.smote_ratio.dropna())
    d = tmp_path / "fb"; shutil.copytree(fallback_dir, d)
    assert len(run_selection(d, tiny_cfg(1e-9))["selected"]) == 9


def test_fallback_run_with_extra_ratio_records_is_refused(fallback_dir, full_dir, tmp_path):
    d = tmp_path / "fb"; shutil.copytree(fallback_dir, d)
    extra = [r for r in read_rows(full_dir / "cv_results.csv") if r["smote_ratio"] == "1.0"][:5]
    for r in extra:
        shutil.copy(full_dir / r["oof_file"], d / r["oof_file"])
    write_rows_atomic(d / "cv_results.csv", read_rows(d / "cv_results.csv") + extra)
    with pytest.raises(ResultsIntegrityError, match="unexpected candidates"):
        validate_for_selection(d, tiny_cfg(1e-9))


def test_missing_fold_record_is_refused(work):
    rows = [r for r in read_rows(work / "cv_results.csv") if not (r["candidate_id"] == "C8_k02" and r["fold"] == "4")]
    write_rows_atomic(work / "cv_results.csv", rows)
    with pytest.raises(ResultsIntegrityError, match="missing 1 candidate/fold"):
        run_selection(work, tiny_cfg())


def test_missing_whole_candidate_is_refused(work):
    rows = [r for r in read_rows(work / "cv_results.csv") if r["candidate_id"] != "C3_k07"]
    write_rows_atomic(work / "cv_results.csv", rows)
    with pytest.raises(ResultsIntegrityError, match="missing 5 candidate/fold"):
        validate_for_selection(work, tiny_cfg())


def test_unexpected_candidate_and_bad_fold_refused(work):
    rows = read_rows(work / "cv_results.csv")
    write_rows_atomic(work / "cv_results.csv", rows + [dict(rows[0], candidate_id="C1_k99"),
                                                       dict(rows[1], fold="7")])
    with pytest.raises(ResultsIntegrityError) as e:
        validate_for_selection(work, tiny_cfg())
    assert "unexpected candidates" in str(e.value) and "invalid fold numbers" in str(e.value)


def test_metadata_mismatch_refused(work):
    rows = read_rows(work / "cv_results.csv")
    rows[0]["params"] = json.dumps({"C": 99})
    write_rows_atomic(work / "cv_results.csv", rows)
    with pytest.raises(ResultsIntegrityError, match="metadata differs"):
        validate_for_selection(work, tiny_cfg())


def test_config_change_after_run_refused(full_dir):
    cfg = tiny_cfg(); cfg["smote"]["k_neighbors"] = 3
    with pytest.raises(ResultsIntegrityError, match="configuration differs"):
        validate_for_selection(full_dir, cfg)


def test_inconsistent_runtime_decision_refused(work):
    st = json.loads((work / "run_state.json").read_text())
    st["drop_ratios"] = [1.0]                                              # fallback without a deviation
    (work / "run_state.json").write_text(json.dumps(st))
    with pytest.raises(ResultsIntegrityError, match="without a deviation"):
        validate_for_selection(work, tiny_cfg())
    (work / "run_state.json").unlink()
    with pytest.raises(ResultsIntegrityError, match="run_state.json missing"):
        validate_for_selection(work, tiny_cfg())


def test_changed_fold_file_refused(work):
    f = pd.read_csv(work / "cv_folds.csv"); f.loc[[0, 1], "fold"] = f.loc[[1, 0], "fold"].to_numpy()
    f.loc[0, "fold"] = (f.loc[0, "fold"] + 1) % 5
    f.to_csv(work / "cv_folds.csv", index=False)
    with pytest.raises(ResultsIntegrityError, match="cv_folds.csv differs"):
        validate_for_selection(work, tiny_cfg())


def test_oof_archive_must_match_verified_folds(work):
    z = dict(np.load(work / "oof_predictions.npz"))
    z["C2_k01"] = z["C2_k01"].copy(); z["C2_k01"][5] += 0.01
    np.savez_compressed(work / "oof_predictions.npz", **z)
    with pytest.raises(ResultsIntegrityError, match="differs from its verified fold file"):
        validate_for_selection(work, tiny_cfg())
    z = dict(np.load(work / "oof_predictions.npz")); z.pop("C9_k00")
    np.savez_compressed(work / "oof_predictions.npz", **z)
    with pytest.raises(ResultsIntegrityError, match="OOF archive candidates differ"):
        validate_for_selection(work, tiny_cfg())


def test_oof_file_from_wrong_fold_refused(work):
    rows = read_rows(work / "cv_results.csv")
    r = next(r for r in rows if r["candidate_id"] == "C1_k00" and r["fold"] == "1")
    r["val_rows_sha256"] = next(x for x in rows if x["candidate_id"] == "C1_k00" and x["fold"] == "2")["val_rows_sha256"]
    write_rows_atomic(work / "cv_results.csv", rows)
    with pytest.raises(ResultsIntegrityError, match="validation rows do not match"):
        validate_for_selection(work, tiny_cfg())
