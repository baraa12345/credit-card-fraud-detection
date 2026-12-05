"""Training-only model selection (Methodology §6) and threshold freezing (§7).
Inputs: cv_results.csv and oof_predictions.npz. Nothing here can read the test file."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from .thresholds import select_threshold, threshold_metrics, ranking_metrics
from .config import config_hash
from .grids import enumerate_candidates
from .results import ResultsIntegrityError, validate_complete_grid, validate_oof_archive

EPS = 1e-12


def summarise_candidates(cv: pd.DataFrame, n_splits: int) -> pd.DataFrame:
    keys = cv[["candidate_id", "fold"]]
    if keys.duplicated().any():
        raise ResultsIntegrityError(f"duplicate candidate/fold records: "
                                    f"{keys[keys.duplicated(keep=False)].values.tolist()[:10]}")
    g = cv.groupby("candidate_id")
    s = g.agg(config_id=("config_id", "first"), classifier=("classifier", "first"), strategy=("strategy", "first"),
              order=("order", "first"), params=("params", "first"), smote_ratio=("smote_ratio", "first"),
              n_folds=("fold", "nunique"), n_records=("fold", "size"), mean_ap=("average_precision", "mean"),
              sd_ap=("average_precision", "std"), mean_roc_auc=("roc_auc", "mean"),
              total_fit_seconds=("fit_seconds", "sum")).reset_index()
    incomplete = s[(s.n_folds != n_splits) | (s.n_records != n_splits)]
    if len(incomplete):
        raise RuntimeError(f"incomplete candidates (not all folds done): {incomplete.candidate_id.tolist()}")
    return s


def select_per_config(summary: pd.DataFrame, tol: float) -> dict:
    sel = {}
    for cid, grp in summary.groupby("config_id"):
        best = grp.mean_ap.max()
        tied = grp[grp.mean_ap >= best - tol - EPS].sort_values("order")
        win = tied.iloc[0]
        top = grp.sort_values(["mean_ap", "order"], ascending=[False, True]).iloc[0]
        sel[cid] = {"candidate_id": win.candidate_id, "classifier": win.classifier, "strategy": win.strategy,
                    "params": json.loads(win.params),
                    "smote_ratio": None if pd.isna(win.smote_ratio) or win.smote_ratio == "" else float(win.smote_ratio),
                    "cv_mean_ap": float(win.mean_ap), "cv_sd_ap": float(win.sd_ap),
                    "cv_mean_roc_auc": float(win.mean_roc_auc),
                    "tie_break_used": bool(win.candidate_id != top.candidate_id),
                    "highest_mean_candidate": top.candidate_id, "candidates_within_tolerance": tied.candidate_id.tolist()}
    return sel


def select_primary(selected: dict, cfg: dict) -> dict:
    s_ord = cfg["selection"]["primary_strategy_order"]
    c_ord = cfg["selection"]["primary_classifier_order"]
    tol = cfg["selection"]["tie_tolerance"]
    best = max(v["cv_mean_ap"] for v in selected.values())
    tied = [cid for cid, v in selected.items() if v["cv_mean_ap"] >= best - tol - EPS]
    tied.sort(key=lambda cid: (s_ord.index(selected[cid]["strategy"]), c_ord.index(selected[cid]["classifier"])))
    top = max(selected, key=lambda c: selected[c]["cv_mean_ap"])
    return {"config_id": tied[0], "cv_mean_ap": selected[tied[0]]["cv_mean_ap"], "tied_configs": tied,
            "tie_break_used": tied[0] != top, "rule": "highest mean CV AP; ties within 0.001 -> strategy order "
            "none, class_weight, smote, then classifier order LR, RF, XGB"}


def expected_plan(out: Path, cfg: dict):
    """Expected candidates from the frozen config and the recorded runtime decision (run_state.json)."""
    st_path = Path(out) / "run_state.json"
    if not st_path.exists():
        raise ResultsIntegrityError("run_state.json missing; cannot establish the expected grid")
    st = json.loads(st_path.read_text())
    if st.get("config_hash") != config_hash(cfg):
        raise ResultsIntegrityError("configuration differs from the one the CV run was made with")
    drop = list(st.get("drop_ratios", []))
    if drop not in ([], [1.0]):
        raise ResultsIntegrityError(f"unrecognised runtime decision drop_ratios={drop}")
    if drop and not st.get("deviations"):
        raise ResultsIntegrityError("SMOTE fallback recorded without a deviation entry")
    if not drop and st.get("deviations"):
        raise ResultsIntegrityError("deviation recorded but no fallback in drop_ratios")
    cands = enumerate_candidates(cfg, tuple(drop))
    n_expected = 48 if drop else 60
    if len(cands) != n_expected:
        raise ResultsIntegrityError(f"expected {n_expected} candidates, plan gives {len(cands)}")
    return cands, st


def validate_for_selection(out: Path, cfg: dict) -> tuple:
    """All integrity checks that must pass before any selection statistic is computed."""
    from .cv_runner import folds_fingerprint
    out = Path(out)
    cands, st = expected_plan(out, cfg)
    folds = pd.read_csv(out / "cv_folds.csv")
    if folds_fingerprint(folds) != st["folds_sha256"]:
        raise ResultsIntegrityError("cv_folds.csv differs from the fold assignment recorded in run_state.json")
    cv = validate_complete_grid(out, cfg, cands, folds)
    oof = validate_oof_archive(out, cv, folds, cfg)
    report = {"plan": "fallback (r = 1.0 dropped)" if st["drop_ratios"] else "full", "candidates": len(cands),
              "records": len(cv), "unique_candidate_folds": int(cv[["candidate_id", "fold"]].drop_duplicates().shape[0])}
    return cv, oof, report


def run_selection(out_dir: str | Path, cfg: dict, logger=None) -> dict:
    out = Path(out_dir)
    for f in ("selected_configs.json", "thresholds.json"):
        if (out / f).exists():
            raise FileExistsError(f"{f} already exists; selection is done once and frozen")
    try:
        cv, oof, check = validate_for_selection(out, cfg)
    except ResultsIntegrityError as e:
        if logger:
            logger.log("selection_refused", reason=str(e)[:2000])
        raise
    if logger:
        logger.log("selection_inputs_verified", **check)
    summary = summarise_candidates(cv, cfg["cv"]["n_splits"])
    summary.to_csv(out / "candidate_summary.csv", index=False)
    selected = select_per_config(summary, cfg["selection"]["tie_tolerance"])
    primary = select_primary(selected, cfg)
    y = oof["y"]
    thresholds = {}
    for cid, v in selected.items():
        p = oof[v["candidate_id"]]
        t = select_threshold(y, p)
        thresholds[cid] = {**t, "oof_metrics_at_t": threshold_metrics(y, p, t["threshold"]),
                           "oof_metrics_at_0.5": threshold_metrics(y, p, cfg["threshold"]["reference_threshold"]),
                           "oof_ranking": ranking_metrics(y, p), "candidate_id": v["candidate_id"]}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "selected_configs.json").write_text(json.dumps(
        {"created": stamp, "source": "training cross-validation only", "input_validation": check, "selected": selected,
         "primary_model": primary}, indent=1))
    (out / "thresholds.json").write_text(json.dumps(
        {"created": stamp, "source": "out-of-fold training predictions only", "rule": "max OOF F1; ties -> higher",
         "thresholds": thresholds}, indent=1))
    if logger:
        logger.log("selection_frozen", primary=primary["config_id"],
                   selected={k: v["candidate_id"] for k, v in selected.items()},
                   thresholds={k: v["threshold"] for k, v in thresholds.items()})
    return {"selected": selected, "primary": primary, "thresholds": thresholds, "validation": check}
