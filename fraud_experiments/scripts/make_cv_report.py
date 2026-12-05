"""Build CV_RESULTS_REPORT.md from the saved training-only outputs (no computation of new results,
no test data). Every number is read from cv_results.csv / candidate_summary.csv / selected_configs.json /
thresholds.json / run_state.json / experiment_log.jsonl."""
import json, sys
from pathlib import Path
import pandas as pd
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG

cfg = load_config(DEFAULT_CONFIG)
out = resolve(cfg, "output_dir")
cv = pd.read_csv(out / "cv_results.csv")
summ = pd.read_csv(out / "candidate_summary.csv")
sel = json.loads((out / "selected_configs.json").read_text())
thr = json.loads((out / "thresholds.json").read_text())["thresholds"]
st = json.loads((out / "run_state.json").read_text())
log = [json.loads(l) for l in (out / "experiment_log.jsonl").read_text().splitlines()]
names = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost"}
strat = {"none": "None", "class_weight": "Class weighting", "smote": "SMOTE"}
L = []
P = lambda s="": L.append(s)
prim = sel["primary_model"]
ps = sel["selected"][prim["config_id"]]
P("# Cross-Validation Results (training data only)")
P("CS4082 Credit Card Fraud Detection · Methodology v2.1 · generated from saved outputs\n")
P("**Scope:** 5-fold stratified cross-validation on the 226,980 training rows (378 frauds). "
  "The test set was not loaded. No test evaluation and no RQ3 run were performed.\n")
P(f"## Primary model (selected by training-only CV)\n**{prim['config_id']} — {names[ps['classifier']]} + "
  f"{strat[ps['strategy']]}**, candidate `{ps['candidate_id']}`, settings `{json.dumps(ps['params'])}`"
  + (f", SMOTE r = {ps['smote_ratio']}" if ps['smote_ratio'] is not None else "")
  + f". Mean CV AP = {ps['cv_mean_ap']:.4f} (SD {ps['cv_sd_ap']:.4f}). "
  f"Configurations within 0.001 of the best: {', '.join(prim['tied_configs'])}; tie-break used: {prim['tie_break_used']}.\n")
P("## Selected candidate per configuration")
P("| ID | Classifier | Strategy | Selected | Settings | CV AP mean ± SD | Fold APs | CV ROC-AUC | Tie-break |")
P("|---|---|---|---|---|---|---|---|---|")
for cid in sorted(sel["selected"]):
    v = sel["selected"][cid]
    folds = cv[cv.candidate_id == v["candidate_id"]].sort_values("fold").average_precision
    sett = json.dumps(v["params"]) + (f", r={v['smote_ratio']}" if v["smote_ratio"] is not None else "")
    P(f"| {cid} | {names[v['classifier']]} | {strat[v['strategy']]} | `{v['candidate_id']}` | {sett} | "
      f"{v['cv_mean_ap']:.4f} ± {v['cv_sd_ap']:.4f} | {', '.join(f'{a:.3f}' for a in folds)} | "
      f"{v['cv_mean_roc_auc']:.4f} | {'yes' if v['tie_break_used'] else 'no'} |")
P("\nCV results are descriptive (fold scores share training data and are not independent); no significance test is applied to them.\n")
P("## Frozen thresholds (maximum OOF F1; ties to the higher threshold)")
P("| ID | t* | OOF precision | OOF recall | OOF F1 | OOF MCC | TP | FP | FN | OOF AP | At 0.5: precision / recall / F1 |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for cid in sorted(thr):
    t = thr[cid]; m = t["oof_metrics_at_t"]; h = t["oof_metrics_at_0.5"]
    P(f"| {cid} | {t['threshold']:.6f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['mcc']:.4f} | "
      f"{m['tp']} | {m['fp']} | {m['fn']} | {t['oof_ranking']['average_precision']:.4f} | "
      f"{h['precision']:.3f} / {h['recall']:.3f} / {h['f1']:.3f} |")
P("\nOOF AP is computed on the pooled out-of-fold vector, so it can differ slightly from the mean of the five fold APs.\n")
P("## All 60 candidates")
P("| Candidate | Config | Settings | SMOTE r | Mean AP | SD AP | Mean ROC-AUC | Total fit time (s) |")
P("|---|---|---|---|---|---|---|---|")
for _, r in summ.sort_values(["config_id", "order"]).iterrows():
    rr = "" if pd.isna(r.smote_ratio) else r.smote_ratio
    P(f"| {r.candidate_id} | {r.config_id} | {r.params} | {rr} | {r.mean_ap:.4f} | {r.sd_ap:.4f} | "
      f"{r.mean_roc_auc:.4f} | {r.total_fit_seconds:.1f} |")
P("\n## Execution record")
rp = st["runtime_projection"]
P(f"- Started {st['started']}; resumes: {st['resumed']}.")
P(f"- Runtime probe (fold 0, most flexible non-SMOTE candidate): LR {rp['probe_seconds']['LR']} s, RF "
  f"{rp['probe_seconds']['RF']} s, XGB {rp['probe_seconds']['XGB']} s → projected {rp['projected_hours']} h "
  f"(limit {rp['limit_hours']} h).")
P(f"- SMOTE fallback applied: {'YES ' + json.dumps(st['deviations']) if st['drop_ratios'] else 'no'}.")
P(f"- Total fit time across 300 fits: {cv.fit_seconds.sum() / 3600:.2f} h; by classifier: "
  + ", ".join(f"{k} {v / 3600:.2f} h" for k, v in cv.groupby('classifier').fit_seconds.sum().items()))
inv = [e for e in log if e["event"] == "record_invalidated"]
P(f"- Records invalidated and refitted: {len(inv)}.")
P(f"- Selection input validation: {json.dumps(sel['input_validation'])}.")
spw = cv[cv.config_id == "C8"].groupby("fold").scale_pos_weight.first()
P(f"- XGBoost fold weights (C8): " + ", ".join(f"fold {k}: {v:.2f}" for k, v in spw.items()))
syn = cv[cv.strategy == "smote"].groupby(["smote_ratio", "fold"]).synthetic_count.first().unstack()
P("- SMOTE synthetic rows per fold: " + "; ".join(f"r={r}: " + ", ".join(str(int(x)) for x in row) for r, row in syn.iterrows()))
(out / "CV_RESULTS_REPORT.md").write_text("\n".join(L) + "\n")
print("written", out / "CV_RESULTS_REPORT.md")
