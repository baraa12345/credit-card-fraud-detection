"""TEST_EVALUATION_REPORT.md from the saved, hashed outputs (no new computation on test data)."""
import json
import pandas as pd
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.access import TestAccessController
from fraudexp.data import expected_hashes
from fraudexp.hashing import Manifest

cfg = load_config(DEFAULT_CONFIG); out = resolve(cfg, "output_dir")
tm = json.loads((out / "test_metrics.json").read_text()); M = tm["metrics"]
ci = json.loads((out / "bootstrap_ci.json").read_text())
CI = ci["intervals"]
pc = pd.read_csv(out / "paired_comparisons.csv")
fm = json.loads((out / "final_models.json").read_text())
sel = json.loads((out / "selected_configs.json").read_text())["selected"]
acc = [json.loads(l) for l in (out / "test_access_log.jsonl").read_text().splitlines()]
ctl = TestAccessController(out, resolve(cfg, "test_file"), expected_hashes(cfg)["test_unscaled.csv"])
fz = ctl.verify_frozen(); man = Manifest(out / "manifest.json").verify()
N = {"LR": "LR", "RF": "RF", "XGB": "XGB"}; S = {"none": "None", "class_weight": "Class weighting", "smote": "SMOTE"}
f = lambda c, k, d=3: f"[{CI[c][k]['ci95'][0]:.{d}f}, {CI[c][k]['ci95'][1]:.{d}f}]"
L = []; P = L.append
P("# Main Test Evaluation Report"); P("CS4082 Credit Card Fraud Detection · Methodology v2.1 · generated from saved outputs\n")
P(f"**Primary model (chosen by training-only CV before test access): {tm['primary_model']} — XGBoost + class weighting.** "
  f"Test AP {M['C8']['average_precision']:.4f} {f('C8','average_precision',4)}, ROC-AUC {M['C8']['roc_auc']:.4f} {f('C8','roc_auc',4)}; "
  f"at the frozen t* = {M['C8']['t_star']:.4f}: precision {M['C8']['at_t_star']['precision']:.3f}, recall {M['C8']['at_t_star']['recall']:.3f}, "
  f"F1 {M['C8']['at_t_star']['f1']:.3f}, MCC {M['C8']['at_t_star']['mcc']:.3f} "
  f"(TP {M['C8']['at_t_star']['tp']}, FP {M['C8']['at_t_star']['fp']}, FN {M['C8']['at_t_star']['fn']}, TN {M['C8']['at_t_star']['tn']:,}).\n")
P(f"Test set: {tm['test_rows']:,} rows, {tm['test_frauds']} frauds (prevalence {tm['prevalence']:.5f}). All intervals: {ci['method']} (95%).\n")
P("## 1. Ranking metrics")
P("| ID | Classifier | Strategy | CV AP (mean) | Test AP [95% CI] | Test ROC-AUC [95% CI] |"); P("|---|---|---|---|---|---|")
for c in sorted(M):
    P(f"| {c}{' **(primary)**' if M[c]['is_primary'] else ''} | {N[M[c]['classifier']]} | {S[M[c]['strategy']]} | {sel[c]['cv_mean_ap']:.4f} | "
      f"{M[c]['average_precision']:.4f} {f(c,'average_precision',4)} | {M[c]['roc_auc']:.4f} {f(c,'roc_auc',4)} |")
P("\n## 2. Threshold metrics at the frozen OOF threshold t*")
P("| ID | t* | Precision [CI] | Recall [CI] | F1 [CI] | MCC [CI] | TP | FP | FN | TN |"); P("|---|---|---|---|---|---|---|---|---|---|")
for c in sorted(M):
    m = M[c]["at_t_star"]
    P(f"| {c} | {M[c]['t_star']:.6f} | {m['precision']:.3f} {f(c,'precision@t_star')} | {m['recall']:.3f} {f(c,'recall@t_star')} | "
      f"{m['f1']:.3f} {f(c,'f1@t_star')} | {m['mcc']:.3f} {f(c,'mcc@t_star')} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']:,} |")
P("\n## 3. Reference threshold 0.5 (comparison only)")
P("| ID | Precision [CI] | Recall [CI] | F1 [CI] | MCC [CI] | TP | FP | FN |"); P("|---|---|---|---|---|---|---|---|")
for c in sorted(M):
    m = M[c]["at_0.5"]
    P(f"| {c} | {m['precision']:.3f} {f(c,'precision@0.5')} | {m['recall']:.3f} {f(c,'recall@0.5')} | {m['f1']:.3f} {f(c,'f1@0.5')} | "
      f"{m['mcc']:.3f} {f(c,'mcc@0.5')} | {m['tp']} | {m['fp']} | {m['fn']} |")
P("\n## 4. The 18 pre-specified paired comparisons (AP difference B − A, same bootstrap resamples)")
P(f"Bonferroni level 1 − 0.05/18 = {pc.adj_level.iloc[0]:.4%}. 'Distinguishable' = adjusted interval excludes 0.\n")
P("| RQ | Comparison | A | B | ΔAP (B−A) | 95% CI | Bonferroni CI | Distinguishable |"); P("|---|---|---|---|---|---|---|---|")
for _, r in pc.iterrows():
    P(f"| {r.rq} | {r.label.replace(' | ', '; ')} | {r.A} | {r.B} | {r.diff_B_minus_A:+.4f} | [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | "
      f"[{r.ciadj_low:+.4f}, {r.ciadj_high:+.4f}] | {'**yes**' if r.distinguishable_bonferroni else 'no'} |")
P(f"\nDistinguishable: RQ1 {int(pc[pc.rq=='RQ1'].distinguishable_bonferroni.sum())}/9, RQ2 {int(pc[pc.rq=='RQ2'].distinguishable_bonferroni.sum())}/9.\n")
P("## 5. Descriptive test ranking (changes no decision)")
P("By test AP: " + " > ".join(f"{c} ({M[c]['average_precision']:.4f})" for c in tm["descriptive_test_ranking_by_ap"]) + ".")
P(open(out / "_report_notes.md").read())
old_pc = pd.read_csv(out / "archive/bootstrap_2000/paired_comparisons.csv")
old_ci = json.loads((out / "archive/bootstrap_2000/bootstrap_ci.json").read_text())
P("## 8. Statistical revision: 2,000 → 50,000 bootstrap resamples (approved 5 Dec 2026)")
P(f"At the Bonferroni level ({pc.adj_level.iloc[0]:.4%}) each tail holds {(1 - pc.adj_level.iloc[0]) / 2:.4%} of the resamples: "
  f"about 2.8 observations with 2,000 resamples, too few to estimate the adjusted quantiles reliably. The analysis was "
  f"recomputed with {ci['n_resamples']:,} resamples (about {ci['tail_observations_at_bonferroni_level']} per tail).")
P("- **What did not change:** the models, predictions, thresholds, point estimates and selection decisions.")
P("- **Source:** the saved full-precision `test_predictions.csv`. The test file was not opened.")
P(f"- **Resampling:** the same rule (frauds and legitimate rows resampled separately) and the same stream (`default_rng({ci['seed']})`). "
  f"The first 2,000 resamples are therefore the original ones: their index SHA-256 equals the original `{old_ci['resample_indices_sha256'][:16]}…`, and "
  f"the recomputed metrics on them differ from the archived values by at most {ci['verification']['max_abs_diff_vs_original_2000_samples']:.1e}.")
P(f"- **Fingerprint:** SHA-256 of all {ci['n_resamples']:,} resample index arrays: `{ci['resample_indices_sha256']}`.")
P(f"- **Computation check:** the count-weighted computation agreed with scikit-learn on spot-checked resamples within {ci['verification']['max_abs_diff_vs_sklearn']:.1e}.")
P("- **Archive:** the original 2,000-resample files are in `archive/bootstrap_2000/`. The access controller replaced them through a logged, hash-tracked supersede step; the test set was not accessed.\n")
P("| Comparison | Bonferroni CI, 2,000 | Bonferroni CI, 50,000 | Monte Carlo check* | Distinguishable 2,000 → 50,000 |")
P("|---|---|---|---|---|")
for (_, o), (_, n) in zip(old_pc.iterrows(), pc.iterrows()):
    assert o.label == n.label
    P(f"| {n.label.replace(' | ', '; ')} | [{o.ciadj_low:+.4f}, {o.ciadj_high:+.4f}] | [{n.ciadj_low:+.4f}, {n.ciadj_high:+.4f}] | "
      f"{n.mc_halves_max_bound_diff:.4f} | {'yes' if o.distinguishable_bonferroni else 'no'} → {'**yes**' if n.distinguishable_bonferroni else 'no'} |")
P("\n*Monte Carlo check: the largest difference between the adjusted bounds computed separately on the first and second halves of the resamples (25,000 each).\n")
P(open(out / "_c2_note.md").read())
P("## Final models (refitted on all 226,980 training rows)")
P("| ID | Candidate | Fit time (s) | SMOTE synthetic rows (actual) | SHA-256 |"); P("|---|---|---|---|---|")
for c in sorted(fm):
    P(f"| {c} | {sel[c]['candidate_id']} | {fm[c]['fit_seconds']} | {fm[c].get('synthetic_count_actual', '—')} | `{fm[c]['sha256'][:16]}…` |")
P("\n## Access and integrity record")
for e in acc:
    P(f"- {e['time']} — {e['action']} `{e['purpose']}` in stage {e['stage']}: **{e['outcome']}** {e['reason']}")
P(f"- Controller stage now: **{ctl.stage}**. Frozen artifacts re-verified after evaluation: "
  f"{sum(v == 'ok' for v in fz.values())}/{len(fz)} unchanged. Manifest ({len(Manifest(out / 'manifest.json').entries)} entries) verification: "
  f"{'all match' if not man else man}.")
P(f"- Bootstrap resample-index fingerprint: `{ci['resample_indices_sha256']}`.")
(out / "TEST_EVALUATION_REPORT.md").write_text("\n".join(L) + "\n"); print("written")
