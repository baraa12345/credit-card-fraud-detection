"""RQ3 figures, report section, manifest and controller finish('rq3'). Reads saved RQ3 outputs only."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.data import expected_hashes
from fraudexp.access import TestAccessController
from fraudexp.hashing import Manifest
from fraudexp.logs import ExperimentLogger
from fraudexp.rq3 import CONTAMINATED_LABEL

cfg = load_config(DEFAULT_CONFIG); out = resolve(cfg, "output_dir")
ctl = TestAccessController(out, resolve(cfg, "test_file"), expected_hashes(cfg)["test_unscaled.csv"])
R = out / "reports" / "rq3"
res = pd.read_csv(R / "rq3_results.csv"); boot = json.loads((R / "rq3_bootstrap_ci.json").read_text())
integ = [json.loads(l) for l in (R / "rq3_integrity_log.jsonl").read_text().splitlines()]
meta = json.loads((R / "rq3_run_metadata.json").read_text())
NAMES = {"C3": "Logistic Regression + SMOTE (C3)", "C6": "Random Forest + SMOTE (C6)", "C9": "XGBoost + SMOTE (C9)"}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
(R / "figures").mkdir(exist_ok=True)

# Fig 1: delta AP per seed with paired 95% CI
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for ax, c in zip(axes, ["C3", "C6", "C9"]):
    d = res[res.config == c]
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.errorbar(d.seed, d.delta_ap, yerr=[d.delta_ap - d.delta_ap_ci95_low, d.delta_ap_ci95_high - d.delta_ap],
                fmt="o", color=INK, ecolor=MUTED, elinewidth=1.4, capsize=3, ms=5)
    sm = boot["seed_mean"][c]
    ax.axhline(sm["mean_delta_ap"], color=ORANGE, lw=1.4, ls="--")
    ax.text(41.65, sm["mean_delta_ap"] + 0.012, f"5-seed mean {sm['mean_delta_ap']:+.3f}", color=ORANGE, va="bottom", fontsize=7.5)
    ax.set_title(NAMES[c], fontsize=8.5, color=INK); ax.set_xticks([42, 43, 44, 45, 46]); ax.set_xlabel("SMOTE seed")
    ax.set_xlim(41.5, 46.5); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
axes[0].set_ylabel("ΔAP = AP(Arm L) − AP(Arm A)")
fig.suptitle("RQ3: change in test PR-AUC from the contaminated SMOTE procedure (paired bootstrap 95% CI, 50,000 resamples)\n"
             "Arm L is a contaminated procedure – not a valid performance estimate", fontsize=8.8, color=INK)
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(R / "figures" / f"rq3_delta_ap.{e}", dpi=200)
plt.close(fig)

# Fig 2: AP of both arms per seed (paired)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for ax, c in zip(axes, ["C3", "C6", "C9"]):
    d = res[res.config == c]
    for _, r in d.iterrows():
        ax.plot([0, 1], [r.ap_A, r.ap_L], color="#c8c8c8", lw=1, zorder=1)
    ax.scatter(np.zeros(len(d)), d.ap_A, color=BLUE, s=22, zorder=2, label="Arm A (valid SMOTE)")
    ax.scatter(np.ones(len(d)), d.ap_L, color=ORANGE, s=22, zorder=2, label="Arm L (contaminated)")
    ax.set_xticks([0, 1], ["Arm A\nvalid", "Arm L\ncontaminated"]); ax.set_xlim(-0.4, 1.4)
    ax.set_title(NAMES[c], fontsize=8.5, color=INK); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
axes[0].set_ylabel("Test AP (PR-AUC), 5 seeds"); axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle("RQ3: test AP of both arms on the identical locked test set (56,746 rows, 95 frauds); lines join the same seed",
             fontsize=8.8, color=INK)
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(R / "figures" / f"rq3_ap_by_arm.{e}", dpi=200)
plt.close(fig)

# Fig 3: PR curves, seed 42, both arms
pr = pd.read_csv(R / "rq3_test_predictions.csv", float_precision="round_trip"); y = pr.Class.to_numpy()
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for ax, c in zip(axes, ["C3", "C6", "C9"]):
    for a, col, lab in (("A", BLUE, "Arm A (valid)"), ("L", ORANGE, "Arm L (contaminated)")):
        p_, r_, _ = precision_recall_curve(y, pr[f"p_{c}_s42_{a}"])
        ap = res[(res.config == c) & (res.seed == 42)][f"ap_{a}"].iloc[0]
        ax.step(r_, p_, where="post", color=col, lw=1.5, label=f"{lab}, AP {ap:.3f}")
    ax.set_title(NAMES[c] + ", seed 42", fontsize=8.5, color=INK); ax.set_xlabel("Recall"); ax.set_ylim(0, 1.02)
    ax.grid(color="#e6e6e6", lw=0.6); ax.legend(fontsize=7, frameon=False, loc="lower left")
axes[0].set_ylabel("Precision")
fig.suptitle("RQ3: precision–recall curves, seed 42 (Arm L: contaminated procedure – not a valid performance estimate)",
             fontsize=8.8, color=INK)
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(R / "figures" / f"rq3_pr_curves_seed42.{e}", dpi=200)
plt.close(fig)

# Report section
L = []; P = L.append
P("# RQ3 — Controlled SMOTE Contamination Demonstration (Methodology v2.1, Section 9)\n")
P(f"> Every Arm L number below is a **{CONTAMINATED_LABEL}**. No RQ3 result was used for model selection, tuning or threshold choice. "
  "The nine main models, their settings and their thresholds are unchanged.\n")
P("**RQ3:** When the SMOTE procedure is deliberately contaminated by including the held-out test-set fraud cases in its minority seed "
  "pool, with every other setting fixed, in which direction and by how much does PR-AUC on the identical real held-out test set differ "
  "from that of the valid SMOTE procedure?\n")
P("## Design as executed")
P("- **Configurations:** C3, C6 and C9 (frozen settings and ratio r = 0.1). **SMOTE seeds:** 42–46. **Classifier random_state:** 42 in both arms.")
P(f"- **N** = {int(res.N.iloc[0]):,} synthetic frauds per arm, read from the logged final Arm A SMOTE fits of the main experiment. Both arms used an explicit "
  "SMOTE dictionary target (`{1: n_minority + N}`), so the counts are exactly equal.")
P("- **Arm A pool:** the 378 training frauds. **Arm L pool:** the same 378 training frauds plus the 95 test frauds, scaled with the scaler fitted on training data only. The "
  "56,651 legitimate test rows were never used.")
P("- **Training rows:** both arms trained on the same 226,980 real rows plus N synthetic rows, i.e. 249,262 rows and 22,660 frauds. The 95 test frauds were never training rows.")
P("- **Evaluation:** both arms were scored on the identical locked test set (56,746 rows, 95 frauds). Threshold metrics use the frozen t* of Arm A's configuration.")
P(f"- **Uncertainty:** {boot['method']}. Resample-index SHA-256 `{boot['resample_indices_sha256'][:16]}…`, identical to the main analysis. "
  "Methodology §9.3 specified 2,000 resamples; the approved 50,000-resample stream contains those 2,000 as its first resamples, and the 2,000-resample intervals are also given in `rq3_results.csv`.\n")
P("## Integrity validation (all assertions passed before every fit)")
built = [e for e in integ if e["event"] == "arms_built_and_verified"]
P(f"- **Assertions:** {len(built)} of 15 arm pairs built and verified. Each arm has 249,262 rows and 22,660 frauds, every synthetic row is labelled 1, the real rows are identical across arms, "
  "and no test fraud appears as a training row.")
s42 = {e["config"]: e.get("armA_s42_identical_to_main_final_smote") for e in built if e["seed"] == 42}
dv = {e["run"]: e["max_abs_diff"] for e in integ if e["event"] == "armA_s42_vs_main"}
P(f"- **Seed-42 check:** the Arm A synthetic rows at seed 42 are identical to the main final model's SMOTE rows: {s42}. Arm A's seed-42 test predictions "
  f"match the main experiment's predictions with maximum absolute difference {dv}. So Arm A at seed 42 *is* the main-experiment model.")
P("- **Distinct synthetic sets:** each arm's synthetic set has its own SHA-256 in `rq3_integrity_log.jsonl`. The Arm A and Arm L sets differ for every run.\n")
P("## Results: ΔAP = AP(Arm L) − AP(Arm A)")
P("| Config | Seed | AP Arm A | AP Arm L † | ΔAP | 95% CI (50,000) | 95% CI (first 2,000) | Share of resamples L > A |")
P("|---|---|---|---|---|---|---|---|")
for _, r in res.iterrows():
    P(f"| {r.config} | {r.seed} | {r.ap_A:.4f} | {r.ap_L:.4f} | {r.delta_ap:+.4f} | [{r.delta_ap_ci95_low:+.4f}, {r.delta_ap_ci95_high:+.4f}] | "
      f"[{r.delta_ap_ci95_2000_low:+.4f}, {r.delta_ap_ci95_2000_high:+.4f}] | {r.share_resamples_L_gt_A_ap:.3f} |")
P("\n† contaminated procedure – not a valid performance estimate.\n")
P("| Config | Mean ΔAP over 5 seeds | Range of ΔAP | Supplementary 95% CI of seed-mean ΔAP | Arm A AP range over seeds | Seeds whose CI excludes 0 |")
P("|---|---|---|---|---|---|")
for c in ["C3", "C6", "C9"]:
    s = boot["seed_mean"][c]; d = res[res.config == c]
    excl = int(((d.delta_ap_ci95_low > 0) | (d.delta_ap_ci95_high < 0)).sum())
    P(f"| {c} | {s['mean_delta_ap']:+.4f} | [{s['min_delta_ap']:+.4f}, {s['max_delta_ap']:+.4f}] | "
      f"[{s['seed_mean_delta_ap_ci95'][0]:+.4f}, {s['seed_mean_delta_ap_ci95'][1]:+.4f}] | "
      f"[{s['arm_A_ap_range_across_seeds'][0]:.4f}, {s['arm_A_ap_range_across_seeds'][1]:.4f}] | {excl}/5 |")
P("\n## Secondary differences (Arm L − Arm A; threshold metrics at Arm A's frozen t*)")
P("| Config | Seed | ΔROC-AUC [95% CI] | ΔPrecision [CI] | ΔRecall [CI] | ΔMCC [CI] | TP/FP/FN A → L |"); P("|---|---|---|---|---|---|---|")
for _, r in res.iterrows():
    f = lambda m, d=4: f"{r[f'delta_{m}']:+.{d}f} [{r[f'delta_{m}_ci95_low']:+.{d}f}, {r[f'delta_{m}_ci95_high']:+.{d}f}]"
    P(f"| {r.config} | {r.seed} | {f('roc_auc')} | {f('precision', 3)} | {f('recall', 3)} | {f('mcc', 3)} | "
      f"{r.tp_A}/{r.fp_A}/{r.fn_A} → {r.tp_L}/{r.fp_L}/{r.fn_L} |")
P(open(R / "_rq3_interpretation.md").read() if (R / "_rq3_interpretation.md").exists() else "")
(R / "RQ3_REPORT.md").write_text("\n".join(L) + "\n")

outputs = sorted(str(p.relative_to(out)) for p in R.rglob("*") if p.is_file() and not p.name.startswith("_"))
outputs = [o for o in outputs if not o.endswith(".tmp")]
man = Manifest(out / "manifest.json")
for o in outputs:
    man.add(out / o, "RQ3 output")
print(len(outputs), "RQ3 outputs hashed")
import sys
if "--finish" in sys.argv:
    ctl.finish("rq3", outputs)
    ExperimentLogger(out / "experiment_log.jsonl").log("rq3_complete", stage=ctl.stage, outputs=len(outputs))
    print("stage:", ctl.stage)
