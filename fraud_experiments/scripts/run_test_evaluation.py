"""Main test evaluation (Methodology v2.1 §8), run ONCE through the access controller (purpose 'main').
Nothing here changes a model, setting, or threshold."""
import json, sys, time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.data import EXPECTED_FEATURES, expected_hashes
from fraudexp.access import TestAccessController
from fraudexp.evaluation import point_metrics, bootstrap, percentile_ci, paired_comparisons, METRIC_KEYS
from fraudexp.hashing import Manifest, sha256_file
from fraudexp.logs import ExperimentLogger

cfg = load_config(DEFAULT_CONFIG)
out = resolve(cfg, "output_dir")
log = ExperimentLogger(out / "experiment_log.jsonl")
ctl = TestAccessController(out, resolve(cfg, "test_file"), expected_hashes(cfg)["test_unscaled.csv"])
if ctl.stage != "FROZEN":
    sys.exit(f"Refused: controller stage is {ctl.stage}, main evaluation needs FROZEN")
pre = ctl.verify_frozen()
if set(pre.values()) != {"ok"}:
    sys.exit(f"Refused: frozen artifacts changed: {pre}")
sel = json.loads((out / "selected_configs.json").read_text())
thr = {c: v["threshold"] for c, v in json.loads((out / "thresholds.json").read_text())["thresholds"].items()}
primary = sel["primary_model"]["config_id"]
models = {c: joblib.load(out / f"models/final_{c}.joblib") for c in sorted(sel["selected"])}

# ---- the single main access ----
test = ctl.open_test("main")                          # checks stage, frozen hashes, test SHA-256; logs
log.log("test_opened", purpose="main", rows=len(test), test_sha256=ctl.expected)
d = cfg["data"]
assert list(test.columns) == [d["id_column"]] + EXPECTED_FEATURES + [d["target"]], "test columns differ"
assert len(test) == 56746 and int(test.Class.sum()) == 95, "test size/frauds differ from Phase 3"
assert not test.isna().any().any()
train_ids = pd.read_csv(out / "cv_folds.csv").row_id.to_numpy()
assert len(np.intersect1d(train_ids, test.row_id.to_numpy())) == 0, "train/test overlap"
X, y = test[EXPECTED_FEATURES].astype(float), test.Class.to_numpy().astype(int)

preds = {c: m.predict_proba(X)[:, 1] for c, m in models.items()}
pred_df = pd.DataFrame({"row_id": test.row_id.to_numpy(), "Class": y, **{f"p_{c}": p for c, p in preds.items()}})
pred_df.to_csv(out / "test_predictions.csv", index=False, float_format="%.17g")
log.log("test_predictions_saved", sha256=sha256_file(out / "test_predictions.csv"))

# ---- point metrics ----
names = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost"}
metrics = {}
for c, p in preds.items():
    v = sel["selected"][c]
    metrics[c] = {"classifier": v["classifier"], "strategy": v["strategy"], "candidate_id": v["candidate_id"],
                  "t_star": thr[c], "is_primary": c == primary, **point_metrics(y, p, thr[c])}

# ---- bootstrap (shared resamples for all nine -> paired) ----
t0 = time.time()
samples, fp = bootstrap(y, preds, thr, n_resamples=2000, seed=42,
                        progress=lambda b: print(f"bootstrap {b}/2000 ({time.time() - t0:.0f}s)", flush=True))
log.log("bootstrap_done", n_resamples=2000, seed=42, indices_fingerprint=fp, seconds=round(time.time() - t0, 1))
ci = {"method": "stratified bootstrap (frauds and legitimate resampled separately), 2,000 resamples, "
                "numpy default_rng(42), percentile intervals", "n_resamples": 2000, "seed": 42,
      "resample_indices_sha256": fp, "level": 0.95, "intervals": {}}
for c in preds:
    ci["intervals"][c] = {k: {"ci95": percentile_ci(samples[c][k]), "boot_mean": float(samples[c][k].mean())}
                          for k in METRIC_KEYS}
np.savez_compressed(out / "bootstrap_samples.npz",
                    **{f"{c}__{k.replace('@', '_at_')}": samples[c][k] for c in preds for k in METRIC_KEYS})

# ---- 18 paired comparisons ----
rows = paired_comparisons(cfg, {c: metrics[c]["average_precision"] for c in preds},
                          {c: samples[c]["average_precision"] for c in preds})
pc = pd.DataFrame(rows)
pc.to_csv(out / "paired_comparisons.csv", index=False)

ranking = sorted(preds, key=lambda c: -metrics[c]["average_precision"])
test_metrics = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "test_rows": len(y), "test_frauds": int(y.sum()),
                "prevalence": float(y.mean()), "primary_model": primary,
                "note": "Primary model chosen by training-only CV before test access; the test ranking below is "
                        "descriptive and changes no decision.",
                "descriptive_test_ranking_by_ap": ranking, "metrics": metrics}
(out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=1))
(out / "bootstrap_ci.json").write_text(json.dumps(ci, indent=1))

# ---- figures (small multiples by classifier; strategy = fixed colour order) ----
figdir = out / "figures"; figdir.mkdir(exist_ok=True)
COL = {"none": "#257de0", "class_weight": "#f47230", "smote": "#00b894"}
LAB = {"none": "No resampling", "class_weight": "Class weighting", "smote": "SMOTE"}
grid = {(v["classifier"], v["strategy"]): c for c, v in cfg["configurations"].items()}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False})


def panels(kind):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True)
    for ax, clf in zip(axes, ["LR", "RF", "XGB"]):
        for s in ["none", "class_weight", "smote"]:
            c = grid[(clf, s)]
            if kind == "pr":
                pr, rc, _ = precision_recall_curve(y, preds[c])
                ax.step(rc, pr, where="post", color=COL[s], lw=1.6,
                        label=f"{LAB[s]} ({c}), AP {metrics[c]['average_precision']:.3f}")
                m = metrics[c]["at_t_star"]
                ax.plot(m["recall"], m["precision"], "o", ms=5, color=COL[s], mec="white", mew=1)
            else:
                fpr, tpr, _ = roc_curve(y, preds[c])
                ax.plot(fpr, tpr, color=COL[s], lw=1.6,
                        label=f"{LAB[s]} ({c}), AUC {metrics[c]['roc_auc']:.3f}")
        if kind == "pr":
            ax.axhline(y.mean(), color="#9c9c9c", lw=1, ls="--")
            ax.text(0.02, y.mean() + 0.02, f"prevalence {y.mean():.4f}", color="#666666", fontsize=7)
            ax.set_xlabel("Recall"); ax.set_ylim(0, 1.02)
        else:
            ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--")
            ax.set_xlabel("False positive rate")
        ax.set_title(names[clf] + (" (primary: C8)" if clf == "XGB" else ""), fontsize=9, color="#191919")
        ax.grid(color="#e6e6e6", lw=0.6); ax.legend(fontsize=6.5, frameon=False, loc="lower left" if kind == "pr" else "lower right")
    axes[0].set_ylabel("Precision" if kind == "pr" else "True positive rate")
    sub = "dots = frozen OOF threshold t*" if kind == "pr" else ""
    fig.suptitle(("Precision–recall" if kind == "pr" else "ROC") + f" curves on the test set (56,746 rows, 95 frauds). {sub}",
                 fontsize=9.5, color="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"test_{kind}_curves.{ext}", dpi=200)
    plt.close(fig)


panels("pr"); panels("roc")
fig, axes = plt.subplots(3, 3, figsize=(8, 7.2))
for i, clf in enumerate(["LR", "RF", "XGB"]):
    for j, s in enumerate(["none", "class_weight", "smote"]):
        c = grid[(clf, s)]; m = metrics[c]["at_t_star"]; ax = axes[i, j]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(np.log10(mat + 1), cmap="Blues", vmin=0, vmax=5)
        for (a, b), v in np.ndenumerate(mat):
            ax.text(b, a, f"{v:,}", ha="center", va="center", fontsize=9,
                    color="white" if np.log10(v + 1) > 3 else "#191919")
        ax.set_xticks([0, 1], ["Pred. legit", "Pred. fraud"], fontsize=7)
        ax.set_yticks([0, 1], ["Legit", "Fraud"], fontsize=7)
        ax.set_title(f"{c}: {clf} + {LAB[s]}" + ("  [primary]" if c == primary else "") +
                     f"\nt* = {thr[c]:.4g}", fontsize=7.5, color="#191919")
        for sp in ax.spines.values():
            sp.set_visible(False)
fig.suptitle("Confusion matrices on the test set at the frozen OOF threshold t* (shading: log count)", fontsize=9.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(figdir / f"test_confusion_matrices.{ext}", dpi=200)
plt.close(fig)

outputs = ["test_predictions.csv", "test_metrics.json", "bootstrap_ci.json", "bootstrap_samples.npz",
           "paired_comparisons.csv"] + [f"figures/{f.name}" for f in sorted(figdir.iterdir())]
man = Manifest(out / "manifest.json")
for f in outputs:
    man.add(out / f, "main test evaluation output")
ctl.finish("main", outputs)
log.log("main_evaluation_complete", stage=ctl.stage, outputs=outputs)
print("stage:", ctl.stage, "| primary:", primary)
print(pd.DataFrame({c: {"AP": round(metrics[c]["average_precision"], 4), "ROC": round(metrics[c]["roc_auc"], 4),
                        "P@t*": round(metrics[c]["at_t_star"]["precision"], 3), "R@t*": round(metrics[c]["at_t_star"]["recall"], 3),
                        "F1@t*": round(metrics[c]["at_t_star"]["f1"], 3), "MCC@t*": round(metrics[c]["at_t_star"]["mcc"], 3)}
                    for c in preds}).T)
