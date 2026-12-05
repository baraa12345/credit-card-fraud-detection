"""Re-render the test figures (cosmetic fixes only) from the SAVED test_predictions.csv.
Does not open the test file and computes no new results; writes to figures_v2/ (originals kept)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.hashing import Manifest, sha256_file
from fraudexp.logs import ExperimentLogger
cfg = load_config(DEFAULT_CONFIG); out = resolve(cfg, "output_dir")
man = Manifest(out / "manifest.json")
assert sha256_file(out / "test_predictions.csv") == man.entries["test_predictions.csv"]["sha256"]
pdf = pd.read_csv(out / "test_predictions.csv")
y = pdf.Class.to_numpy(); preds = {c[2:]: pdf[c].to_numpy() for c in pdf.columns if c.startswith("p_")}
tm = json.loads((out / "test_metrics.json").read_text()); metrics = tm["metrics"]; primary = tm["primary_model"]
thr = {c: v["t_star"] for c, v in metrics.items()}
names = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost"}
# ---- figures (small multiples by classifier; strategy = fixed colour order) ----
figdir = out / "figures_v2"; figdir.mkdir(exist_ok=True)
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
            ax.text(0.98, y.mean() + 0.02, f"prevalence {y.mean():.4f}", color="#666666", fontsize=7, ha="right")
            ax.set_xlabel("Recall"); ax.set_ylim(0, 1.02)
        else:
            ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--")
            ax.set_xlabel("False positive rate")
        ax.set_title(names[clf] + (" (primary: C8)" if clf == "XGB" else ""), fontsize=9, color="#191919")
        ax.grid(color="#e6e6e6", lw=0.6); ax.legend(fontsize=6.5, frameon=False, loc="center left" if kind == "pr" else "lower right", bbox_to_anchor=(0.0, 0.3) if kind == "pr" else None)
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
                     f"\nt* = {thr[c]:.6f}", fontsize=7.5, color="#191919")
        for sp in ax.spines.values():
            sp.set_visible(False)
fig.suptitle("Confusion matrices on the test set at the frozen OOF threshold t* (shading: log count)", fontsize=9.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(figdir / f"test_confusion_matrices.{ext}", dpi=200)
plt.close(fig)

for f in sorted(figdir.iterdir()):
    man.add(f, "cosmetic re-render from saved test predictions")
ExperimentLogger(out / "experiment_log.jsonl").log("figures_rerendered", folder="figures_v2",
    source="test_predictions.csv (saved)", reason="legend/label overlap; C2 t* label precision")
print("ok")
