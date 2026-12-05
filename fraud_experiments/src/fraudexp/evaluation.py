"""Final test evaluation (Methodology v2.1, Section 8): point metrics, stratified bootstrap CIs,
and the 18 pre-specified paired AP comparisons. Pure functions; the caller supplies predictions
obtained through the access controller."""
from __future__ import annotations
import hashlib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .thresholds import threshold_metrics, ranking_metrics

CLASSIFIERS = ["LR", "RF", "XGB"]
STRATEGIES = ["none", "class_weight", "smote"]


def config_grid(cfg) -> dict:
    """(classifier, strategy) -> config id, from the frozen configuration."""
    return {(v["classifier"], v["strategy"]): k for k, v in cfg["configurations"].items()}


def planned_comparisons(cfg) -> list[dict]:
    """The 18 pre-specified comparisons. Difference = AP(B) - AP(A)."""
    g = config_grid(cfg)
    pairs = [(0, 1), (0, 2), (1, 2)]
    out = []
    for s in STRATEGIES:                                   # RQ1: classifier pairs within strategy
        for i, j in pairs:
            out.append({"rq": "RQ1", "within": s, "A": g[(CLASSIFIERS[i], s)], "B": g[(CLASSIFIERS[j], s)],
                        "label": f"{CLASSIFIERS[j]} - {CLASSIFIERS[i]} | strategy={s}"})
    for c in CLASSIFIERS:                                  # RQ2: strategy pairs within classifier
        for i, j in pairs:
            out.append({"rq": "RQ2", "within": c, "A": g[(c, STRATEGIES[i])], "B": g[(c, STRATEGIES[j])],
                        "label": f"{STRATEGIES[j]} - {STRATEGIES[i]} | classifier={c}"})
    assert len(out) == 18
    return out


def stratified_bootstrap_indices(y, n_resamples: int, seed: int):
    """Yield index arrays; frauds and legitimate rows are resampled separately (prevalence fixed)."""
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        yield np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])


def _threshold_counts(y, pred):
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = len(y) - tp - fp - fn
    return tp, fp, fn, tn


def _derived(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return prec, rec, f1, mcc


def point_metrics(y, p, t_star: float, t_ref: float = 0.5) -> dict:
    return {**ranking_metrics(y, p), "at_t_star": threshold_metrics(y, p, t_star),
            "at_0.5": threshold_metrics(y, p, t_ref)}


METRIC_KEYS = ["average_precision", "roc_auc"] + [f"{m}@{t}" for t in ("t_star", "0.5")
                                                  for m in ("precision", "recall", "f1", "mcc")]


def bootstrap(y, preds: dict, thresholds: dict, n_resamples=2000, seed=42, t_ref=0.5, progress=None):
    """Return (samples[config] -> {metric: array(n_resamples)}, fingerprint of all resample indices)."""
    y = np.asarray(y)
    samples = {c: {k: np.empty(n_resamples) for k in METRIC_KEYS} for c in preds}
    hits = {c: {"t_star": np.asarray(preds[c]) >= thresholds[c], "0.5": np.asarray(preds[c]) >= t_ref} for c in preds}
    h = hashlib.sha256()
    for b, idx in enumerate(stratified_bootstrap_indices(y, n_resamples, seed)):
        h.update(idx.astype(np.int64).tobytes())
        yb = y[idx]
        for c, p in preds.items():
            pb = np.asarray(p)[idx]
            s = samples[c]
            s["average_precision"][b] = average_precision_score(yb, pb)
            s["roc_auc"][b] = roc_auc_score(yb, pb)
            for tk in ("t_star", "0.5"):
                pr, rc, f1, mcc = _derived(*_threshold_counts(yb, hits[c][tk][idx]))
                s[f"precision@{tk}"][b], s[f"recall@{tk}"][b] = pr, rc
                s[f"f1@{tk}"][b], s[f"mcc@{tk}"][b] = f1, mcc
        if progress and (b + 1) % 200 == 0:
            progress(b + 1)
    return samples, h.hexdigest()


def percentile_ci(a, level=0.95):
    lo = (1 - level) / 2
    return [float(np.percentile(a, 100 * lo)), float(np.percentile(a, 100 * (1 - lo)))]


def paired_comparisons(cfg, point_ap: dict, ap_samples: dict, n_comparisons=18):
    adj = 1 - 0.05 / n_comparisons
    rows = []
    for c in planned_comparisons(cfg):
        d = ap_samples[c["B"]] - ap_samples[c["A"]]
        ci95, ciadj = percentile_ci(d, 0.95), percentile_ci(d, adj)
        rows.append({**c, "ap_A": point_ap[c["A"]], "ap_B": point_ap[c["B"]],
                     "diff_B_minus_A": point_ap[c["B"]] - point_ap[c["A"]],
                     "boot_mean_diff": float(d.mean()), "ci95_low": ci95[0], "ci95_high": ci95[1],
                     "adj_level": adj, "ciadj_low": ciadj[0], "ciadj_high": ciadj[1],
                     "distinguishable_bonferroni": bool(ciadj[0] > 0 or ciadj[1] < 0),
                     "share_resamples_B_gt_A": float((d > 0).mean())})
    return rows


# --------------------------------------------------------------------------------------------
# Fast, count-weighted bootstrap (v0.4.0). A resample with replacement is equivalent to weighting
# each original row by how often it was drawn. AP and ROC-AUC are computed from per-model sorted
# orders with tie groups, exactly as scikit-learn does on the materialised resample; verified
# against sklearn and against the original 2,000-resample run (see tests and the revision script).
# --------------------------------------------------------------------------------------------
class _SortedModel:
    def __init__(self, y, p, t_star, t_ref=0.5):
        p = np.asarray(p, dtype=float)
        self.order = np.argsort(-p, kind="mergesort")
        ps = p[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]   # last row of each tie group
        self.pos_sorted = (np.asarray(y)[self.order] == 1)
        self.hit = {"t_star": p >= t_star, "0.5": p >= t_ref}


def _weighted_scores(m: _SortedModel, counts, y_pos):
    w = counts[m.order]
    tp = np.cumsum(np.where(m.pos_sorted, w, 0))[m.ends].astype(float)
    fp = np.cumsum(np.where(m.pos_sorted, 0, w))[m.ends].astype(float)
    P, N = tp[-1], fp[-1]
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    rec = tp / P
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    fpr, tpr = np.r_[0.0, fp / N], np.r_[0.0, tp / P]
    auc = float(np.trapezoid(tpr, fpr))
    out = {"average_precision": ap, "roc_auc": auc}
    for tk, hit in m.hit.items():
        tpc = int(counts[hit & y_pos].sum()); fpc = int(counts[hit & ~y_pos].sum())
        fnc = int(P) - tpc; tnc = int(N) - fpc
        pr, rc, f1, mcc = _derived(tpc, fpc, fnc, tnc)
        out[f"precision@{tk}"], out[f"recall@{tk}"], out[f"f1@{tk}"], out[f"mcc@{tk}"] = pr, rc, f1, mcc
    return out


def fast_bootstrap(y, preds: dict, thresholds: dict, n_resamples: int, seed: int, t_ref=0.5,
                   progress=None, fingerprint_prefix: int | None = None):
    """Same resampling stream as `bootstrap` (stratified_bootstrap_indices), shared by all models.
    Returns (samples, sha256 of all index arrays, sha256 of the first `fingerprint_prefix` arrays)."""
    y = np.asarray(y).astype(int)
    y_pos = y == 1
    models = {c: _SortedModel(y, p, thresholds[c], t_ref) for c, p in preds.items()}
    samples = {c: {k: np.empty(n_resamples) for k in METRIC_KEYS} for c in preds}
    h = hashlib.sha256(); h_pre = hashlib.sha256() if fingerprint_prefix else None
    for b, idx in enumerate(stratified_bootstrap_indices(y, n_resamples, seed)):
        raw = idx.astype(np.int64).tobytes()
        h.update(raw)
        if h_pre is not None and b < fingerprint_prefix:
            h_pre.update(raw)
        counts = np.bincount(idx, minlength=len(y))
        for c, m in models.items():
            r = _weighted_scores(m, counts, y_pos)
            for k in METRIC_KEYS:
                samples[c][k][b] = r[k]
        if progress and (b + 1) % 5000 == 0:
            progress(b + 1)
    return samples, h.hexdigest(), (h_pre.hexdigest() if h_pre else None)
