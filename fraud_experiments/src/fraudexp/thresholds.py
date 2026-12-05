"""Threshold t*: maximise F1 on out-of-fold training predictions; ties go to the higher threshold."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef, confusion_matrix)


def select_threshold(y, p) -> dict:
    """Evaluate every distinct predicted probability as a threshold (positive if p >= t)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    if y.sum() == 0:
        raise ValueError("no positives")
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp_cum, fp_cum = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]   # last index of each distinct value
    thr = ps[last]
    tp, fp = tp_cum[last], fp_cum[last]
    fn = y.sum() - tp
    f1 = 2 * tp / (2 * tp + fp + fn)
    best = f1.max()
    # thresholds are in descending order, so the first maximum is the highest threshold
    i = int(np.flatnonzero(f1 == best)[0])
    return {"threshold": float(thr[i]), "oof_f1": float(f1[i]),
            "oof_precision": float(tp[i] / (tp[i] + fp[i])), "oof_recall": float(tp[i] / y.sum()),
            "n_tied_at_max": int((f1 == best).sum()), "n_thresholds_evaluated": int(len(thr))}


def threshold_metrics(y, p, t: float) -> dict:
    y, pred = np.asarray(y).astype(int), (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(t), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred)), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def ranking_metrics(y, p) -> dict:
    return {"average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}
