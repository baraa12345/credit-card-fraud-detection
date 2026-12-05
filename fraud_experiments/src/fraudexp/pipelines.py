"""Leakage-safe pipelines: ColumnTransformer(RobustScaler on Time/Amount) -> [SMOTE] -> classifier.
Every step is refitted from scratch whenever the pipeline is fitted (always clone before fitting)."""
from __future__ import annotations
import os
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .grids import Candidate


def resolve_n_jobs(n):
    """Thread counts are set explicitly: -1 is replaced by the actual CPU count (logged)."""
    if n in (-1, None):
        return os.cpu_count() or 1
    return int(n)


class FoldWeightedXGB(ClassifierMixin, BaseEstimator):
    """XGBoost with scale_pos_weight = n_neg / n_pos computed from the data passed to fit
    (i.e. the current training fold), never from a fixed global value."""

    def __init__(self, max_depth=3, learning_rate=0.05, n_estimators=300, subsample=0.8,
                 colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=1):
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.tree_method = tree_method
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y = np.asarray(y)
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        if n_pos == 0:
            raise ValueError("training data contains no positive cases")
        self.scale_pos_weight_ = n_neg / n_pos
        self.model_ = XGBClassifier(**self.get_params(), scale_pos_weight=self.scale_pos_weight_,
                                    eval_metric="aucpr")
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def make_preprocessor(cfg: dict) -> ColumnTransformer:
    return ColumnTransformer([("robust", RobustScaler(), list(cfg["data"]["scaled_columns"]))],
                             remainder="passthrough", verbose_feature_names_out=False)


def make_classifier(cfg: dict, classifier: str, strategy: str, params: dict):
    fixed = dict(cfg["classifiers"][classifier]["fixed"])
    if "n_jobs" in fixed:
        fixed["n_jobs"] = resolve_n_jobs(fixed["n_jobs"])
    kw = {**fixed, **params}
    if classifier == "LR":
        return LogisticRegression(**kw, class_weight="balanced" if strategy == "class_weight" else None)
    if classifier == "RF":
        return RandomForestClassifier(**kw, class_weight="balanced" if strategy == "class_weight" else None)
    if classifier == "XGB":
        if strategy == "class_weight":
            return FoldWeightedXGB(**kw)
        return XGBClassifier(**kw, eval_metric="aucpr")
    raise ValueError(f"unknown classifier {classifier}")


def build_pipeline(cfg: dict, cand: Candidate) -> Pipeline:
    steps = [("prep", make_preprocessor(cfg))]
    if cand.strategy == "smote":
        s = cfg["smote"]
        steps.append(("smote", SMOTE(sampling_strategy=cand.smote_ratio, k_neighbors=s["k_neighbors"],
                                     random_state=s["random_state"])))
    steps.append(("clf", make_classifier(cfg, cand.classifier, cand.strategy, cand.params)))
    return Pipeline(steps)


def expected_smote_count(y_train, ratio: float) -> int:
    """Synthetic rows SMOTE adds for a ratio r: int(r * n_neg - n_pos), the imbalanced-learn rule
    (Methodology Section 3). Verified against actual fit_resample output in the tests."""
    y = np.asarray(y_train)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    return max(int(ratio * n_neg - n_pos), 0)


def fitted_diagnostics(pipe: Pipeline, y_train) -> dict:
    """Per-fit facts that the log must record (synthetic count, scale_pos_weight, scaler stats)."""
    out = {}
    if "smote" in pipe.named_steps:
        sm = pipe.named_steps["smote"]
        out["smote_ratio"] = sm.sampling_strategy
        out["synthetic_count_expected"] = expected_smote_count(y_train, sm.sampling_strategy)
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "scale_pos_weight_"):
        out["scale_pos_weight"] = clf.scale_pos_weight_
    sc = pipe.named_steps["prep"].named_transformers_["robust"]
    out["scaler_center"] = [float(v) for v in sc.center_]
    out["scaler_scale"] = [float(v) for v in sc.scale_]
    return out
