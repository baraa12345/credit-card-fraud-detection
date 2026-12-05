"""Refit the nine selected pipelines on all training rows (Methodology §8, step 1).
Prepared now; NOT executed on real data in the preparation step."""
from __future__ import annotations
import json, time
from .hashing import sha256_file
from pathlib import Path
import joblib
from sklearn.base import clone
from .grids import Candidate
from .pipelines import build_pipeline, fitted_diagnostics


def fit_final_models(cfg, X, y, out_dir, *, real_data: bool, logger=None) -> dict:
    if real_data and not cfg.get("authorized_to_train_on_real_data", False):
        raise PermissionError("final refits on real data are not authorised yet")
    out = Path(out_dir)
    sel = json.loads((out / "selected_configs.json").read_text())["selected"]
    (out / "models").mkdir(exist_ok=True)
    info = {}
    for cid, v in sel.items():
        cand = Candidate(v["candidate_id"], cid, v["classifier"], v["strategy"], v["params"], v["smote_ratio"], -1)
        pipe = clone(build_pipeline(cfg, cand))
        t0 = time.perf_counter()
        pipe.fit(X, y)
        path = out / "models" / f"final_{cid}.joblib"
        joblib.dump(pipe, path)
        info[cid] = {"path": str(path.relative_to(out)), "fit_seconds": round(time.perf_counter() - t0, 3),
                     **fitted_diagnostics(pipe, y)}
        if "smote" in pipe.named_steps:
            # actual synthetic count: re-run the fitted pipeline's SMOTE (same settings and seed) on the
            # same scaled data; must equal the library rule. Logged for RQ3 ("N read from the log").
            Xs = pipe.named_steps["prep"].transform(X)
            _, yr = clone(pipe.named_steps["smote"]).fit_resample(Xs, y)
            actual = int(len(yr) - len(y))
            if actual != info[cid]["synthetic_count_expected"]:
                raise RuntimeError(f"{cid}: actual SMOTE count {actual} != rule {info[cid]['synthetic_count_expected']}")
            info[cid]["synthetic_count_actual"] = actual
        info[cid]["sha256"] = sha256_file(path)
        if logger:
            logger.log("final_fit", config_id=cid, **{k: v for k, v in info[cid].items()
                                                      if k not in ("scaler_center", "scaler_scale")},
                       scaler_center=info[cid]["scaler_center"], scaler_scale=info[cid]["scaler_scale"])
    return info
