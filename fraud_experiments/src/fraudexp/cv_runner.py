"""Cross-validation runner with per-fold checkpoints, resume, a run-state guard, and the runtime rule.

Outputs (in out_dir):
  run_state.json            config/folds/data hashes, deviations; checked on every resume
  cv_results.csv            one row per (candidate, fold), appended as soon as the fold finishes
  checkpoints/oof/*.npy     validation-fold probabilities, one file per (candidate, fold)
  oof_predictions.npz       assembled OOF vector per complete candidate
  experiment_log.jsonl      every event
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.base import clone

from .config import config_hash
from .cv import fold_indices
from .grids import enumerate_candidates
from .hashing import sha256_file
from .logs import ExperimentLogger
from .pipelines import build_pipeline, fitted_diagnostics
from .thresholds import ranking_metrics
from .results import CV_FIELDS, reconcile, rows_fingerprint, read_rows, write_rows_atomic
import pandas as pd


def folds_fingerprint(folds) -> str:
    """Content hash of the fold assignment (row_id and fold columns), independent of CSV formatting."""
    import hashlib
    h = hashlib.sha256(np.ascontiguousarray(folds["row_id"].to_numpy(dtype=np.int64)).tobytes())
    h.update(np.ascontiguousarray(folds["fold"].to_numpy(dtype=np.int64)).tobytes())
    return h.hexdigest()


class ResumeConflictError(RuntimeError):
    pass


class CVRunner:
    def __init__(self, cfg, X, y, row_id, folds, out_dir, *, real_data: bool, data_hash: str,
                 echo: bool = False):
        if real_data and not cfg.get("authorized_to_train_on_real_data", False):
            raise PermissionError("Training on the real data is not authorised "
                                  "(set authorized_to_train_on_real_data only after team approval).")
        self.cfg, self.X, self.y = cfg, X, np.asarray(y)
        self.row_id = np.asarray(row_id)
        self.folds = folds
        self.k = cfg["cv"]["n_splits"]
        self.out = Path(out_dir)
        (self.out / "checkpoints" / "oof").mkdir(parents=True, exist_ok=True)
        self.log = ExperimentLogger(self.out / "experiment_log.jsonl", echo=echo)
        self.results_path = self.out / "cv_results.csv"
        self.state_path = self.out / "run_state.json"
        self.real_data = real_data
        if not np.array_equal(folds["row_id"].to_numpy(), self.row_id):
            raise ValueError("fold assignment does not match the training rows")
        self._persist_folds()
        self.val_fps = {k: rows_fingerprint(self.row_id[fold_indices(folds, k)[1]]) for k in range(self.k)}
        self.state = self._init_state(data_hash, folds_fingerprint(folds))

    def _persist_folds(self):
        """The run directory always holds the fold assignment it was run with (selection re-checks it)."""
        p = self.out / "cv_folds.csv"
        if p.exists():
            saved = pd.read_csv(p)
            if folds_fingerprint(saved) != folds_fingerprint(self.folds):
                raise ResumeConflictError("cv_folds.csv in the run directory differs from the folds supplied")
        else:
            self.folds[["row_id", "fold"]].to_csv(p, index=False)

    # ---------- run state / resume guard ----------
    def _init_state(self, data_hash, folds_hash):
        want = {"config_hash": config_hash(self.cfg), "data_sha256": data_hash, "folds_sha256": folds_hash,
                "real_data": self.real_data}
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text())
            diff = {k: (st.get(k), v) for k, v in want.items() if st.get(k) != v}
            if diff:
                raise ResumeConflictError(f"cannot resume: settings changed since the run started: {diff}")
            st["resumed"] = st.get("resumed", 0) + 1
            self.log.log("resume", resumes=st["resumed"])
        else:
            st = {**want, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resumed": 0,
                  "drop_ratios": [], "deviations": [], "runtime_projection": None}
            self.log.log("run_start", **want)
        self._save_state(st)
        return st

    def _save_state(self, st=None):
        st = st or self.state
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(self.state_path)

    # ---------- checkpoint ----------
    def _done(self) -> dict:
        """Reconcile cv_results.csv so that each (candidate, fold) has at most ONE valid record.
        Invalid or duplicated records are removed (archived with the reason) and will be refitted."""
        return reconcile(self.out, self.results_path, self.val_fps, self.log)

    def _store(self, row):
        """Write the record for (candidate, fold), replacing any earlier record for the same key."""
        key = (row["candidate_id"], str(row["fold"]))
        rows = [r for r in read_rows(self.results_path) if (r["candidate_id"], r["fold"]) != key]
        rows.append({k: row[k] for k in CV_FIELDS})
        write_rows_atomic(self.results_path, rows)

    # ---------- one fit ----------
    def run_fold(self, cand, k):
        tr, va = fold_indices(self.folds, k)
        pipe = clone(build_pipeline(self.cfg, cand))
        t0 = time.perf_counter()
        pipe.fit(self.X.iloc[tr], self.y[tr])
        secs = time.perf_counter() - t0
        p = pipe.predict_proba(self.X.iloc[va])[:, 1]
        m = ranking_metrics(self.y[va], p)
        diag = fitted_diagnostics(pipe, self.y[tr])
        rel = f"checkpoints/oof/{cand.candidate_id}_f{k}.npy"
        tmp = self.out / (rel + ".tmp.npy")
        np.save(tmp, p.astype(np.float64))
        tmp.replace(self.out / rel)
        row = {"candidate_id": cand.candidate_id, "config_id": cand.config_id, "classifier": cand.classifier,
               "strategy": cand.strategy, "order": cand.order, "params": json.dumps(cand.params, sort_keys=True),
               "smote_ratio": "" if cand.smote_ratio is None else cand.smote_ratio, "fold": k,
               "n_train": len(tr), "n_train_pos": int(self.y[tr].sum()), "n_val": len(va),
               "n_val_pos": int(self.y[va].sum()), **m, "fit_seconds": round(secs, 3),
               "synthetic_count": diag.get("synthetic_count_expected", 0),
               "scale_pos_weight": diag.get("scale_pos_weight", ""),
               "val_rows_sha256": rows_fingerprint(self.row_id[va]), "oof_file": rel,
               "oof_sha256": sha256_file(self.out / rel)}
        self._store(row)
        self.log.log("fold_done", **{k_: row[k_] for k_ in ("candidate_id", "config_id", "fold", "average_precision",
                     "roc_auc", "fit_seconds", "synthetic_count", "scale_pos_weight")},
                     params=cand.params, smote_ratio=cand.smote_ratio)
        return row

    # ---------- runtime rule (Methodology §5) ----------
    def _fit_rows(self, cand, n_train, n_pos):
        if cand.strategy != "smote":
            return n_train
        return n_train + max(int(cand.smote_ratio * (n_train - n_pos) - n_pos), 0)

    def project_runtime(self, candidates, probe_seconds: dict) -> float:
        tr, _ = fold_indices(self.folds, 0)
        n_tr, n_pos = len(tr), int(self.y[tr].sum())
        total = 0.0
        for c in candidates:
            total += self.k * probe_seconds[c.classifier] * self._fit_rows(c, n_tr, n_pos) / n_tr
        return total / 3600

    def run(self, candidates=None, max_fits: int | None = None, time_probe: bool = True):
        """Run (or resume) all candidate folds. max_fits limits new fits (useful for staged runs)."""
        candidates = candidates or enumerate_candidates(self.cfg, tuple(self.state["drop_ratios"]))
        done = self._done()
        n_new = 0
        # 1) timing probe: first fold of the most flexible non-SMOTE candidate of each classifier
        if time_probe and self.state["runtime_projection"] is None:
            probes = {}
            for clf in ("LR", "RF", "XGB"):
                c = [c for c in candidates if c.classifier == clf and c.strategy == "none"][-1]
                r = done.get((c.candidate_id, 0)) or self.run_fold(c, 0)
                n_new += (c.candidate_id, 0) not in done
                probes[clf] = float(r["fit_seconds"])
            hours = self.project_runtime(candidates, probes)
            limit = self.cfg["runtime_guard"]["max_projected_hours"]
            self.state["runtime_projection"] = {"probe_seconds": probes, "projected_hours": round(hours, 3),
                                                "limit_hours": limit}
            if hours > limit and 1.0 in self.cfg["smote"]["ratios_simplest_first"]:
                self.state["drop_ratios"] = [1.0]
                self.state["deviations"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "deviation": self.cfg["runtime_guard"]["fallback"],
                    "reason": f"projected {hours:.2f} h > {limit} h"})
                candidates = enumerate_candidates(self.cfg, (1.0,))
            self._save_state()
            self.log.log("runtime_projection", **self.state["runtime_projection"],
                         fallback_applied=bool(self.state["drop_ratios"]))
            done = self._done()
        # 2) all remaining candidate folds
        for c in candidates:
            for k in range(self.k):
                if (c.candidate_id, k) in done:
                    continue
                if max_fits is not None and n_new >= max_fits:
                    self.log.log("paused", reason="max_fits reached", new_fits=n_new)
                    return n_new
                self.run_fold(c, k)
                n_new += 1
        self.assemble_oof(candidates)
        self.log.log("cv_complete", candidates=len(candidates), new_fits=n_new)
        return n_new

    # ---------- OOF assembly ----------
    def assemble_oof(self, candidates) -> Path:
        done = self._done()
        arrays = {}
        for c in candidates:
            oof = np.full(len(self.y), np.nan)
            hits = np.zeros(len(self.y), dtype=int)
            for k in range(self.k):
                r = done[(c.candidate_id, k)]
                _, va = fold_indices(self.folds, k)
                oof[va] = np.load(self.out / r["oof_file"])
                hits[va] += 1
            if not (hits == 1).all() or np.isnan(oof).any():
                raise RuntimeError(f"OOF integrity failed for {c.candidate_id}")
            arrays[c.candidate_id] = oof
        path = self.out / "oof_predictions.npz"
        np.savez_compressed(path, row_id=self.row_id, y=self.y, fold=self.folds["fold"].to_numpy(), **arrays)
        self.log.log("oof_assembled", candidates=len(arrays), sha256=sha256_file(path))
        return path
