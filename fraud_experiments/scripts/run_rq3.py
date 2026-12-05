"""RQ3 controlled SMOTE contamination demonstration (Methodology v2.1 §9), authorised 5 Dec 2026.
Test access through the controller (purpose 'rq3'); all outputs inside reports/rq3/.
Frozen main models are only READ (scaler check, SMOTE identity check, classifier settings); never modified."""
import csv, json, sys, time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.data import EXPECTED_FEATURES, expected_hashes, load_training_data
from fraudexp.access import TestAccessController
from fraudexp.evaluation import fast_bootstrap, percentile_ci, METRIC_KEYS
from fraudexp.thresholds import threshold_metrics
from fraudexp.rq3 import build_arms, array_sha256, CONTAMINATED_LABEL
from fraudexp.hashing import sha256_file
from fraudexp.logs import ExperimentLogger

CONFIGS, SEEDS, N_BOOT, BOOT_SEED = ["C3", "C6", "C9"], [42, 43, 44, 45, 46], 50_000, 42
cfg = load_config(DEFAULT_CONFIG); out = resolve(cfg, "output_dir")
log = ExperimentLogger(out / "experiment_log.jsonl")
ctl = TestAccessController(out, resolve(cfg, "test_file"), expected_hashes(cfg)["test_unscaled.csv"])
if ctl.stage != "MAIN_EVALUATED":
    sys.exit(f"Refused: RQ3 needs stage MAIN_EVALUATED (now {ctl.stage})")
assert set(ctl.verify_frozen().values()) == {"ok"}, "frozen artifacts changed"
for rel, h in ctl.state["main_output_hashes"].items():
    assert sha256_file(out / rel) == h, f"main output changed: {rel}"
R = ctl.rq3_path(""); (R / "runs").mkdir(parents=True, exist_ok=True)
ilog = ExperimentLogger(R / "rq3_integrity_log.jsonl")

# ---- N read from the log (final Arm A SMOTE fits of the main experiment) ----
ev = [json.loads(l) for l in (out / "experiment_log.jsonl").read_text().splitlines()]
N_log = {e["config_id"]: e["synthetic_count_actual"] for e in ev if e["event"] == "final_fit" and "synthetic_count_actual" in e}
fm = json.loads((out / "final_models.json").read_text())
assert all(N_log[c] == fm[c]["synthetic_count_actual"] for c in CONFIGS)
ilog.log("N_from_log", N=N_log)

# ---- data ----
rid_tr, X_tr, y_tr, s_tr = load_training_data(cfg)                       # verifies training SHA-256
test = ctl.open_test("rq3")                                              # verifies test SHA-256; logged
assert len(test) == 56746 and int(test.Class.sum()) == 95
tp_main = pd.read_csv(out / "test_predictions.csv", float_precision="round_trip")
assert np.array_equal(tp_main.row_id.to_numpy(), test.row_id.to_numpy()), "test row order differs from main run"
assert len(np.intersect1d(rid_tr, test.row_id.to_numpy())) == 0
X_te, y_te = test[EXPECTED_FEATURES].astype(float), test.Class.to_numpy().astype(int)
thr = {c: v["threshold"] for c, v in json.loads((out / "thresholds.json").read_text())["thresholds"].items()}
ilog.log("data_loaded", train_rows=len(y_tr), train_frauds=int(y_tr.sum()), test_rows=len(y_te),
         test_frauds=int(y_te.sum()), test_legit_used_in_SMOTE=0)

preds, meta = {}, {}
for c in CONFIGS:
    pipe = joblib.load(out / f"models/final_{c}.joblib")
    N = int(N_log[c])
    frozen_prep, frozen_smote, frozen_clf = (pipe.named_steps[k] for k in ("prep", "smote", "clf"))
    # Scale: refit RobustScaler on the 226,980 training rows exactly as in the final Arm A pipeline
    prep = clone(frozen_prep).fit(X_tr)
    fs, rs = frozen_prep.named_transformers_["robust"], prep.named_transformers_["robust"]
    assert np.array_equal(fs.center_, rs.center_) and np.array_equal(fs.scale_, rs.scale_), "scaler differs"
    Xs_tr = prep.transform(X_tr); Xs_te = prep.transform(X_te)
    assert np.array_equal(Xs_tr, frozen_prep.transform(X_tr))
    Xs_tf = Xs_te[y_te == 1]
    # Main-experiment synthetic rows (frozen SMOTE settings, ratio r, seed 42) for the s=42 identity check
    Xr, _ = clone(frozen_smote).fit_resample(Xs_tr, y_tr)
    main_syn = Xr[len(Xs_tr):]
    assert len(main_syn) == N
    clf_params = frozen_clf.get_params()
    assert clf_params.get("random_state") == 42
    for s in SEEDS:
        key = f"{c}_s{s}"
        done = all((R / "runs" / f"{key}_{a}.npy").exists() for a in "AL") and (R / "runs" / f"{key}.json").exists()
        if done:
            m = json.loads((R / "runs" / f"{key}.json").read_text())
            if all(sha256_file(R / "runs" / f"{key}_{a}.npy") == m[f"pred_sha256_{a}"] for a in "AL"):
                for a in "AL":
                    preds[f"{key}_{a}"] = np.load(R / "runs" / f"{key}_{a}.npy")
                meta[key] = m; ilog.log("run_reused_from_checkpoint", run=key); continue
        arms = build_arms(Xs_tr, y_tr, Xs_tf, N, s)                        # all assertions before fitting
        rec = dict(arms["record"], config=c)
        if s == 42:
            same = bool(np.array_equal(arms["syn_A"], main_syn))
            rec["armA_s42_identical_to_main_final_smote"] = same
            if not same:
                ilog.log("discrepancy", run=key, detail="Arm A s=42 synthetic rows differ from main final model; refit used as Arm A")
        ilog.log("arms_built_and_verified", **rec)
        m = {"config": c, "seed": s, "N": N, "integrity": rec}
        for a, (Xa, ya) in {"A": (arms["XA"], arms["yA"]), "L": (arms["XL"], arms["yL"])}.items():
            clf = clone(frozen_clf)
            t0 = time.perf_counter(); clf.fit(Xa, ya); secs = time.perf_counter() - t0
            p = clf.predict_proba(Xs_te)[:, 1]
            np.save(R / "runs" / f"{key}_{a}.npy", p)
            m[f"fit_seconds_{a}"] = round(secs, 2); m[f"pred_sha256_{a}"] = sha256_file(R / "runs" / f"{key}_{a}.npy")
            preds[f"{key}_{a}"] = p
        if s == 42:
            dev = float(np.max(np.abs(preds[f"{key}_A"] - tp_main[f"p_{c}"].to_numpy())))
            m["armA_s42_max_abs_diff_vs_main_predictions"] = dev
            ilog.log("armA_s42_vs_main", run=key, max_abs_diff=dev,
                     within_tolerance=dev <= cfg["reproducibility"]["prob_abs_tolerance"])
        (R / "runs" / f"{key}.json").write_text(json.dumps(m, indent=1)); meta[key] = m
        print(key, "fit A/L s:", m["fit_seconds_A"], m["fit_seconds_L"], flush=True)
        log.log("rq3_run_done", run=key, fit_seconds_A=m["fit_seconds_A"], fit_seconds_L=m["fit_seconds_L"])

# ---- point metrics ----
def metr(p, t):
    tm_ = threshold_metrics(y_te, p, t)
    return {"ap": average_precision_score(y_te, p), "roc_auc": roc_auc_score(y_te, p), **{k: tm_[k] for k in
            ("precision", "recall", "f1", "mcc", "tp", "fp", "fn")}}

# ---- paired bootstrap (identical resamples for both arms and all runs; same stream as the main analysis) ----
t0 = time.time()
thr_runs = {k: thr[k.split("_")[0]] for k in preds}
samples, fp_all, fp_2000 = fast_bootstrap(y_te, preds, thr_runs, N_BOOT, BOOT_SEED, fingerprint_prefix=2000,
                                          progress=lambda b: print(f"bootstrap {b}/{N_BOOT} ({time.time()-t0:.0f}s)", flush=True))
main_ci = json.loads((out / "bootstrap_ci.json").read_text())
assert fp_all == main_ci["resample_indices_sha256"] and fp_2000 == main_ci["first_2000_indices_sha256"]
MK = {"ap": "average_precision", "roc_auc": "roc_auc", "precision": "precision@t_star", "recall": "recall@t_star",
      "f1": "f1@t_star", "mcc": "mcc@t_star"}
rows, boot = [], {"method": "paired stratified bootstrap, identical resamples for Arm A and Arm L and for all runs; "
                            "same 50,000-resample stream as the main analysis (default_rng(42)); percentile 95% intervals",
                  "n_resamples": N_BOOT, "seed": BOOT_SEED, "resample_indices_sha256": fp_all,
                  "first_2000_indices_sha256": fp_2000, "label_arm_L": CONTAMINATED_LABEL, "runs": {}, "seed_mean": {}}
for c in CONFIGS:
    for s in SEEDS:
        k = f"{c}_s{s}"; mA, mL = metr(preds[k + "_A"], thr[c]), metr(preds[k + "_L"], thr[c])
        r = {"config": c, "classifier": cfg["configurations"][c]["classifier"], "seed": s, "N": meta[k]["N"],
             "t_star_from_arm_A": thr[c], "arm_L_label": CONTAMINATED_LABEL}
        bb = {}
        for mk, sk in MK.items():
            d = samples[k + "_L"][sk] - samples[k + "_A"][sk]
            r[f"{mk}_A"], r[f"{mk}_L"], r[f"delta_{mk}"] = mA[mk], mL[mk], mL[mk] - mA[mk]
            r[f"delta_{mk}_ci95_low"], r[f"delta_{mk}_ci95_high"] = percentile_ci(d)
            bb[mk] = {"delta": r[f"delta_{mk}"], "ci95": percentile_ci(d), "share_L_gt_A": float((d > 0).mean())}
        d2000 = samples[k + "_L"]["average_precision"][:2000] - samples[k + "_A"]["average_precision"][:2000]
        r["delta_ap_ci95_2000_low"], r["delta_ap_ci95_2000_high"] = percentile_ci(d2000)
        bb["ap"]["ci95_first_2000"] = percentile_ci(d2000)
        r["share_resamples_L_gt_A_ap"] = bb["ap"]["share_L_gt_A"]
        for a, m_ in (("A", mA), ("L", mL)):
            for q in ("tp", "fp", "fn"):
                r[f"{q}_{a}"] = m_[q]
        r["fit_seconds_A"], r["fit_seconds_L"] = meta[k]["fit_seconds_A"], meta[k]["fit_seconds_L"]
        rows.append(r); boot["runs"][k] = bb
    dm = np.mean([samples[f"{c}_s{s}_L"]["average_precision"] - samples[f"{c}_s{s}_A"]["average_precision"] for s in SEEDS], axis=0)
    dl = [r["delta_ap"] for r in rows if r["config"] == c]
    apA = [r["ap_A"] for r in rows if r["config"] == c]
    boot["seed_mean"][c] = {"mean_delta_ap": float(np.mean(dl)), "min_delta_ap": float(np.min(dl)),
                            "max_delta_ap": float(np.max(dl)), "seed_mean_delta_ap_ci95": percentile_ci(dm),
                            "seed_mean_ci_note": "supplementary: per-resample mean of the five seed differences",
                            "arm_A_ap_range_across_seeds": [float(min(apA)), float(max(apA))]}
res = pd.DataFrame(rows); res.to_csv(R / "rq3_results.csv", index=False)
(R / "rq3_bootstrap_ci.json").write_text(json.dumps(boot, indent=1))
pd.DataFrame({"row_id": test.row_id.to_numpy(), "Class": y_te, **{f"p_{k}": v for k, v in preds.items()}}).to_csv(
    R / "rq3_test_predictions.csv", index=False, float_format="%.17g")
(R / "rq3_run_metadata.json").write_text(json.dumps(meta, indent=1))
ilog.log("bootstrap_done", n_resamples=N_BOOT, indices_sha256=fp_all, equals_main_stream=True, seconds=round(time.time() - t0, 1))
print("done", round(time.time() - t0), "s")
