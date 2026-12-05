"""Statistical revision (approved 5 Dec 2026): 50,000 stratified bootstrap resamples, paired across the
nine models, from the SAVED full-precision test predictions. No test-file access, no model change."""
import csv, json, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import _common  # noqa: F401
from fraudexp.config import load_config, resolve, DEFAULT_CONFIG
from fraudexp.data import expected_hashes
from fraudexp.access import TestAccessController
from fraudexp.evaluation import (fast_bootstrap, percentile_ci, paired_comparisons, stratified_bootstrap_indices,
                                 METRIC_KEYS)
from fraudexp.hashing import Manifest, sha256_file
from fraudexp.logs import ExperimentLogger

N_RES, SEED, ARCH = 50_000, 42, "archive/bootstrap_2000"
cfg = load_config(DEFAULT_CONFIG); out = resolve(cfg, "output_dir")
log = ExperimentLogger(out / "experiment_log.jsonl")
ctl = TestAccessController(out, resolve(cfg, "test_file"), expected_hashes(cfg)["test_unscaled.csv"])
assert ctl.stage == "MAIN_EVALUATED", ctl.stage
assert set(ctl.verify_frozen().values()) == {"ok"}
for rel, h in ctl.state["main_output_hashes"].items():
    assert sha256_file(out / rel) == h, f"main output changed: {rel}"

# 1. exact predictions (Python float(): correctly rounded; identical to pandas float_precision='round_trip')
rows = list(csv.reader(open(out / "test_predictions.csv"))); hdr = rows[0]
cols = {h: np.array([float(r[i]) for r in rows[1:]]) for i, h in enumerate(hdr)}
y = cols["Class"].astype(int)
preds = {h[2:]: cols[h] for h in hdr if h.startswith("p_")}
tm = json.loads((out / "test_metrics.json").read_text())["metrics"]
thr = {c: tm[c]["t_star"] for c in preds}
for c, p in preds.items():                                       # bit-identical to the original evaluation
    assert average_precision_score(y, p) == tm[c]["average_precision"], c
    assert roc_auc_score(y, p) == tm[c]["roc_auc"], c
log.log("bootstrap_revision_start", n_resamples=N_RES, seed=SEED, source="test_predictions.csv (exact parse)",
        predictions_sha256=sha256_file(out / "test_predictions.csv"))

# 2. run
t0 = time.time()
samples, fp_all, fp_2000 = fast_bootstrap(y, preds, thr, N_RES, SEED, fingerprint_prefix=2000,
                                          progress=lambda b: print(f"{b}/{N_RES} ({time.time() - t0:.0f}s)", flush=True))
secs = round(time.time() - t0, 1)

# 3. verification: (a) first 2,000 resamples reproduce the original run; (b) sklearn spot-checks
old_ci = json.loads((out / "bootstrap_ci.json").read_text())
old = np.load(out / "bootstrap_samples.npz")
assert fp_2000 == old_ci["resample_indices_sha256"], "first 2,000 resamples differ from the original run"
max_dev = max(float(np.max(np.abs(samples[c][k][:2000] - old[f"{c}__{k.replace('@', '_at_')}"])))
              for c in preds for k in METRIC_KEYS)
assert max_dev <= 1e-12, max_dev
check_b = [0, 1999, 2000, 12345, 31337, N_RES - 1]; spot = 0.0
for b, idx in enumerate(stratified_bootstrap_indices(y, N_RES, SEED)):
    if b in check_b:
        for c, p in preds.items():
            spot = max(spot, abs(average_precision_score(y[idx], p[idx]) - samples[c]["average_precision"][b]),
                       abs(roc_auc_score(y[idx], p[idx]) - samples[c]["roc_auc"][b]))
assert spot <= 1e-12, spot
verification = {"first_2000_index_sha256_equals_original": True, "max_abs_diff_vs_original_2000_samples": max_dev,
                "sklearn_spot_check_resamples": check_b, "max_abs_diff_vs_sklearn": spot}
log.log("bootstrap_revision_verified", **verification, seconds=secs, indices_sha256=fp_all)

# 4. outputs
adj = 1 - 0.05 / 18
ci = {"method": "stratified bootstrap (frauds and legitimate resampled separately), percentile intervals; "
                "count-weighted computation equivalent to scikit-learn on the materialised resample",
      "n_resamples": N_RES, "seed": SEED, "rng": "numpy.random.default_rng(42), same stream as the original run",
      "resample_indices_sha256": fp_all, "first_2000_indices_sha256": fp_2000, "level": 0.95,
      "source_predictions": "test_predictions.csv", "source_predictions_sha256": sha256_file(out / "test_predictions.csv"),
      "supersedes": f"{ARCH}/bootstrap_ci.json (2,000 resamples)", "verification": verification,
      "tail_observations_at_bonferroni_level": round(N_RES * (1 - adj) / 2, 1), "intervals": {}}
for c in preds:
    ci["intervals"][c] = {k: {"ci95": percentile_ci(samples[c][k]), "boot_mean": float(samples[c][k].mean())}
                          for k in METRIC_KEYS}
rows = paired_comparisons(cfg, {c: tm[c]["average_precision"] for c in preds},
                          {c: samples[c]["average_precision"] for c in preds})
half = N_RES // 2
for r in rows:                                                   # Monte Carlo stability of adjusted bounds
    d = samples[r["B"]]["average_precision"] - samples[r["A"]]["average_precision"]
    h1, h2 = percentile_ci(d[:half], adj), percentile_ci(d[half:], adj)
    r["mc_halves_max_bound_diff"] = max(abs(h1[0] - h2[0]), abs(h1[1] - h2[1]))
    r["n_resamples"] = N_RES
pc = pd.DataFrame(rows)
tmp = Path(tempfile.mkdtemp())
(tmp / "bootstrap_ci.json").write_text(json.dumps(ci, indent=1))
pc.to_csv(tmp / "paired_comparisons.csv", index=False)
np.savez_compressed(tmp / "bootstrap_samples.npz",
                    **{f"{c}__{k.replace('@', '_at_')}": samples[c][k] for c in preds for k in METRIC_KEYS})
reason = "Bonferroni tails need more resamples: 2,000 -> 50,000 (same seed/stream; approved 5 Dec 2026)"
man = Manifest(out / "manifest.json")
for f in ("bootstrap_ci.json", "paired_comparisons.csv", "bootstrap_samples.npz"):
    arch = ctl.supersede(f, tmp / f, reason, ARCH)
    man.add(out / f, "50,000-resample revision"); man.add(out / arch, "original 2,000-resample result (archived)")
log.log("bootstrap_revision_complete", n_resamples=N_RES, indices_sha256=fp_all,
        superseded=["bootstrap_ci.json", "paired_comparisons.csv", "bootstrap_samples.npz"], archive=ARCH)
print(json.dumps({"seconds": secs, "indices_sha256": fp_all, "verification": verification}, indent=1))
