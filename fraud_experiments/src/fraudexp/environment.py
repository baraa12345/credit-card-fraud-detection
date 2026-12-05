"""Record the software and hardware environment with every run."""
from __future__ import annotations
import json, os, platform, sys, time
from importlib.metadata import version, PackageNotFoundError

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "matplotlib",
            "seaborn", "joblib"]


def capture_environment() -> dict:
    vers = {}
    for p in PACKAGES:
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            vers[p] = None
    mem = None
    try:
        mem = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 2)
    except (ValueError, OSError, AttributeError):
        pass
    cpu = platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0],
            "platform": platform.platform(), "cpu_model": cpu, "cpu_count": os.cpu_count(), "ram_gb": mem,
            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                           "MKL_NUM_THREADS")},
            "packages": vers}


def save_environment(path) -> dict:
    env = capture_environment()
    with open(path, "w") as f:
        json.dump(env, f, indent=1)
    return env
