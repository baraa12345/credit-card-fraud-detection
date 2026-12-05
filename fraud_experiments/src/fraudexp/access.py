"""Four-stage test-set access controller (Methodology §10.1).

DEVELOPMENT    -> no test access at all
FROZEN         -> requires selected_configs.json, thresholds.json and 9 final models; all hashed and made
                  read-only; purpose "main" allowed exactly once
MAIN_EVALUATED -> "rq3" and "reproduce_main" allowed; RQ3 may write only inside reports/rq3/
RQ3_DONE       -> "reproduce_main" only
Every request (allowed or refused) is appended to test_access_log.jsonl.
A safeguard against accidents, not a security system: the log and hashes make a bypass visible.
"""
from __future__ import annotations
import json, os, stat, time
from pathlib import Path
import pandas as pd
from .hashing import sha256_file

STAGES = ["DEVELOPMENT", "FROZEN", "MAIN_EVALUATED", "RQ3_DONE"]
ALLOWED = {"DEVELOPMENT": set(), "FROZEN": {"main"}, "MAIN_EVALUATED": {"rq3", "reproduce_main"},
           "RQ3_DONE": {"reproduce_main"}}
REQUIRED_FROZEN = ["selected_configs.json", "thresholds.json"] + [f"models/final_C{i}.joblib" for i in range(1, 10)]


class TestAccessDenied(PermissionError):
    __test__ = False


class TestAccessController:
    __test__ = False  # not a pytest test class
    def __init__(self, out_dir, test_path, expected_test_sha256: str):
        self.out = Path(out_dir)
        self.test_path = Path(test_path)
        self.expected = expected_test_sha256
        self.state_path = self.out / "test_access_state.json"
        self.log_path = self.out / "test_access_log.jsonl"
        self.rq3_dir = self.out / "reports" / "rq3"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                      else {"stage": "DEVELOPMENT", "frozen_hashes": {}, "main_output_hashes": {},
                            "main_opened": False})

    @property
    def stage(self):
        return self.state["stage"]

    def _save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def _log(self, action, purpose, outcome, reason=""):
        self.out.mkdir(parents=True, exist_ok=True)
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action, "purpose": purpose,
               "stage": self.stage, "outcome": outcome, "reason": reason,
               "frozen_hashes": self.state["frozen_hashes"]}
        if action == "open_test" and outcome == "allowed":
            rec["test_sha256"] = self.expected
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _refuse(self, action, purpose, reason):
        self._log(action, purpose, "refused", reason)
        raise TestAccessDenied(reason)

    def verify_frozen(self) -> dict:
        """Re-hash every frozen artifact; returns {path: 'ok'|'changed'|'missing'} (no exception)."""
        res = {}
        for rel, h in self.state["frozen_hashes"].items():
            p = self.out / rel
            res[rel] = "missing" if not p.exists() else ("ok" if sha256_file(p) == h else "changed")
        return res

    def _check_hashes(self, hashes: dict, action, purpose):
        for rel, h in hashes.items():
            p = self.out / rel
            if not p.exists() or sha256_file(p) != h:
                self._refuse(action, purpose, f"protected file changed or missing: {rel}")

    @staticmethod
    def _read_only(p: Path):
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    def freeze(self, extra: list[str] = ()):
        """Hash and make read-only the required artifacts plus any extra frozen files (relative paths)."""
        if self.stage != "DEVELOPMENT":
            self._refuse("freeze", "-", f"freeze not allowed in stage {self.stage}")
        files = list(REQUIRED_FROZEN) + [e for e in extra if e not in REQUIRED_FROZEN]
        missing = [r for r in files if not (self.out / r).exists()]
        if missing:
            self._refuse("freeze", "-", f"cannot freeze, missing: {missing}")
        for r in files:
            self.state["frozen_hashes"][r] = sha256_file(self.out / r)
            self._read_only(self.out / r)
        self.state["stage"] = "FROZEN"
        self._save()
        self._log("freeze", "-", "allowed")

    def open_test(self, purpose: str) -> pd.DataFrame:
        if purpose not in ALLOWED[self.stage]:
            self._refuse("open_test", purpose, f"purpose '{purpose}' not allowed in stage {self.stage}")
        if purpose == "main" and self.state["main_opened"]:
            self._refuse("open_test", purpose, "main evaluation already performed")
        self._check_hashes(self.state["frozen_hashes"], "open_test", purpose)
        self._check_hashes(self.state["main_output_hashes"], "open_test", purpose)
        actual = sha256_file(self.test_path)
        if actual != self.expected:
            self._refuse("open_test", purpose, "test file hash mismatch")
        if purpose == "main":
            self.state["main_opened"] = True
            self._save()
        self._log("open_test", purpose, "allowed")
        return pd.read_csv(self.test_path, float_precision="round_trip")

    def finish(self, purpose: str, outputs: list[str] = ()):
        if purpose == "main" and self.stage == "FROZEN" and self.state["main_opened"]:
            for r in outputs:
                self.state["main_output_hashes"][r] = sha256_file(self.out / r)
                self._read_only(self.out / r)
            self.state["stage"] = "MAIN_EVALUATED"
        elif purpose == "rq3" and self.stage == "MAIN_EVALUATED":
            self._check_hashes(self.state["frozen_hashes"], "finish", purpose)
            self._check_hashes(self.state["main_output_hashes"], "finish", purpose)
            for r in outputs:
                if not (self.out / r).resolve().is_relative_to(self.rq3_dir.resolve()):
                    self._refuse("finish", purpose, f"RQ3 output outside reports/rq3/: {r}")
            self.state["stage"] = "RQ3_DONE"
        else:
            self._refuse("finish", purpose, f"finish('{purpose}') not allowed in stage {self.stage}")
        self._save()
        self._log("finish", purpose, "allowed")

    def supersede(self, rel: str, new_file, reason: str, archive_dir: str):
        """Replace a hashed main-evaluation output with a recalculated version WITHOUT opening the test set.
        The original is copied (hash-verified) into archive_dir, both versions stay hashed and read-only,
        and the action is logged. Only in stage MAIN_EVALUATED; frozen model artifacts cannot be superseded."""
        import shutil
        if self.stage != "MAIN_EVALUATED":
            self._refuse("supersede", rel, f"supersede not allowed in stage {self.stage}")
        if rel not in self.state["main_output_hashes"] or rel in self.state["frozen_hashes"]:
            self._refuse("supersede", rel, "only registered main-evaluation outputs can be superseded")
        self._check_hashes(self.state["frozen_hashes"], "supersede", rel)
        self._check_hashes({rel: self.state["main_output_hashes"][rel]}, "supersede", rel)
        src = self.out / rel
        arch_rel = str(Path(archive_dir) / Path(rel).name)
        dst = self.out / arch_rel
        if dst.exists():
            self._refuse("supersede", rel, f"archive target exists: {arch_rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if sha256_file(dst) != self.state["main_output_hashes"][rel]:
            self._refuse("supersede", rel, "archive copy hash mismatch")
        os.chmod(src, stat.S_IRUSR | stat.S_IWUSR)
        shutil.copyfile(new_file, src)
        old = self.state["main_output_hashes"][rel]
        self.state["main_output_hashes"][rel] = sha256_file(src)
        self.state["main_output_hashes"][arch_rel] = old
        self.state.setdefault("superseded", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "file": rel,
                                                         "archived_as": arch_rel, "old_sha256": old,
                                                         "new_sha256": self.state["main_output_hashes"][rel],
                                                         "reason": reason})
        self._read_only(src); self._read_only(dst)
        self._save()
        self._log("supersede", rel, "allowed", reason)
        return arch_rel

    def rq3_path(self, name: str) -> Path:
        if self.stage != "MAIN_EVALUATED":
            raise TestAccessDenied(f"RQ3 outputs can be written only in stage MAIN_EVALUATED (now {self.stage})")
        p = (self.rq3_dir / name).resolve()
        if not p.is_relative_to(self.rq3_dir.resolve()):
            raise TestAccessDenied("RQ3 may write only inside reports/rq3/")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
