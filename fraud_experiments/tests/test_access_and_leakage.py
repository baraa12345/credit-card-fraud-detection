import json, re
from pathlib import Path
import pytest
from conftest import make_synth_df, sha
from fraudexp.access import TestAccessController, TestAccessDenied, REQUIRED_FROZEN

SRC = Path(__file__).resolve().parents[1] / "src" / "fraudexp"


@pytest.fixture
def ctl(tmp_path):
    test = tmp_path / "synthetic_test.csv"
    make_synth_df(300, 10, seed=30).to_csv(test, index=False)
    out = tmp_path / "out"; out.mkdir()
    return TestAccessController(out, test, sha(test)), out, test


def make_frozen_artifacts(out):
    (out / "models").mkdir(exist_ok=True)
    for r in REQUIRED_FROZEN:
        (out / r).write_text(f"artifact {r}")


def test_development_stage_blocks_all_access(ctl):
    c, out, _ = ctl
    for purpose in ("main", "rq3", "reproduce_main", "peek"):
        with pytest.raises(TestAccessDenied):
            c.open_test(purpose)
    with pytest.raises(TestAccessDenied):
        c.freeze()                                   # artifacts missing
    log = [json.loads(l) for l in (out / "test_access_log.jsonl").read_text().splitlines()]
    assert len(log) == 5 and all(e["outcome"] == "refused" for e in log)


def test_full_stage_sequence(ctl):
    c, out, _ = ctl
    make_frozen_artifacts(out)
    c.freeze(); assert c.stage == "FROZEN"
    with pytest.raises(TestAccessDenied):
        c.open_test("rq3")                           # RQ3 not before main
    df = c.open_test("main"); assert len(df) == 300
    with pytest.raises(TestAccessDenied):
        c.open_test("main")                          # only once
    (out / "test_metrics.json").write_text("{}")
    c.finish("main", ["test_metrics.json"]); assert c.stage == "MAIN_EVALUATED"
    with pytest.raises(TestAccessDenied):
        c.open_test("main")
    c.open_test("rq3"); c.open_test("reproduce_main")
    p = c.rq3_path("rq3_results.csv"); p.write_text("x")
    with pytest.raises(TestAccessDenied):
        c.rq3_path("../../escape.csv")
    with pytest.raises(TestAccessDenied):
        c.finish("rq3", ["test_metrics.json"])      # outside reports/rq3
    c.finish("rq3", ["reports/rq3/rq3_results.csv"]); assert c.stage == "RQ3_DONE"
    with pytest.raises(TestAccessDenied):
        c.open_test("rq3")
    c.open_test("reproduce_main")
    # state persists across sessions
    c2 = TestAccessController(out, c.test_path, c.expected); assert c2.stage == "RQ3_DONE"


def test_changed_frozen_artifact_blocks_access(ctl):
    c, out, _ = ctl
    make_frozen_artifacts(out); c.freeze()
    p = out / "thresholds.json"; p.chmod(0o644); p.write_text("tampered")
    with pytest.raises(TestAccessDenied):
        c.open_test("main")


def test_test_file_hash_checked(ctl):
    c, out, test = ctl
    make_frozen_artifacts(out); c.freeze()
    with open(test, "a") as f:
        f.write("\n")
    with pytest.raises(TestAccessDenied):
        c.open_test("main")


def test_frozen_files_read_only(ctl):
    c, out, _ = ctl
    make_frozen_artifacts(out); c.freeze()
    assert not (out / "selected_configs.json").stat().st_mode & 0o222


def test_only_access_module_reads_the_test_file():
    """Static guard: no module other than access.py may read the test file into memory.
    data.py may only hash its bytes (verify_recorded_hashes)."""
    for f in SRC.glob("*.py"):
        text = f.read_text()
        if f.name in ("access.py",):
            continue
        if f.name == "data.py":
            body = text.split("def verify_recorded_hashes")[1].split("\ndef ")[0]
            assert "read_csv" not in body
            assert 'resolve(cfg, "test_file")' not in text.split("def load_training_data")[1].split("pd.read_csv")[1]
            continue
        assert "test_file" not in text, f.name
        assert not re.search(r"test_(un)?scaled", text), f.name
