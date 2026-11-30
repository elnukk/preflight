import json
import sys

from preflight_mcp import study
from preflight_mcp.adapters import MockAdapter
from preflight_mcp.verify import compare, verify, within

SCRIPT = """
import json, os, sys
from pathlib import Path
scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
n = int(os.environ.get("PREFLIGHT_SUBSET", 100))
print(f"[preflight] total_items=100 epochs=1")
for i in range(1, 6):
    print(f"[preflight] step={i} items={i * n // 5}", flush=True)
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps({"acc": 0.9 * scale, "nested": {"loss": 0.1}}))
"""


def project(tmp_path):
    (tmp_path / "train.py").write_text(SCRIPT)
    study.update(tmp_path, name="t", outputs=[{"path": "results/metrics.json",
                                                "metrics": {"acc": {"abs": 0.01}, "nested.loss": {"rel": 0.05}}}])
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "metrics.json").write_text('{"acc": 0.5}')
    return tmp_path


def run(tmp_path, candidate_arg):
    root = project(tmp_path)
    py = sys.executable
    return verify(root, study.load(root), f"{py} train.py", f"{py} train.py {candidate_arg}", str(root), 50, 30,
                  MockAdapter(), noise_check=True)


def test_within():
    assert within(1.0, 1.005, {"abs": 0.01}) and not within(1.0, 1.02, {"abs": 0.01})
    assert within(10.0, 10.4, {"rel": 0.05}) and not within(10.0, 11.0, {"rel": 0.05})


def test_pass_and_restore(tmp_path):
    r = run(tmp_path, "1.005")
    assert r["verdict"] == "pass", r
    assert {m["status"] for m in r["metrics"]} == {"within_tolerance"}
    assert json.loads((tmp_path / "results" / "metrics.json").read_text()) == {"acc": 0.5}  # original restored


def test_fail(tmp_path):
    r = run(tmp_path, "0.5")
    assert r["verdict"] == "fail"
    acc = next(m for m in r["metrics"] if m["metric"].endswith(":acc"))
    assert acc["status"] == "outside_tolerance"


def test_inconclusive_when_candidate_crashes(tmp_path):
    r = run(tmp_path, "not-a-number")
    assert r["verdict"] == "inconclusive"


def test_not_verifiable_without_outputs(tmp_path):
    study.update(tmp_path, name="t")
    r = verify(tmp_path, study.load(tmp_path), "true", "true", str(tmp_path), 10, 5, MockAdapter())
    assert r["verdict"] == "not_verifiable"


def test_missing_metric():
    outputs = [{"path": "m.json", "metrics": {"acc": {"abs": 0.1}}}]
    rows = compare({"m.json:acc": 1.0}, {"m.json:acc": None}, outputs)
    assert rows[0]["status"] == "missing"
