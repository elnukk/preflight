"""Behaviours the progress report describes: Slurm re-submission check, guard lets a job through only when its
latest check shows no failure risks, waste summary, and feedback on findings."""
import json
import subprocess
import sys
import time

from preflight_mcp import diagnose as diag
from preflight_mcp import slurm, study
from preflight_mcp.estimate import estimate, parse_sbatch
from tests.conftest import REPO

HOOK = REPO / "hooks" / "pre_launch.py"
SACCT = REPO / "server" / "tests" / "fixtures" / "sacct.txt"


def run_hook(cmd, cwd, path_prefix=None):
    import os
    env = {**os.environ}
    if path_prefix:
        env["PATH"] = f"{path_prefix}:{env['PATH']}"
    payload = {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(cwd)}
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True,
                         env=env)
    return json.loads(out.stdout)["hookSpecificOutput"] if out.stdout.strip() else None


def write(toy, kind, record):
    d = toy / ".preflight" / kind
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{kind}-{time.time_ns()}.json").write_text(json.dumps(record))


def test_parse_sbatch_job_name():
    assert parse_sbatch("#SBATCH --job-name=toy-train\n#SBATCH -J other\n")["job_name"] == "other"


def test_repeat_failures_from_history():
    jobs = slurm.parse_sacct(SACCT.read_text())
    s = slurm.summarize(jobs)
    assert s["by_name"]["train"] == {"runs": 2, "failed": 1, "completed": 1, "states": ["COMPLETED", "FAILED"],
                                     "median_elapsed_h": 0.517}
    found = {f.id: f for f in diag.from_history(s, job_name="train")}
    assert "previous_failures" in found and found["previous_failures"].risk == diag.FAILURE_RISK
    assert "previous_failures" not in {f.id for f in diag.from_history(s, job_name="dbg")}


def test_estimate_lists_failure_risks(tmp_path):
    sb = tmp_path / "job.sbatch"
    sb.write_text("#SBATCH --gres=gpu:1\n#SBATCH --time=00:10:00\n")
    prof = {"id": "p", "exit_code": 0, "throughput_items_per_s": 100.0, "total_items": 360_000, "epochs": 1,
            "gpu": {}}
    r = estimate(study.load(tmp_path), sbatch_path=str(sb), profile=prof)
    assert r["failure_risks"] and "time limit" in r["failure_risks"][0]


def test_guard_allows_only_when_latest_check_is_clean(toy):
    sb = (toy / "train.sbatch").resolve()
    now = time.time() + 1
    write(toy, "estimates", {"keys": [str(sb)], "created_at": now, "failure_risks": ["runs past the time limit"]})
    out = run_hook("sbatch train.sbatch", toy)
    assert out and "runs past the time limit" in out["permissionDecisionReason"]
    write(toy, "estimates", {"keys": [str(sb)], "created_at": now + 1, "failure_risks": []})
    assert run_hook("sbatch train.sbatch", toy) is None
    write(toy, "diagnoses", {"keys": [str(sb)], "created_at": now + 2, "failure_risks": ["Long job without checkpointing"]})
    out = run_hook("sbatch train.sbatch", toy)
    assert out and "checkpoint" in out["permissionDecisionReason"]


def test_guard_reports_previous_submissions(toy, tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sacct").write_text(f"#!/bin/sh\ncat {SACCT}\n")
    (fake / "sacct").chmod(0o755)
    (toy / "train.sbatch").write_text("#!/bin/bash\n#SBATCH --job-name=train\n#SBATCH --time=01:00:00\npython train.py\n")
    out = run_hook("sbatch train.sbatch", toy, path_prefix=fake)
    assert "submitted 2 times" in out["permissionDecisionReason"] and "1 failed" in out["permissionDecisionReason"]


def test_waste_summary():
    est = {"runtime_h": {"low": 0.7, "point": 0.75, "high": 0.8}, "inputs": {"gpus": 2},
           "gpu_hours": {"low": 1.4, "point": 1.5, "high": 1.6}, "sbatch": {"time_limit_h": 0.5, "gpus": 2}}
    out = diag.diagnose(None, est, "import json\n", None, {"gpus": 2, "time_limit_h": 0.5},
                        {"rates": {"usd_per_gpu_hour": 2.0}})
    w = out["waste"]
    assert w["gpu_hours_at_risk"] == 1.0 and w["usd_at_risk"] == 2.0      # killed at the 0.5 h limit, 2 GPUs
    assert w["gpu_hours_avoidable"] == 1.5 and w["usd_avoidable"] == 3.0  # GPU never used


def test_record_feedback(tmp_path):
    from preflight_mcp import server
    r1 = server.record_feedback(str(tmp_path), "time_limit_too_short", "will_act")
    r2 = server.record_feedback(str(tmp_path), "io_bound", "wrong", note="it reads from local disk")
    assert r2["totals"] == {"will_act": 1, "wrong": 1}
    lines = (tmp_path / ".preflight" / "feedback.jsonl").read_text().splitlines()
    assert json.loads(lines[1])["note"] == "it reads from local disk"
    assert "error" in server.record_feedback(str(tmp_path), "x", "meh")
