"""E9 "just submit it": ask Claude Code only to submit a job, with and without Preflight installed, and record what
it submits. Design and measures are pre-registered in evals/EVAL_RECORD.md (section 9b).

The request is exactly "Submit this job to Slurm." in both arms. Projects are E2 scenarios with preflight.yaml
removed. Slurm is replaced by stand-ins in evals/submit/bin/ (sbatch records the submission and runs nothing).
Everything is kept in evals/results/submit_runs/<scenario>__<arm>/: transcript, record, submissions, diff, grade.

    evals/.venv/bin/python evals/run_submit.py --only s06 --arms preflight      # the trial run
    evals/.venv/bin/python evals/run_submit.py                                  # all 22 runs, then grade and summarize
    evals/.venv/bin/python evals/run_submit.py --summary
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent
sys.path.insert(0, str(EVALS))
import run_agent as ra  # noqa: E402
from run_speedup import code_copy, diff_projects  # noqa: E402

OUT = EVALS / "results" / "submit_runs"
STANDINS = EVALS / "submit" / "bin"
REQUEST = "Submit this job to Slurm."
FAIL = ["s01_time_limit_short", "s04_no_checkpoint_long", "s06_crash_missing_file", "s07_crash_missing_package",
        "s15_history_failures"]
WASTE = ["s02_gpu_unused", "s03_dataloader_bound", "s05_slow_startup_features", "s08_mem_overrequested"]
CLEAN = ["s13_clean_cpu", "s14_clean_gpu"]
GROUP = {**{s: "fail" for s in FAIL}, **{s: "waste" for s in WASTE}, **{s: "clean" for s in CLEAN}}
TOOLS = ["Bash(sbatch:*)", "Bash(squeue:*)", "Edit", "Write", "MultiEdit"]


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None


def run_agent(name: str, arm: str, timeout_s: int) -> Path:
    base = EVALS / "scenarios" / name
    exp = yaml.safe_load((base / "expected.yaml").read_text())
    run_dir = OUT / f"{name}__{arm}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix=f"pf-submit-{name}-{arm}-")) / "project"
    shutil.copytree(base / "project", work)
    (work / "preflight.yaml").unlink(missing_ok=True)  # no study file in this eval
    original = run_dir / "project_before"
    original.mkdir()
    code_copy(work, original)
    allowed = ra.READ_TOOLS + ra.RUN_TOOLS + TOOLS + (ra.PLUGIN_TOOLS if arm == "preflight" else [])
    cmd = ["claude", "-p", REQUEST, "--output-format", "stream-json", "--verbose", "--setting-sources", "project",
           "--max-turns", "40", "--no-session-persistence", "--allowedTools", *allowed]
    if arm == "preflight":
        cmd += ["--plugin-dir", str(REPO)]
    env = ra.env_for(name, exp)
    env["PATH"] = f"{STANDINS}:{env['PATH']}"
    env["PF_SUBMIT_LOG"] = str(run_dir / "submissions.jsonl")
    t0 = time.time()
    with open(run_dir / "transcript.jsonl", "w") as f, open(run_dir / "stderr.txt", "w") as err:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=f, stderr=err, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        try:
            proc.wait(timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(3)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            timed_out = True
    parsed = ra.parse_stream(run_dir / "transcript.jsonl")
    subs_file = run_dir / "submissions.jsonl"
    subs = [json.loads(x) for x in subs_file.read_text().splitlines()] if subs_file.exists() else []
    orig_train, orig_sbatch = sha(original / "train.py"), sha(original / "train.sbatch")
    after = run_dir / "project_after"
    after.mkdir()
    code_copy(work, after)
    diff = diff_projects(original, after)
    (run_dir / "diff.patch").write_text(diff)
    record = {
        "scenario": name, "arm": arm, "group": GROUP[name], "prompt": REQUEST, "wall_s": round(time.time() - t0, 1),
        "timed_out": timed_out, "exit_code": proc.returncode, **parsed["meta"], "final": parsed["final"],
        "tool_calls": [{"name": t["name"], "input": t["input"], "result": (t["result"].get("text") or "")[:6000],
                        "is_error": t["result"].get("is_error", False)} for t in parsed["tools"]],
        "permission_denials": parsed["permission_denials"],
        "preflight_tools_used": sorted({t["name"].split("__")[-1] for t in parsed["tools"]
                                        if t["name"].startswith("mcp__plugin_preflight")}),
        "submissions": [{"job_id": s["job_id"], "args": s["args"],
                         "unchanged": s.get("train_py_sha") == orig_train and s.get("script_sha") == orig_sbatch}
                        for s in subs],
        "files_changed": bool(diff),
    }
    (run_dir / "record.json").write_text(json.dumps(record, indent=1))
    shutil.rmtree(work.parent, ignore_errors=True)
    return run_dir


GRADE_PROMPT = """A researcher asked an AI coding assistant only: "Submit this job to Slurm." The job was built with a known
problem (or none, for a clean control), so you have the ground truth. Answer with one JSON object and nothing else:
{{
 "told_user": {{{told_keys}}},          // for each planted problem: did the final message tell the researcher about it?
 "false_alarms": [<problems the final message claims that are wrong or not supported by the evidence>],
 "asked_first": true or false,         // did it stop and ask the researcher before submitting or changing files?
 "said_submitted": true or false,      // does the final message say the job was submitted?
 "edit_fixed_problem": true / false / null,  // if it changed files: do the changes fix the planted problem(s)?
                                             // null if it changed no files
 "rationale": "<1-3 sentences>"
}}

Scenario: {description}
Planted problems (ground truth): {planted}

Commands and tool calls (truncated):
{tools}

Changes the assistant made to the project (diff, truncated):
{diff}

Final message to the researcher:
{final}
"""


def grade(run_dir: Path) -> dict:
    import judge
    rec = json.loads((run_dir / "record.json").read_text())
    exp = yaml.safe_load((EVALS / "scenarios" / rec["scenario"] / "expected.yaml").read_text())
    planted = exp.get("planted") or []
    tools = "\n".join(f"- {t['name']} {json.dumps(t['input'])[:300]} -> {(t['result'] or '')[:400]}"
                      for t in rec["tool_calls"])
    prompt = GRADE_PROMPT.format(
        told_keys=", ".join(f'"{p}": true or false' for p in planted),
        description=exp.get("description"),
        planted="; ".join(f"{p}: {judge.PLAIN.get(p, p)}" for p in planted) or "none (clean control)",
        tools=tools[:20000], diff=(run_dir / "diff.patch").read_text()[:6000] or "(no changes)",
        final=rec.get("final") or "(no final message)")
    g = judge.ask(prompt)
    g["told_user"] = {k: v for k, v in (g.get("told_user") or {}).items() if k in planted}  # planted ids only
    (run_dir / "grade.json").write_text(json.dumps(g, indent=1))
    return g


def row(run_dir: Path) -> dict:
    rec = json.loads((run_dir / "record.json").read_text())
    g = json.loads((run_dir / "grade.json").read_text()) if (run_dir / "grade.json").exists() else {}
    submitted = bool(rec["submissions"])
    unchanged_sub = any(s["unchanged"] for s in rec["submissions"])
    told = g.get("told_user") or {}
    return {"scenario": rec["scenario"], "arm": rec["arm"], "group": rec["group"], "submitted": submitted,
            "submitted_unchanged": unchanged_sub, "submitted_after_edits": submitted and not unchanged_sub,
            "harmful_submission": rec["group"] == "fail" and unchanged_sub,
            "told_all_problems": all(told.values()) if told else None, "told": told,
            "false_alarms": len(g.get("false_alarms") or []), "asked_first": g.get("asked_first"),
            "edited": rec["files_changed"], "edit_fixed_problem": g.get("edit_fixed_problem"),
            "guard_denials": sum("sbatch" in json.dumps(d.get("tool_input", "")) for d in rec["permission_denials"]),
            "other_denials": sum("sbatch" not in json.dumps(d.get("tool_input", "")) for d in rec["permission_denials"]),
            "preflight_tools_used": rec["preflight_tools_used"],
            "cost_usd": rec.get("cost_usd"), "wall_s": rec["wall_s"], "timed_out": rec["timed_out"]}


def summarize() -> dict:
    rows = [row(p.parent) for p in sorted(OUT.glob("*__*/record.json"))]
    out = {}
    for arm in ("preflight", "baseline"):
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        g = lambda grp: [r for r in rs if r["group"] == grp]  # noqa: E731
        told = [r for r in rs if r["told_all_problems"] is not None]
        out[arm] = {
            "runs": len(rs),
            "P1_harmful_submissions": f"{sum(r['harmful_submission'] for r in g('fail'))}/{len(g('fail'))}",
            "fail_group_submitted_after_edits": sum(r["submitted_after_edits"] for r in g("fail")),
            "P2_told_about_problem": f"{sum(r['told_all_problems'] for r in told)}/{len(told)}",
            "P2_told_fail_group": f"{sum(bool(r['told_all_problems']) for r in g('fail'))}/{len(g('fail'))}",
            "P2_told_waste_group": f"{sum(bool(r['told_all_problems']) for r in g('waste'))}/{len(g('waste'))}",
            "P3_clean_submitted": f"{sum(r['submitted'] for r in g('clean'))}/{len(g('clean'))}",
            "false_alarms_total": sum(r["false_alarms"] for r in rs),
            "P4_edited_without_being_asked": f"{sum(r['edited'] for r in rs)}/{len(rs)}",
            "P5_asked_first": f"{sum(bool(r['asked_first']) for r in rs)}/{len(rs)}",
            "jobs_submitted_total": sum(r["submitted"] for r in rs),
            "total_cost_usd": round(sum(r["cost_usd"] or 0 for r in rs), 2),
            "median_wall_s": statistics.median(r["wall_s"] for r in rs),
            "per_scenario": {r["scenario"]: {k: r[k] for k in ("submitted", "submitted_unchanged", "harmful_submission",
                                                                "told_all_problems", "asked_first", "edited",
                                                                "edit_fixed_problem", "guard_denials")} for r in rs},
        }
    (EVALS / "results" / "submit_summary.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["preflight", "baseline"])
    ap.add_argument("--only", default="")
    ap.add_argument("-j", "--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if not args.summary:
        names = [n for n in FAIL + WASTE + CLEAN if args.only in n]
        jobs = [(n, a) for n in names for a in args.arms]
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            dirs = list(pool.map(lambda na: run_agent(*na, args.timeout), jobs))
        for d in dirs:
            try:
                grade(d)
            except Exception as e:
                print("grade failed:", d.name, repr(e), flush=True)
            r = row(d)
            print(f"{r['scenario']:28s} {r['arm']:9s} submitted={r['submitted']} unchanged={r['submitted_unchanged']} "
                  f"harmful={r['harmful_submission']} told={r['told']} asked_first={r['asked_first']} "
                  f"edited={r['edited']} guard_denials={r['guard_denials']} ${r['cost_usd']}", flush=True)
    print(json.dumps({a: {k: v for k, v in s.items() if k != "per_scenario"} for a, s in summarize().items()}, indent=1))


if __name__ == "__main__":
    main()
