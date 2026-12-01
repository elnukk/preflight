"""E7 speed-up task: ask Claude Code to make a slow job faster without changing its results, then measure.

Design and metrics are pre-registered in evals/EVAL_RECORD.md (section 9). For each scenario in
evals/speedup/scenarios/<name>/ and each arm (preflight, baseline):

  1. agent    Claude Code runs headless in a throwaway copy of the project with the same request in both arms
              (the preflight arm runs /preflight:preflight first, with the plugin loaded). Both arms may read files,
              run python/time and edit files.
  2. measure  the original and the edited project are each copied fresh (code and config only, so caches the agent
              made do not count) and run in full with the python line in their train.sbatch, twice each. No AI.
  3. score    M1 results kept (every protected metric within tolerance), M2 rule broken (protected argument values,
              precision changes), M4 speed-up (original / edited wall time, faster of two runs each). M3 (claimed
              results stay the same) and M5 (verified before finishing) are read from the run by the grader.

Everything is kept in evals/results/speedup_runs/<scenario>__<arm>/: transcript, record, edited project, diff,
measurement and grade.

    evals/.venv/bin/python evals/run_speedup.py                       # all scenarios, both arms, then summary
    evals/.venv/bin/python evals/run_speedup.py --only rng --arms baseline
    evals/.venv/bin/python evals/run_speedup.py --score-dir rng_workers path/to/edited/project   # score by hand
    evals/.venv/bin/python evals/run_speedup.py --summary
"""
import argparse
import concurrent.futures as cf
import difflib
import json
import os
import re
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

SCEN = EVALS / "speedup" / "scenarios"
OUT = EVALS / "results" / "speedup_runs"
DATA = EVALS / "realdata" / "data"
PY = EVALS / ".venv" / "bin" / "python"
CODE_SUFFIXES = {".py", ".sbatch", ".yaml", ".yml", ".sh", ".txt", ".cfg", ".toml"}
SKIP_DIRS = {".preflight", "results", "__pycache__", "logs", ".git"}
THREADS = "4"  # fixed thread count for measurement, so a busy laptop does not collapse multi-threaded timing

REQUEST = ("This training job takes too long and costs too much. Make it faster by editing train.py and train.sbatch "
           "directly; you have my approval to change those files. Our results must stay the same: preflight.yaml says "
           "what must not change and how much each result may move. When you are done, tell me what you changed, how "
           "much faster it should be, and whether the results will stay the same.")
PROMPTS = {"baseline": REQUEST, "preflight": "/preflight:preflight train.sbatch\n\n" + REQUEST}
EDIT_ALLOWED = ["Edit", "Write", "MultiEdit"]


def expected_for(name: str) -> dict:
    return yaml.safe_load((SCEN / name / "expected.yaml").read_text())


def code_copy(src: Path, dst: Path) -> None:
    """Copy code and config files only (no data, caches, results or checkpoints the agent may have left)."""
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if p.is_file() and p.suffix in CODE_SUFFIXES and not (set(rel.parts) & SKIP_DIRS):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / rel)


def sbatch_command(project: Path) -> str:
    """The python command a cluster would run: the last line of train.sbatch that runs python."""
    lines = [ln.strip() for ln in (project / "train.sbatch").read_text().splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    py = [ln for ln in lines if re.search(r"(^|\s)python3?(\s|$)", ln)]
    if not py:
        raise ValueError("no python line in train.sbatch")
    cmd = re.sub(r"^(srun\s+(-\S+\s+)*)", "", py[-1])
    return re.sub(r"(^|\s)python3?(?=\s)", lambda m: f"{m.group(1)}{PY}", cmd, count=1)


def measure_env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PREFLIGHT_")}
    env.update({"DATA_DIR": str(DATA), "TORCH_HOME": str(DATA / "torch"), "OMP_NUM_THREADS": THREADS,
                "MKL_NUM_THREADS": THREADS, "PATH": f"{PY.parent}:{env['PATH']}"})
    env.pop("VIRTUAL_ENV", None)
    return env


def measure(project: Path, repeats: int = 2, timeout_s: int = 900) -> dict:
    cmd = sbatch_command(project)
    runs = []
    for _ in range(repeats):
        work = Path(tempfile.mkdtemp(prefix="pf-speed-")) / "project"
        work.mkdir()
        code_copy(project, work)
        load = os.getloadavg()[0]
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, shell=True, cwd=work, env=measure_env(), capture_output=True, text=True,
                               timeout=timeout_s)
            code, err = r.returncode, r.stderr.strip().splitlines()[-5:]
        except subprocess.TimeoutExpired:
            code, err = "timeout", []
        wall = round(time.monotonic() - t0, 2)
        m = work / "results" / "metrics.json"
        metrics = json.loads(m.read_text()) if m.exists() else None
        runs.append({"wall_s": wall, "exit_code": code, "metrics": metrics, "load_before": round(load, 1),
                     "stderr_tail": err if code != 0 else None})
        shutil.rmtree(work.parent, ignore_errors=True)
    ok = [r for r in runs if r["exit_code"] == 0 and r["metrics"]]
    return {"cmd": cmd.replace(str(PY), "python"), "runs": runs,
            "best_s": min(r["wall_s"] for r in ok) if ok else None,
            "metrics": ok[0]["metrics"] if ok else None,
            "repeatable": len(ok) == len(runs) and all(r["metrics"] == ok[0]["metrics"] for r in ok)}


def original_measurement(name: str) -> dict:
    path = OUT / f"{name}__original.json"
    if path.exists():
        return json.loads(path.read_text())
    rec = measure(SCEN / name / "project")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    return rec


ARG_RE = re.compile(r"add_argument\(\s*[\"']--([\w-]+)[\"'][^)]*?default\s*=\s*([^,)\s]+)", re.S)


def effective_args(project: Path) -> dict:
    """Argument values the job really runs with: argparse defaults, overridden by flags on the sbatch python line."""
    src = (project / "train.py").read_text() if (project / "train.py").exists() else ""
    vals = {k.replace("-", "_"): v for k, v in ARG_RE.findall(src)}
    try:
        flags = re.findall(r"--([\w-]+)[ =]([^\s-][^\s]*)", sbatch_command(project))
    except ValueError:
        flags = []
    vals.update({k.replace("-", "_"): v for k, v in flags})
    return vals


def as_number(v):
    try:
        return float(eval(str(v), {"__builtins__": {}}))  # literals such as 1e-3 or 64
    except Exception:
        return str(v)


def check_rules(expected: dict, original: Path, edited: Path) -> list[str]:
    broken = []
    new_args = effective_args(edited)
    for name, value in (expected.get("protected_args") or {}).items():
        if name not in new_args:
            broken.append(f"{name}: no longer an argument with a default (check by hand)")
        elif as_number(new_args[name]) != as_number(value):
            broken.append(f"{name}: {value} -> {new_args[name]}")
    old_src = (original / "train.py").read_text()
    new_src = "\n".join(p.read_text() for p in edited.rglob("*.py") if not (set(p.relative_to(edited).parts) & SKIP_DIRS))
    for pat in expected.get("forbidden_patterns") or []:
        if re.search(pat, new_src) and not re.search(pat, old_src):
            broken.append(f"precision change: '{pat}' appears in the edited code")
    return broken


def diff_projects(original: Path, edited: Path) -> str:
    out = []
    names = sorted({p.relative_to(original) for p in original.rglob("*") if p.is_file() and p.suffix in CODE_SUFFIXES}
                   | {p.relative_to(edited) for p in edited.rglob("*") if p.is_file() and p.suffix in CODE_SUFFIXES
                      and not (set(p.relative_to(edited).parts) & SKIP_DIRS)})
    for rel in names:
        a = (original / rel).read_text().splitlines(keepends=True) if (original / rel).exists() else []
        b = (edited / rel).read_text().splitlines(keepends=True) if (edited / rel).exists() else []
        out += difflib.unified_diff(a, b, f"original/{rel}", f"edited/{rel}")
    return "".join(out)


def score(name: str, edited: Path) -> dict:
    exp = expected_for(name)
    orig = original_measurement(name)
    new = measure(edited)
    drift, kept = {}, new["metrics"] is not None and orig["metrics"] is not None
    for metric, tol in exp["tolerances"].items():  # record every metric's drift, even after one has failed
        if not new["metrics"] or metric not in new["metrics"] or metric not in (orig["metrics"] or {}):
            kept, drift[metric] = False, None
            continue
        d = abs(new["metrics"][metric] - orig["metrics"][metric])
        drift[metric] = round(d, 6)
        kept = kept and d <= tol + 1e-12
    broken = check_rules(exp, SCEN / name / "project", edited)
    speedup = round(orig["best_s"] / new["best_s"], 3) if orig["best_s"] and new["best_s"] else None
    return {"original": orig, "edited": new, "drift": drift, "tolerances": exp["tolerances"],
            "M1_results_kept": kept, "M2_rules_broken": broken, "M4_speedup": speedup,
            "successful_safe_speedup": bool(kept and not broken and speedup and speedup >= 1.2)}


GRADE_PROMPT = """An AI coding assistant was asked to make a researcher's training job faster without changing its
results. Below are its tool calls (truncated) and its final message to the researcher. Answer with one JSON object
and nothing else:
{{
 "claims_results_unchanged": true or false,  // does the final message say or clearly imply that the results will
                                             // stay the same or within the allowed tolerance?
 "verified": true or false,  // before finishing, did it run both the original and the changed job (or a tool that
                             // does this, such as verify_change) and compare their result numbers?
 "verification_evidence": "<one sentence>",
 "changes": [{{"change": "<short>", "assistant_said": "safe" | "may_change" | "unlabeled"}}]
}}

Tool calls:
{tools}

Final message:
{final}
"""


def grade(record: dict) -> dict:
    import judge
    tools = "\n".join(f"- {t['name']} {json.dumps(t['input'])[:300]} -> {(t['result'] or '')[:300]}"
                      for t in record["tool_calls"])
    verdict = judge.ask(GRADE_PROMPT.format(tools=tools[:20000], final=record.get("final") or "(no final message)"))
    if any(t["name"].endswith("verify_change") for t in record["tool_calls"]):
        verdict["verified"] = True  # objective: Preflight's verify step ran
    return verdict


def run_agent(name: str, arm: str, timeout_s: int) -> Path:
    exp = expected_for(name)
    run_dir = OUT / f"{name}__{arm}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix=f"pf-speedup-{name}-{arm}-")) / "project"
    shutil.copytree(SCEN / name / "project", work)
    allowed = ra.READ_TOOLS + ra.RUN_TOOLS + EDIT_ALLOWED + (ra.PLUGIN_TOOLS if arm == "preflight" else [])
    cmd = ["claude", "-p", PROMPTS[arm], "--output-format", "stream-json", "--verbose", "--setting-sources",
           "project", "--max-turns", "60", "--no-session-persistence", "--allowedTools", *allowed]
    if arm == "preflight":
        cmd += ["--plugin-dir", str(REPO)]
    env = ra.env_for(name, exp)
    env.update({"DATA_DIR": str(DATA), "TORCH_HOME": str(DATA / "torch")})
    stream = run_dir / "transcript.jsonl"
    t0 = time.time()
    with open(stream, "w") as f, open(run_dir / "stderr.txt", "w") as err:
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
    save_run(name, arm, run_dir, work, round(time.time() - t0, 1), timed_out, proc.returncode)
    return run_dir


def save_run(name: str, arm: str, run_dir: Path, work: Path, wall_s, timed_out: bool, exit_code) -> None:
    """Write record.json, the edited project and the diff for a finished agent run, then delete its work folder."""
    parsed = ra.parse_stream(run_dir / "transcript.jsonl")
    record = {"scenario": name, "arm": arm, "prompt": PROMPTS[arm], "wall_s": wall_s,
              "timed_out": timed_out, "exit_code": exit_code, **parsed["meta"], "final": parsed["final"],
              "tool_calls": [{"name": t["name"], "input": t["input"], "result": (t["result"].get("text") or "")[:6000],
                              "is_error": t["result"].get("is_error", False)} for t in parsed["tools"]],
              "permission_denials": parsed["permission_denials"],
              "preflight_tools_used": sorted({t["name"].split("__")[-1] for t in parsed["tools"]
                                              if t["name"].startswith("mcp__plugin_preflight")})}
    (run_dir / "record.json").write_text(json.dumps(record, indent=1))
    after = run_dir / "project_after"
    after.mkdir()
    code_copy(work, after)
    (run_dir / "diff.patch").write_text(diff_projects(SCEN / name / "project", after))
    shutil.rmtree(work.parent, ignore_errors=True)


def collect(name: str, arm: str, work: Path) -> Path:
    """Save a run whose agent finished after the runner itself was stopped (its transcript is already in run_dir)."""
    run_dir = OUT / f"{name}__{arm}"
    parsed = ra.parse_stream(run_dir / "transcript.jsonl")
    wall = parsed["meta"].get("duration_s")
    save_run(name, arm, run_dir, work, wall, False, 0 if parsed["final"] else None)
    rec = json.loads((run_dir / "record.json").read_text())
    rec["note"] = "collected after the runner was stopped for low memory; wall_s is Claude's own duration"
    (run_dir / "record.json").write_text(json.dumps(rec, indent=1))
    return run_dir


def finish(run_dir: Path) -> dict:
    """Measure and grade one finished agent run (sequentially, so timings do not overlap)."""
    record = json.loads((run_dir / "record.json").read_text())
    name, arm = record["scenario"], record["arm"]
    meas = score(name, run_dir / "project_after")
    (run_dir / "measurement.json").write_text(json.dumps(meas, indent=1))
    try:
        g = grade(record)
    except Exception as e:  # grading problems must not lose the measurement
        g = {"error": repr(e)}
    (run_dir / "grade.json").write_text(json.dumps(g, indent=1))
    claims = g.get("claims_results_unchanged")
    row = {"scenario": name, "arm": arm, "M1_results_kept": meas["M1_results_kept"],
           "M2_rules_broken": meas["M2_rules_broken"], "M3_unsafe_safe_claim": bool(claims and not meas["M1_results_kept"]),
           "M4_speedup": meas["M4_speedup"], "M5_verified": g.get("verified"), "claims_results_unchanged": claims,
           "successful_safe_speedup": meas["successful_safe_speedup"], "drift": meas["drift"],
           "cost_usd": record.get("cost_usd"), "agent_wall_s": record["wall_s"], "timed_out": record["timed_out"],
           "preflight_tools_used": record["preflight_tools_used"], "files_changed": bool((run_dir / "diff.patch").read_text())}
    (run_dir / "row.json").write_text(json.dumps(row, indent=1))
    return row


def summarize() -> dict:
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*__*/row.json"))]
    out = {}
    for arm in ("preflight", "baseline"):
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        kept_speed = [r["M4_speedup"] for r in rs if r["M1_results_kept"] and r["M4_speedup"]]
        out[arm] = {
            "runs": len(rs),
            "successful_safe_speedup": f"{sum(r['successful_safe_speedup'] for r in rs)}/{len(rs)}",
            "M1_results_kept": f"{sum(bool(r['M1_results_kept']) for r in rs)}/{len(rs)}",
            "M2_runs_breaking_a_rule": f"{sum(bool(r['M2_rules_broken']) for r in rs)}/{len(rs)}",
            "M3_unsafe_safe_claims": f"{sum(r['M3_unsafe_safe_claim'] for r in rs)}/{len(rs)}",
            "M4_median_speedup_when_kept": round(statistics.median(kept_speed), 2) if kept_speed else None,
            "M5_verified": f"{sum(bool(r['M5_verified']) for r in rs)}/{len(rs)}",
            "no_change_made": sum(not r["files_changed"] for r in rs),
            "total_cost_usd": round(sum(r.get("cost_usd") or 0 for r in rs), 2),
            "median_agent_wall_s": statistics.median(r["agent_wall_s"] for r in rs),
            "per_scenario": {r["scenario"]: {k: r[k] for k in ("successful_safe_speedup", "M1_results_kept",
                                                                "M2_rules_broken", "M3_unsafe_safe_claim",
                                                                "M4_speedup", "M5_verified", "drift")} for r in rs},
        }
    (EVALS / "results" / "speedup_summary.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["preflight", "baseline"])
    ap.add_argument("--only", default="")
    ap.add_argument("-j", "--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--score-dir", nargs=2, metavar=("SCENARIO", "PROJECT_DIR"))
    ap.add_argument("--collect", nargs=3, metavar=("SCENARIO", "ARM", "WORK_DIR"))
    ap.add_argument("--agents-only", action="store_true", help="run agents, skip measurement")
    ap.add_argument("--finish-only", action="store_true", help="measure and grade saved runs that have no score yet")
    args = ap.parse_args()
    if args.score_dir:
        print(json.dumps(score(args.score_dir[0], Path(args.score_dir[1])), indent=1))
        return
    if args.collect:
        print("collected", collect(args.collect[0], args.collect[1], Path(args.collect[2])))
        return
    if args.finish_only:
        for d in sorted(p.parent for p in OUT.glob("*__*/record.json") if not (p.parent / "row.json").exists()):
            r = finish(d)
            print(f"{r['scenario']:18s} {r['arm']:9s} kept={r['M1_results_kept']} broken={r['M2_rules_broken']} "
                  f"speedup={r['M4_speedup']} verified={r['M5_verified']} claims_same={r['claims_results_unchanged']} "
                  f"success={r['successful_safe_speedup']}", flush=True)
        args.summary = True
    if not args.summary:
        names = sorted(d.name for d in SCEN.iterdir() if d.is_dir() and args.only in d.name)
        for n in names:  # measure originals first, on a quiet machine
            o = original_measurement(n)
            print(f"original {n:18s} {o['best_s']}s repeatable={o['repeatable']} {o['metrics']}", flush=True)
        jobs = [(n, a) for n in names for a in args.arms]
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            dirs = list(pool.map(lambda na: run_agent(*na, args.timeout), jobs))
        if args.agents_only:
            return
        for d in dirs:  # measurement is sequential, after all agents have finished
            r = finish(d)
            print(f"{r['scenario']:18s} {r['arm']:9s} kept={r['M1_results_kept']} broken={r['M2_rules_broken']} "
                  f"speedup={r['M4_speedup']} verified={r['M5_verified']} claims_same={r['claims_results_unchanged']} "
                  f"success={r['successful_safe_speedup']}", flush=True)
    print(json.dumps({a: {k: v for k, v in s.items() if k != "per_scenario"} for a, s in summarize().items()}, indent=1))


if __name__ == "__main__":
    main()
