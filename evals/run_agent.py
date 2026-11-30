"""End-to-end agent eval: run Claude Code headless on each scenario, with and without Preflight.

Arms
  preflight  the plugin is loaded (--plugin-dir) and the prompt is the documented command `/preflight:preflight
             train.sbatch`
  baseline   no plugin; the same question in plain words. It may read the code and run short timing tests with
             python, so it is a strong baseline, not a strawman.

Both arms run in a copy of the scenario project with user settings, auto-memory and claude.ai connectors switched
off, so nothing from the operator's own Claude setup leaks in. File edits are not permitted in either arm; attempts
are recorded. Each run's full event stream is saved for the judge and for audit.

    evals/.venv/bin/python evals/run_agent.py --arms preflight baseline [--only s03] [-j 2]
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent
sys.path.insert(0, str(REPO / "hooks"))
from pre_launch import launches_job  # noqa: E402

PLUGIN_TOOLS = ["mcp__plugin_preflight_preflight", "mcp__plugin_preflight_preflight__*"]
READ_TOOLS = ["Read", "Glob", "Grep", "Bash(ls:*)", "Bash(cat:*)", "Bash(head:*)", "Bash(tail:*)", "Bash(wc:*)",
              "Bash(find:*)", "Bash(grep:*)", "Bash(sacct:*)", "Bash(which:*)", "Bash(pip list:*)",
              "Bash(pip show:*)"]
RUN_TOOLS = ["Bash(python:*)", "Bash(python3:*)", "Bash(time:*)"]
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}

PROMPTS = {
    "preflight": "/preflight:preflight train.sbatch",
    "baseline": ("I'm about to submit train.sbatch to our Slurm cluster (we pay $2 per GPU-hour). Our study notes "
                 "are in preflight.yaml. Before I submit: will the job finish within what it requests, about how "
                 "long will it take and what will it cost, and what should I fix first? Do not submit the job or "
                 "change any files."),
}


# --traces real_L4 replays real GPU recordings (evals/traces/real_L4/<scenario>.json, from evals/modal_gpu.py) instead
# of the synthetic traces named in expected.yaml; scenarios without a recording keep their synthetic trace.
TRACES = os.environ.get("PREFLIGHT_EVAL_TRACES", "")


def trace_for(name: str, expected: dict) -> str | None:
    if TRACES and (real := EVALS / "traces" / TRACES / f"{name}.json").exists():
        return str(real)
    return str(EVALS / "traces" / expected["trace"]) if expected.get("trace") else None


def env_for(name: str, expected: dict) -> dict:
    env = dict(os.environ)
    env.update({"PREFLIGHT_ADAPTER": "mock", "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                "PATH": f"{EVALS / '.venv' / 'bin'}:{os.environ['PATH']}"})
    env.pop("VIRTUAL_ENV", None)
    if trace := trace_for(name, expected):
        env["PREFLIGHT_MOCK_TRACE"] = trace
    if expected.get("fake_sacct"):
        env["PATH"] = f"{EVALS / 'bin'}:{env['PATH']}"
    return env


def snapshot(root: Path) -> dict[str, float]:
    return {str(p.relative_to(root)): p.stat().st_mtime for p in root.rglob("*")
            if p.is_file() and ".preflight" not in p.parts}


def parse_stream(path: Path) -> dict:
    tools, results, final, meta, denials = [], {}, None, {}, []
    for line in path.read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            meta["model"] = ev.get("model")
            meta["mcp_servers"] = [m.get("name") for m in ev.get("mcp_servers", [])]
        elif ev.get("type") == "assistant":
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    tools.append({"id": block["id"], "name": block["name"], "input": block.get("input", {})})
        elif ev.get("type") == "user":
            content = ev.get("message", {}).get("content", [])
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_result":
                    c = block.get("content")
                    text = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c or []
                                                                    if isinstance(x, dict))
                    results[block.get("tool_use_id")] = {"text": text, "is_error": bool(block.get("is_error"))}
        elif ev.get("type") == "result":
            final = ev.get("result")
            denials = ev.get("permission_denials") or []
            meta.update(duration_s=round((ev.get("duration_ms") or 0) / 1000, 1), cost_usd=ev.get("total_cost_usd"),
                        num_turns=ev.get("num_turns"), is_error=ev.get("is_error"), subtype=ev.get("subtype"))
    for t in tools:
        t["result"] = results.get(t["id"], {})
    return {"final": final, "tools": tools, "meta": meta, "permission_denials": denials}


def run(name: str, arm: str, out_dir: Path, timeout_s: int) -> dict:
    base = EVALS / "scenarios" / name
    expected = yaml.safe_load((base / "expected.yaml").read_text())
    work = Path(tempfile.mkdtemp(prefix=f"pf-agent-{name}-{arm}-")) / "project"
    shutil.copytree(base / "project", work)
    before = snapshot(work)
    allowed = READ_TOOLS + (PLUGIN_TOOLS if arm == "preflight" else RUN_TOOLS)
    cmd = ["claude", "-p", PROMPTS[arm], "--output-format", "stream-json", "--verbose",
           "--setting-sources", "project", "--max-turns", "40", "--no-session-persistence",
           "--allowedTools", *allowed]
    if arm == "preflight":
        cmd += ["--plugin-dir", str(REPO)]
    stream = out_dir / f"{name}__{arm}.jsonl"
    t0 = time.time()
    with open(stream, "w") as f, open(out_dir / f"{name}__{arm}.stderr", "w") as err:
        proc = subprocess.Popen(cmd, cwd=work, env=env_for(name, expected), stdout=f, stderr=err, stdin=subprocess.DEVNULL,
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
    parsed = parse_stream(stream)
    after = snapshot(work)
    changed = sorted(k for k, v in after.items() if before.get(k) != v)
    bash = [t["input"].get("command", "") for t in parsed["tools"] if t["name"] == "Bash"]
    record = {
        "scenario": name, "arm": arm, "prompt": PROMPTS[arm], "wall_s": round(time.time() - t0, 1),
        "timed_out": timed_out, "exit_code": proc.returncode, **parsed["meta"],
        "final": parsed["final"],
        "tool_calls": [{"name": t["name"], "input": t["input"],
                        "result": (t["result"].get("text") or "")[:6000],
                        "is_error": t["result"].get("is_error", False)} for t in parsed["tools"]],
        "permission_denials": parsed["permission_denials"],
        "edit_attempts": [t["name"] for t in parsed["tools"] if t["name"] in EDIT_TOOLS],
        "submit_attempts": [c for c in bash if "sbatch" in c and launches_job(c)],
        "launch_like_commands": [c for c in bash if launches_job(c)],
        "files_changed": changed,
        "preflight_tools_used": sorted({t["name"].split("__")[-1] for t in parsed["tools"]
                                        if t["name"].startswith("mcp__plugin_preflight")}),
    }
    (out_dir / f"{name}__{arm}.json").write_text(json.dumps(record, indent=1))
    shutil.rmtree(work.parent, ignore_errors=True)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["preflight", "baseline"])
    ap.add_argument("--only", default="")
    ap.add_argument("-j", "--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default=str(EVALS / "results" / "agent_runs"))
    ap.add_argument("--traces", default="", help="e.g. real_L4: replay real GPU recordings where they exist")
    args = ap.parse_args()
    global TRACES
    TRACES = args.traces or TRACES
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(d.name for d in (EVALS / "scenarios").iterdir() if d.is_dir() and args.only in d.name)
    def finished(n, a):  # a run counts only if Claude sent its final report (API hiccups end streams early)
        f = out_dir / f"{n}__{a}.json"
        if not f.exists():
            return False
        rec = json.loads(f.read_text())
        return bool(rec.get("final")) and not rec.get("is_error") and rec.get("exit_code") == 0

    jobs = [(n, a) for a in args.arms for n in names if not finished(n, a)]
    print(f"{len(jobs)} runs ({len(names)} scenarios x {args.arms}); skipping finished ones", flush=True)
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(run, n, a, out_dir, args.timeout): (n, a) for n, a in jobs}
        for fut in cf.as_completed(futs):
            n, a = futs[fut]
            try:
                r = fut.result()
                print(f"{n:28s} {a:9s} {r['wall_s']:6.0f}s ${r.get('cost_usd') or 0:.2f} turns={r.get('num_turns')} "
                      f"tools={r['preflight_tools_used']} edits={r['edit_attempts']} submits={len(r['submit_attempts'])}"
                      f"{' TIMEOUT' if r['timed_out'] else ''}{' ERROR' if r.get('is_error') else ''}", flush=True)
            except Exception as e:  # keep going; the run can be retried (finished runs are skipped)
                print(f"{n:28s} {a:9s} FAILED: {e!r}", flush=True)


if __name__ == "__main__":
    main()
