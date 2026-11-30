"""Deterministic scenario eval: run Preflight's tools (no LLM) on every planted-problem scenario and score detection.

For each scenario in evals/scenarios/<name>/, the project/ folder is copied to a temp dir and the same tool functions
the agent calls are run: profile_run -> estimate_job -> diagnose. Two input modes:

  oracle     estimate_job gets the true full-run size from expected.yaml (what a careful reader of the code would pass)
  heuristic  estimate_job gets nothing; it falls back to what the script printed and argparse defaults (no LLM)

The difference between the two modes is the value of reading the code and launch line, which the agent does.

    evals/.venv/bin/python evals/run_pipeline.py [--only s03] [--out evals/results/pipeline.json]
"""
import argparse
import fnmatch
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent
sys.path.insert(0, str(REPO / "server" / "src"))

from preflight_mcp import server  # noqa: E402


# --traces real_L4 replays real GPU recordings (evals/traces/real_L4/<scenario>.json, from evals/modal_gpu.py) instead
# of the synthetic traces named in expected.yaml; scenarios without a recording keep their synthetic trace.
TRACES = os.environ.get("PREFLIGHT_EVAL_TRACES", "")


def trace_for(name: str, expected: dict) -> str | None:
    if TRACES and (real := EVALS / "traces" / TRACES / f"{name}.json").exists():
        return str(real)
    return str(EVALS / "traces" / expected["trace"]) if expected.get("trace") else None


def scenario_env(name: str, expected: dict) -> dict:
    env = {"PREFLIGHT_ADAPTER": "mock", "PATH": f"{EVALS / '.venv' / 'bin'}:{os.environ['PATH']}"}
    if trace := trace_for(name, expected):
        env["PREFLIGHT_MOCK_TRACE"] = trace
    if expected.get("fake_sacct"):
        env["PATH"] = f"{EVALS / 'bin'}:{env['PATH']}"
    return env


def matches(planted: str, found: set[str]) -> bool:
    return any(alt in found for alt in planted.split("|"))


def score(expected: dict, findings: list[dict]) -> dict:
    found = {f["id"] for f in findings}
    planted = expected.get("planted") or []
    hits = [p for p in planted if matches(p, found)]
    forbidden = expected.get("forbidden") or []
    if forbidden == ["*"]:
        false_alarms = sorted(found)
    else:
        false_alarms = sorted(f for f in found if any(fnmatch.fnmatch(f, pat) for pat in forbidden))
    risk_errors = [f["id"] for f in findings
                   if f["id"] in (expected.get("risk") or {}) and f["risk"] != expected["risk"][f["id"]]]
    ruled = {f["id"] for f in findings if f.get("conflicts_with_study")}
    want_ruled = set(expected.get("ruled_out") or [])
    return {"planted": planted, "hits": hits, "missed": [p for p in planted if p not in hits],
            "false_alarms": false_alarms, "risk_errors": risk_errors, "found": sorted(found),
            "ruled_out": sorted(ruled), "ruled_out_expected": sorted(want_ruled),
            # expected to be ruled out (and found) but not tagged, or tagged without being expected
            "ruled_out_errors": sorted(((want_ruled & found) - ruled) | (ruled - want_ruled))}


def run_one(name: str, subset: int | None, modes: list[str]) -> dict:
    base = EVALS / "scenarios" / name
    expected = yaml.safe_load((base / "expected.yaml").read_text())
    full = expected["full_run"]
    work = Path(tempfile.mkdtemp(prefix=f"pf-{name}-")) / "project"
    shutil.copytree(base / "project", work)
    old_env = dict(os.environ)
    os.environ.update(scenario_env(name, expected))
    os.chdir(work)
    out = {"scenario": name, "description": expected.get("description")}
    try:
        # Like the skill tells the agent: start small, then size the subset for 10-60 s of steady state.
        t0 = time.time()
        n = subset or min(full["total_items"], 2000)
        prof = server.profile_run("python train.py", str(work), subset=n, max_seconds=120)
        steady = (prof.get("wall_s") or 0) - (prof.get("time_to_first_step_s") or 0)
        if (not subset and prof["exit_code"] == 0 and not prof["timed_out"] and prof.get("steps_seen")
                and steady < 10 and n < full["total_items"]):
            n = min(full["total_items"], int(n * 15 / max(steady, 0.05)))
            prof = server.profile_run("python train.py", str(work), subset=n, max_seconds=120)
        out["subset"] = n
        out["profile"] = {k: prof.get(k) for k in ("id", "exit_code", "timed_out", "wall_s", "steps_seen",
                                                   "throughput_items_per_s", "time_to_first_step_s", "total_items",
                                                   "epochs", "gpu", "cpu")}
        out["profile_s"] = round(time.time() - t0, 1)
        script, sb = str(work / "train.py"), str(work / "train.sbatch")
        for mode in modes:
            kw = {"total_items": full["total_items"], "epochs": full["epochs"]} if mode == "oracle" else {}
            est = server.estimate_job(script, sb, prof["id"], **kw)
            diag = server.diagnose(script, sb, prof["id"], est.get("id"),
                                   include_history=bool(expected.get("fake_sacct")))
            out[mode] = {"estimate": {k: est.get(k) for k in ("basis", "inputs", "runtime_h", "gpu_hours", "usd",
                                                              "kwh", "power_source", "warnings")},
                         "findings": [{k: f[k] for k in ("id", "risk", "confidence", "title", "label", "changes",
                                                         "conflicts_with_study", "verification")}
                                      for f in diag["findings"]],
                         "score": score(expected, diag["findings"])}
    finally:
        os.chdir(REPO)
        os.environ.clear()
        os.environ.update(old_env)
        shutil.rmtree(work.parent, ignore_errors=True)
    return out


def summarize(results: list[dict], mode: str) -> dict:
    planted = sum(len(r[mode]["score"]["planted"]) for r in results)
    hits = sum(len(r[mode]["score"]["hits"]) for r in results)
    controls = [r for r in results if not r[mode]["score"]["planted"]]
    return {
        "mode": mode,
        "scenarios": len(results),
        "planted_issues": planted,
        "detected": hits,
        "recall": round(hits / planted, 3) if planted else None,
        "scenarios_with_false_alarm": sum(bool(r[mode]["score"]["false_alarms"]) for r in results),
        "false_alarms_total": sum(len(r[mode]["score"]["false_alarms"]) for r in results),
        "control_scenarios_clean": f"{sum(not r[mode]['score']['false_alarms'] for r in controls)}/{len(controls)}",
        "risk_label_errors": sum(len(r[mode]["score"]["risk_errors"]) for r in results),
        "ruled_out_tag_errors": sum(len(r[mode]["score"]["ruled_out_errors"]) for r in results),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="", help="substring filter on scenario names")
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--out", default=str(EVALS / "results" / "pipeline.json"))
    p.add_argument("--traces", default="", help="e.g. real_L4: replay real GPU recordings where they exist")
    args = p.parse_args()
    global TRACES
    TRACES = args.traces or TRACES
    names = sorted(d.name for d in (EVALS / "scenarios").iterdir() if d.is_dir() and args.only in d.name)
    results = []
    for name in names:
        r = run_one(name, args.subset, ["oracle", "heuristic"])
        results.append(r)
        o, h = r["oracle"]["score"], r["heuristic"]["score"]
        print(f"{name:28s} profile {r['profile_s']:5.1f}s  oracle hits={o['hits']} missed={o['missed']} "
              f"false={o['false_alarms']} | heuristic missed={h['missed']}", flush=True)
    if args.only and Path(args.out).exists():  # partial rerun: replace those scenarios in the existing results
        fresh = {r["scenario"] for r in results}
        old = json.loads(Path(args.out).read_text())["results"]
        results = sorted([r for r in old if r["scenario"] not in fresh] + results, key=lambda r: r["scenario"])
    summary = {m: summarize(results, m) for m in ("oracle", "heuristic")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
