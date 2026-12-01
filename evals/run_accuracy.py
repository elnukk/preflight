"""Estimate accuracy: profile a subset, estimate the full run, then run the full job and time it.

Preflight's estimate separates startup from steady-state throughput and gives a low/point/high range. The naive
baseline is what a researcher does by hand: time the subset run and scale linearly by the amount of work.

Run alone (no other heavy processes), since it measures wall-clock time. Each job records the machine's load
average; jobs measured while other programs competed for the CPU are flagged (busy_machine) and should be rerun:

    evals/.venv/bin/python evals/run_accuracy.py [--configs evals/accuracy_configs.yaml] [--tag laptop-cpu]

The same configs run on a real GPU later (see evals/modal_gpu.py); the code path is identical.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent
sys.path.insert(0, str(REPO / "server" / "src"))

from preflight_mcp import server  # noqa: E402
from acc_summary import summarize  # noqa: E402


def one(cfg: dict, python: str) -> dict:
    src = REPO / cfg["dir"]
    work = Path(tempfile.mkdtemp(prefix="pf-acc-")) / "job"
    shutil.copytree(src, work, ignore=shutil.ignore_patterns(".preflight", "results", "*.pt", "checkpoint*"))
    cmd = f"{python} {cfg['script']} {cfg.get('args', '')}".strip()
    load_before = os.getloadavg()[0]
    try:
        prof = server.profile_run(cmd, str(work), subset=cfg["subset"], max_seconds=cfg.get("max_seconds", 180))
        if prof["exit_code"] != 0 or not prof.get("throughput_items_per_s"):
            return {"name": cfg["name"], "error": "profile failed", "stderr": prof.get("stderr_tail", [])[-3:]}
        # total_items: null in the config means "the size the script itself reports" (e.g. EEG epochs after loading)
        total_items = cfg.get("total_items") or prof.get("total_items")
        t = total_items * cfg["epochs"]
        est = server.estimate_job(str(work / cfg["script"]), None, prof["id"], total_items=total_items,
                                  epochs=cfg["epochs"], gpus=1)
        findings = None
        if cfg.get("diagnose"):
            sbatch = str(work / cfg["sbatch"]) if cfg.get("sbatch") else None
            diag = server.diagnose(str(work / cfg["script"]), sbatch, prof["id"], est.get("id"))
            findings = [{k: f.get(k) for k in ("id", "risk", "label", "confidence", "title")}
                        for f in diag["findings"]]
        env = {k: v for k, v in os.environ.items() if not k.startswith("PREFLIGHT_")}
        t0 = time.monotonic()
        full = subprocess.run(cmd, shell=True, cwd=work, env=env, capture_output=True, text=True,
                              timeout=cfg.get("full_timeout", 1800))
        actual_s = time.monotonic() - t0
        m = work / "results" / "metrics.json"  # the job's own results, to check a fix did not change them
        job_metrics = json.loads(m.read_text()) if m.exists() else None
    finally:
        shutil.rmtree(work.parent, ignore_errors=True)
    rt = est["runtime_h"]
    low, point, high = (rt[k] * 3600 for k in ("low", "point", "high"))
    subset_work = prof["subset"] * 1  # the profile runs one epoch over the subset
    naive = prof["wall_s"] * t / subset_work
    return {
        "name": cfg["name"], "set": cfg.get("set", "all"), "kind": cfg.get("kind"), "subset": cfg["subset"],
        "total_items": total_items, "epochs": cfg["epochs"],
        "subset_share": round(subset_work / t, 4),
        "profile_wall_s": prof["wall_s"], "startup_s": prof.get("time_to_first_step_s"),
        "throughput": prof.get("throughput_items_per_s"),
        "actual_s": round(actual_s, 1), "full_exit_code": full.returncode,
        "pred_low_s": round(low, 1), "pred_point_s": round(point, 1), "pred_high_s": round(high, 1),
        "rel_error": round((point - actual_s) / actual_s, 3),
        "in_range": low <= actual_s <= high,
        "naive_pred_s": round(naive, 1), "naive_rel_error": round((naive - actual_s) / actual_s, 3),
        # 1-minute load average before the job and after its full run; above half the core count, other programs
        # were competing for the CPU and the timing is not trustworthy.
        "load_before": round(load_before, 1), "load_after": round(os.getloadavg()[0], 1),
        "busy_machine": max(load_before, os.getloadavg()[0]) > (os.cpu_count() or 8) / 2,
        "gpu_telemetry": prof.get("gpu"), "power_source": est.get("power_source"), "findings": findings,
        "job_metrics": job_metrics,
        "full_stdout_tail": full.stdout.strip().splitlines()[-3:] if full.returncode == 0 else None,
        "full_stderr_tail": full.stderr.strip().splitlines()[-5:] if full.returncode != 0 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=str(EVALS / "accuracy_configs.yaml"))
    ap.add_argument("--tag", default="laptop-cpu")
    ap.add_argument("--python", default=str(EVALS / ".venv" / "bin" / "python"))
    ap.add_argument("--only", default="", help="run configs whose name contains this text")
    ap.add_argument("--name", default="", help="run only the config with exactly this name")
    args = ap.parse_args()
    os.environ.setdefault("PREFLIGHT_ADAPTER", "auto")
    configs = [c for c in yaml.safe_load(Path(args.configs).read_text())
               if args.only in c["name"] and (not args.name or c["name"] == args.name)]
    rows = []
    for cfg in configs:
        r = one(cfg, args.python)
        rows.append(r)
        if "error" in r:
            print(f"{r['name']:24s} ERROR {r['error']} {r.get('stderr')}", flush=True)
        else:
            print(f"{r['name']:24s} actual {r['actual_s']:7.1f}s  pred {r['pred_low_s']:.0f}/{r['pred_point_s']:.0f}/"
                  f"{r['pred_high_s']:.0f}s  err {r['rel_error']:+.1%}  in_range={r['in_range']}  "
                  f"naive {r['naive_rel_error']:+.1%}", flush=True)
    summary = summarize(rows, args.tag)
    out = EVALS / "results" / f"accuracy_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
