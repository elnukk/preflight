"""Retrospective study: run Preflight's static checks on existing job scripts (success criterion 3).

Each entry is a folder with one sbatch file (job.sbatch or *.sbatch), the Python script it launches, and optionally
sacct.txt (an export of the lab's past jobs: `sacct -u $USER -S now-60days --parsable2 --noheader -o
JobID,JobName,State,ExitCode,ElapsedRaw,TimelimitRaw,AllocCPUS,TotalCPU,ReqMem,MaxRSS,AllocTRES,TRESUsageInAve,Submit,Start,WorkDir`).
Nothing is executed: the script is only parsed, so this is a lower bound on what a full check (with a profile) finds.

    evals/.venv/bin/python evals/run_retro.py evals/retro/corpus [evals/retro/labs ...]

Writes evals/results/retro.json and evals/results/retro_review.csv, a sheet where a person marks each finding as
correct or not (that gives the precision of the static checks).
"""
import csv
import json
import sys
from pathlib import Path

EVALS = Path(__file__).resolve().parent
sys.path.insert(0, str(EVALS.parent / "server" / "src"))

from preflight_mcp import diagnose as diag  # noqa: E402
from preflight_mcp import slurm, study  # noqa: E402
from preflight_mcp.estimate import estimate, parse_sbatch  # noqa: E402


def entry(d: Path) -> dict | None:
    sb = next(iter(sorted(d.glob("*.sbatch")) + sorted(d.glob("*.slurm")) + sorted(d.glob("*.sh"))), None)
    pys = sorted(d.glob("*.py"))
    if not sb or not pys:
        return None
    meta = json.loads((d / "source.json").read_text()) if (d / "source.json").exists() else {}
    script = pys[0]
    source = script.read_text(errors="replace")
    sbatch = parse_sbatch(sb.read_text(errors="replace"))
    s = study.load(Path("/nonexistent"))
    est = estimate(s, str(script), str(sb))
    if est["basis"] == "insufficient":
        est = None
    history = None
    if (d / "sacct.txt").exists():
        history = slurm.summarize(slurm.parse_sacct((d / "sacct.txt").read_text()))
    extra, missing = diag.local_imports(source, d)
    result = diag.diagnose(None, est, source, history, sbatch, None, extra, missing)
    gpus = sbatch.get("gpus") or 0
    limit = sbatch.get("time_limit_h")
    requested = gpus * limit if gpus and limit else None
    ids = [f["id"] for f in result["findings"]]
    at_risk = requested if requested and ({"gpu_requested_unused", "no_checkpoint"} & set(ids)) else 0
    return {
        "dir": d.name, "repo": meta.get("repo"), "field": meta.get("field"), "script": script.name,
        "sbatch": {k: v for k, v in sbatch.items()}, "requested_gpu_hours": requested,
        "gpu_hours_at_risk_upper_bound": at_risk,
        "findings": [{k: f[k] for k in ("id", "risk", "confidence", "title", "evidence")} for f in result["findings"]],
        "n_failure_risks": result["counts"]["failure_risk"],
        "history": history,
    }


def main():
    roots = [Path(a) for a in sys.argv[1:]] or [EVALS / "retro" / "corpus"]
    rows = [r for root in roots for d in sorted(p for p in root.iterdir() if p.is_dir()) if (r := entry(d))]
    n = len(rows)
    by_id = {}
    for r in rows:
        for f in r["findings"]:
            by_id[f["id"]] = by_id.get(f["id"], 0) + 1
    gpu_rows = [r for r in rows if r["requested_gpu_hours"]]
    summary = {
        "scripts": n,
        "scripts_with_any_finding": sum(bool(r["findings"]) for r in rows),
        "scripts_with_failure_risk": sum(r["n_failure_risks"] > 0 for r in rows),
        "findings_per_script_mean": round(sum(len(r["findings"]) for r in rows) / n, 2) if n else None,
        "finding_counts": dict(sorted(by_id.items(), key=lambda kv: -kv[1])),
        "gpu_jobs": len(gpu_rows),
        "requested_gpu_hours_total": round(sum(r["requested_gpu_hours"] for r in gpu_rows), 1),
        "gpu_hours_at_risk_upper_bound": round(sum(r["gpu_hours_at_risk_upper_bound"] for r in rows), 1),
        "note": "static checks only (no profile); 'at risk' counts the requested GPU-hours of jobs whose GPU is never "
                "used or that run over 2 h without checkpoints, so it is an upper bound",
    }
    out = EVALS / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "retro.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    with open(out / "retro_review.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dir", "repo", "finding", "risk", "confidence", "evidence", "correct (y/n)",
                    "would act on it (y/n)", "notes"])
        for r in rows:
            for fd in r["findings"]:
                w.writerow([r["dir"], r["repo"], fd["id"], fd["risk"], fd["confidence"], " | ".join(fd["evidence"]),
                            "", "", ""])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
