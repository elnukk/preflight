from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import diagnose as diag
from . import estimate as est
from . import slurm, store, study
from . import verify as ver
from .adapters import select_adapter
from .profile import run_profile

mcp = MCPServer("preflight")


@mcp.tool()
def init_study(project_dir: str, name: str | None = None, outputs: list[dict] | None = None,
               budget: dict | None = None, rates: dict | None = None, hook_mode: str | None = None,
               goal: str | None = None, must_not_change: list[str] | None = None) -> dict:
    """Create or update the study file (preflight.yaml in the project folder), the one file the researcher edits.

    Only the fields you pass change. The file is written as a commented, plain-language template.

    goal: one sentence on what the experiment is for
    must_not_change: plain-language items Preflight must never suggest changing, e.g. ["the model", "epochs"]
    outputs: [{"path": "results/metrics.json", "metrics": {"val_acc": 0.002, "loss": "1%"}}]
             (a number means plus or minus that much; "1%" means within 1%; {abs: x} / {rel: x} also work)
    budget: {"gpu_hours": 10, "usd": 50}
    rates: {"usd_per_gpu_hour", "gpu_tdp_watts", "pue", "kg_co2_per_kwh"}
    hook_mode: "warn" (ask before unestimated launches) or "block" (refuse them)
    """
    root = Path(project_dir).resolve()
    existed = study.study_path(root).is_file()
    if not existed and not name:
        return {"error": "name is required when creating a study"}
    try:
        path = study.update(root, name=name, outputs=outputs, budget=budget, rates=rates, hook_mode=hook_mode,
                            goal=goal, must_not_change=must_not_change)
    except ValueError as e:
        return {"error": str(e)}
    saved = study.load(root)
    saved.pop("_found")
    saved.pop("_path", None)
    return {"path": str(path), "created": not existed, "study": saved}


@mcp.tool()
def capabilities() -> dict:
    """Which telemetry adapter is active and what it can measure, and whether Slurm accounting is available.

    Adapter selection: PREFLIGHT_ADAPTER=auto (nvml, then nvidia-smi, then mock), or nvml / nvidia-smi / mock.
    Mock adapters do not read real hardware.
    """
    return {**select_adapter().capabilities(), "slurm_accounting": slurm.sacct_available()}


@mcp.tool()
def profile_run(cmd: str, cwd: str, subset: int = 2000, max_seconds: int = 120) -> dict:
    """Run a short profile of a job on a data subset and record throughput, GPU/CPU utilization and memory.

    The command runs with PREFLIGHT_SUBSET=<subset> set; the script should honor it (or pass the script's own
    subset flag in `cmd`). Throughput is measured from stdout lines like
    `[preflight] total_items=50000 epochs=10` and `[preflight] step=3 items=192` (items is cumulative).
    """
    root = store.find_root(Path(cwd))
    protected = ver.snapshot(root, study.load(root)["outputs"])
    try:
        result = run_profile(cmd, str(Path(cwd).resolve()), subset, max_seconds, select_adapter())
    finally:
        result_restored = ver.restore(protected)
    if result_restored:
        result["restored_outputs"] = result_restored
    return store.save(root, "profiles", result)


@mcp.tool()
def verify_change(baseline_cmd: str, candidate_cmd: str, cwd: str, subset: int = 2000, max_seconds: int = 300,
                  noise_check: bool = False) -> dict:
    """Check that a change keeps the study's protected outputs within tolerance before recommending it.

    Runs baseline_cmd and candidate_cmd on the same subset (PREFLIGHT_SUBSET is set), reads the outputs declared in
    the study file after each run, and compares every protected metric with its tolerance. The candidate is
    usually the same command on a modified copy of the script, or with a changed flag. noise_check reruns the
    baseline to see whether it is deterministic. Protected output files are restored afterwards.
    Verdict: pass, fail, inconclusive, or not_verifiable (no protected outputs declared).
    """
    root = store.find_root(Path(cwd))
    result = ver.verify(root, study.load(root), baseline_cmd, candidate_cmd, str(Path(cwd).resolve()), subset,
                        max_seconds, select_adapter(), noise_check)
    return store.save(root, "verifications", result) if result["verdict"] != "not_verifiable" else result


@mcp.tool()
def estimate_job(script_path: str, sbatch_path: str | None = None, profile_id: str | None = None,
                 total_items: int | None = None, epochs: int | None = None, gpus: int | None = None) -> dict:
    """Estimate runtime, GPU-hours, cost, energy and CO2 for a full job, as low/point/high ranges.

    Pass a profile_id from profile_run for a measured estimate. Pass total_items/epochs/gpus when you have read
    them from the script or launch command; they override values the script reported or argparse defaults.
    Recording an estimate also lets the launch hook allow this job.
    """
    script = Path(script_path).resolve()
    root = store.find_root(script.parent)
    profile = store.load(root, "profiles", profile_id) if profile_id else None
    result = est.estimate(study.load(root), str(script), sbatch_path, profile, total_items, epochs, gpus)
    if result["basis"] == "insufficient":
        return result
    result["keys"] = [str(script)] + ([str(Path(sbatch_path).resolve())] if sbatch_path else [])
    return store.save(root, "estimates", result)


@mcp.tool()
def slurm_history(user: str | None = None, days: int = 30, name: str | None = None, limit: int = 50) -> dict:
    """Past Slurm jobs from sacct: requested vs used CPUs, memory and time, GPU-hours, failures and timeouts.

    `name` filters by job name. GPU utilization appears only if the cluster records gres/gpuutil in accounting.
    """
    return slurm.history(user, days, name, limit)


@mcp.tool()
def diagnose(script_path: str | None = None, sbatch_path: str | None = None, profile_id: str | None = None,
             estimate_id: str | None = None, include_history: bool = False, job_name: str | None = None,
             days: int = 30) -> dict:
    """Run rule-based detectors over a profile, an estimate, the script, the sbatch file and optionally Slurm history.

    Each finding has a risk class: failure_risk (job likely fails or loses work), safe (does not change results),
    or may_change_results (must be verified against the study's tolerances before recommending), plus evidence,
    a suggestion and a playbook page in the compute-efficiency skill. Tags: `label` (plain words for the risk),
    `changes` (what the fix would touch), `conflicts_with_study` (items in the study file's must_not_change that
    the fix would touch; such fixes must not be proposed) and `verification` (not needed / required / ruled out).
    """
    start = Path(script_path).resolve().parent if script_path else Path.cwd()
    root = store.find_root(start)
    profile = store.load(root, "profiles", profile_id) if profile_id else None
    estimate = store.load(root, "estimates", estimate_id) if estimate_id else None
    source = Path(script_path).read_text() if script_path and script_path.endswith(".py") else None
    notes = []
    summary = None
    if include_history:
        hist = slurm.history(days=days, name=job_name, limit=0)
        if hist["available"]:
            summary = hist["summary"]
        else:
            notes.append(hist["message"])
    sbatch = est.parse_sbatch(Path(sbatch_path).read_text()) if sbatch_path else None
    extra, missing = diag.local_imports(source, Path(script_path).resolve().parent) if source else ("", [])
    result = diag.diagnose(profile, estimate, source, summary, sbatch, study.load(root), extra, missing, job_name)
    result["notes"] = notes
    job = job_name or (sbatch or {}).get("job_name")
    if summary and job and job in summary.get("by_name", {}):
        result["previous_runs"] = {job: summary["by_name"][job]}
    keys = [str(Path(p).resolve()) for p in (script_path, sbatch_path) if p]
    if keys:  # the launch guard reads this: a launch passes only when the latest check shows no failure risks
        store.save(root, "diagnoses", {"keys": keys, "estimate_id": estimate_id, "failure_risks":
                                       [f["title"] for f in result["findings"] if f["risk"] == diag.FAILURE_RISK]})
    return result


FEEDBACK = ("will_act", "helpful", "not_helpful", "wrong", "unsure")


@mcp.tool()
def record_feedback(project_dir: str, finding_id: str, verdict: str, note: str | None = None) -> dict:
    """Record the researcher's verdict on one finding, in .preflight/feedback.jsonl.

    verdict: will_act (they will apply it), helpful, not_helpful, wrong (a false alarm), unsure. Returns the totals so
    far, which measure how often findings are acted on and how often they are wrong.
    """
    import json
    import time

    if verdict not in FEEDBACK:
        return {"error": f"verdict must be one of {', '.join(FEEDBACK)}"}
    root = store.find_root(Path(project_dir))
    path = root / ".preflight" / "feedback.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"time": time.time(), "finding_id": finding_id, "verdict": verdict, "note": note}) + "\n")
    totals: dict[str, int] = {}
    for line in path.read_text().splitlines():
        v = json.loads(line)["verdict"]
        totals[v] = totals.get(v, 0) + 1
    return {"path": str(path), "totals": totals}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
