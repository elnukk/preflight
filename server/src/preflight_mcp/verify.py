"""Verify that a change keeps a study's protected outputs within tolerance.

Runs the baseline and the candidate command on the same data subset, reads each declared output (JSON) after each
run, and compares every protected metric against its {abs: x} or {rel: x} tolerance. Protected output files are
restored afterwards, so verification never leaves profile-sized results behind.
"""
import json
from pathlib import Path

from .adapters import TelemetryAdapter
from .profile import run_profile


def snapshot(root: Path, outputs: list[dict]) -> dict[Path, bytes | None]:
    snap = {}
    for out in outputs:
        path = (root / out["path"]).resolve()
        snap[path] = path.read_bytes() if path.is_file() else None
    return snap


def restore(snap: dict[Path, bytes | None]) -> list[str]:
    restored = []
    for path, data in snap.items():
        if data is None:
            if path.is_file():
                path.unlink()
                restored.append(f"{path} (removed; it did not exist before)")
        elif not path.is_file() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            restored.append(str(path))
    return restored


def _lookup(data, dotted: str):
    for part in dotted.split("."):
        if not isinstance(data, dict) or part not in data:
            return None
        data = data[part]
    return data if isinstance(data, (int, float)) and not isinstance(data, bool) else None


def read_metrics(root: Path, outputs: list[dict]) -> dict[str, float | None]:
    values = {}
    for out in outputs:
        path = root / out["path"]
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            data = None
        for metric in out.get("metrics") or {}:
            values[f"{out['path']}:{metric}"] = _lookup(data, metric) if data is not None else None
    return values


def within(base: float, cand: float, tol: dict) -> bool:
    diff = abs(cand - base)
    ok_abs = "abs" in tol and diff <= tol["abs"]
    ok_rel = "rel" in tol and diff <= tol["rel"] * abs(base)
    return ok_abs or ok_rel


def compare(base: dict, cand: dict, outputs: list[dict], noise: dict | None = None) -> list[dict]:
    rows = []
    for out in outputs:
        for metric, tol in (out.get("metrics") or {}).items():
            key = f"{out['path']}:{metric}"
            b, c = base.get(key), cand.get(key)
            row = {"metric": key, "baseline": b, "candidate": c, "tolerance": tol}
            if b is None or c is None:
                row.update(status="missing", ok=False)
            else:
                row.update(diff=c - b, ok=within(b, c, tol))
                row["status"] = "within_tolerance" if row["ok"] else "outside_tolerance"
                if noise is not None and noise.get(key) is not None and not within(b, noise[key], tol):
                    row["status"] = "noisy_baseline"
                    row["baseline_rerun"] = noise[key]
            rows.append(row)
    return rows


def _run(cmd, cwd, subset, max_seconds, adapter) -> dict:
    r = run_profile(cmd, cwd, subset, max_seconds, adapter)
    keep = ("exit_code", "timed_out", "wall_s", "throughput_items_per_s", "steps_seen")
    return {k: r.get(k) for k in keep} | {"stderr_tail": r.get("stderr_tail", [])[-5:]}


def verify(root: Path, study: dict, baseline_cmd: str, candidate_cmd: str, cwd: str, subset: int,
           max_seconds: float, adapter: TelemetryAdapter, noise_check: bool = False) -> dict:
    outputs = [o for o in study.get("outputs") or [] if o.get("metrics")]
    if not outputs:
        return {"verdict": "not_verifiable",
                "message": "the study file declares no protected outputs with metrics, so there is nothing to check a "
                           "change against. Add outputs (init_study) first."}
    snap = snapshot(root, outputs)
    try:
        runs = {"baseline": _run(baseline_cmd, cwd, subset, max_seconds, adapter)}
        base = read_metrics(root, outputs)
        noise = None
        if noise_check:
            runs["baseline_rerun"] = _run(baseline_cmd, cwd, subset, max_seconds, adapter)
            noise = read_metrics(root, outputs)
        runs["candidate"] = _run(candidate_cmd, cwd, subset, max_seconds, adapter)
        cand = read_metrics(root, outputs)
    finally:
        restored = restore(snap)

    rows = compare(base, cand, outputs, noise)
    failed_runs = [k for k, r in runs.items() if r["exit_code"] != 0 or r["timed_out"]]
    if failed_runs:
        verdict = "inconclusive"
        reason = f"run(s) did not finish cleanly: {', '.join(failed_runs)}"
    elif any(r["status"] in ("missing", "noisy_baseline") for r in rows):
        verdict = "inconclusive"
        reason = "some metrics were missing or the baseline itself varied beyond tolerance"
    elif all(r["ok"] for r in rows):
        verdict, reason = "pass", "every protected metric stayed within tolerance on the subset"
    else:
        verdict, reason = "fail", "at least one protected metric moved outside its tolerance"

    tp_b, tp_c = runs["baseline"].get("throughput_items_per_s"), runs["candidate"].get("throughput_items_per_s")
    return {
        "verdict": verdict,
        "reason": reason,
        "subset": subset,
        "metrics": rows,
        "runs": runs,
        "speedup": round(tp_c / tp_b, 3) if tp_b and tp_c else None,
        "restored_outputs": restored,
        "caveat": "checked on a data subset with the same seed; the full run can still differ",
    }
