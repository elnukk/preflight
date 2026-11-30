"""Summary statistics for estimate-accuracy rows (shared by run_accuracy.py and the Modal merge step; stdlib only)."""
import statistics


def stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    abs_err = [abs(r["rel_error"]) for r in ok]
    naive_err = [abs(r["naive_rel_error"]) for r in ok]
    return {"jobs": len(rows), "measured": len(ok),
            "median_abs_error": round(statistics.median(abs_err), 3) if ok else None,
            "max_abs_error": round(max(abs_err), 3) if ok else None,
            "share_in_range": f"{sum(r['in_range'] for r in ok)}/{len(ok)}",
            "naive_median_abs_error": round(statistics.median(naive_err), 3) if ok else None,
            "measured_on_busy_machine": sum(r.get("busy_machine", False) for r in ok)}


def summarize(rows: list[dict], tag: str) -> dict:
    sets = sorted({r.get("set") or "all" for r in rows})
    return {"tag": tag, **stats(rows),
            "by_set": {s: stats([r for r in rows if (r.get("set") or "all") == s]) for s in sets},
            "targets": "median error <= 20%, >= 70% of actual runtimes inside the predicted range"}
