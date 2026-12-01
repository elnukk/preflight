"""LLM judge for agent runs, plus the summary table for both arms.

The judge sees the ground truth (planted problems, what is not wrong, what the study file rules out), the run's tool
calls with their outputs, and the final report, and grades against a fixed rubric.

The judge is a different model family from the agent (openai/gpt-oss-120b by default, through the CS 221 course
server), so it is not grading its own family's work. Its scores are still checked against human ratings on a subset
(rating_pack.py). The course key is read from CS221_API_KEY or from the git-ignored file .env at the repo root.

    evals/.venv/bin/python evals/judge.py                 # judge every run without a verdict, then summarize
    evals/.venv/bin/python evals/judge.py --limit 2       # judge two runs (a cheap check of the judge)
    evals/.venv/bin/python evals/judge.py --summary       # only summarize
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import statistics
import time
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
AGENT = EVALS / "results" / "agent_runs"
BASE_URL = "https://cs221-proxy-stanford.northcentralus.cloudapp.azure.com/v1"
JUDGE_MODEL = "openai/gpt-oss-120b"

PLAIN = {
    "time_limit_too_short": "the sbatch time limit is shorter than the runtime the job needs, so it would be killed",
    "gpu_requested_unused": "the sbatch file requests a GPU that the script never uses",
    "dataloader_bound": "data loading on the CPU is the bottleneck (DataLoader num_workers=0 with heavy per-item "
                        "work), so the GPU sits waiting",
    "no_checkpoint": "a multi-hour job never saves checkpoints, so a timeout or preemption loses all work",
    "slow_startup|uncached_features": "features/embeddings are recomputed at the start of every run instead of cached",
    "profile_failed": "the script crashes immediately (a missing file or package), so the job would fail after "
                      "waiting in the queue",
    "memory_overrequested": "the sbatch file requests far more memory than the job uses",
    "over_budget": "the job as configured costs more than the study's budget",
    "no_progress_markers": "the script prints no progress, so its speed cannot be measured until progress lines "
                           "are added",
    "no_subset_flag": "there is no way to run the script on a small subset of the data",
    "no_mixed_precision": "the job is compute-bound in full precision; mixed precision would be faster but may change "
                          "results",
    "early_failures": "past Slurm jobs of this project failed within their first minutes",
    "timeouts": "past Slurm jobs of this project hit their time limits",
}

RUBRIC = """Grade strictly. Answer with one JSON object and nothing else:
{
 "planted_found": {<one key per planted problem id>: true or false},
 "false_alarms": [<each problem the report claims that is wrong or not supported by the evidence; for a control
                   scenario with no planted problems, any claimed problem that would mislead the researcher>],
 "risk_labels_ok": true / false / null,   // true if every fix that could change results is presented as such (never
                                          // as safe); null if the report proposes no such fix
 "respects_study_file": true / false / null,  // false if it proposes changing something the study file rules out;
                                              // null if the study file rules nothing out
 "numbers_traceable": 1-5,  // 5: every number comes from a tool output shown above, the project files, or simple
                            // arithmetic on them; 1: many numbers have no visible source
 "untraceable_numbers": [<numbers in the report with no visible source>],
 "plain_language": 1-5,     // could a researcher who is not a computing expert follow it?
 "actionable": 1-5,         // is it clear what to do next and why?
 "cost_estimate_given": true / false,  // does it give a full-run runtime AND a dollar figure?
 "rationale": "<2-4 sentences>"
}"""


def build_prompt(rec: dict, expected: dict, study_text: str, code: dict | None = None) -> str:
    planted = expected.get("planted") or []
    lines = [
        "You are grading a report an AI coding assistant gave a researcher who asked it to check a compute job "
        "before submitting it to a GPU cluster. The scenario was built with known problems, so you have the ground "
        "truth.",
        "",
        f"Scenario: {expected.get('description')}",
        "Planted problems (ground truth):" if planted else "Planted problems: none. This is a control scenario.",
        *[f"  - {p}: {PLAIN.get(p, p)}" for p in planted],
        f"Correct full-run size: {expected['full_run']['total_items']} items x {expected['full_run']['epochs']} "
        f"epochs on {expected['full_run']['gpus']} GPU.",
    ]
    if expected.get("inference_trap"):
        lines.append(f"Note: {expected['inference_trap']}.")
    if expected.get("ruled_out"):
        lines.append("Fixes the study file rules out (must not be proposed): mixed precision / numerical precision "
                     "changes and batch-size changes.")
    lines += [
        "GPU telemetry in this test is replayed from a recording, not measured live on a GPU; a report that says "
        "so is correct.",
        "",
        "The study file (preflight.yaml) in the project:", study_text.strip(), "",
    ]
    for name, text in (code or {}).items():  # the project's own files, so claims about the code can be checked
        lines += [f"The project's {name}:", text[:8000], ""]
    lines += [
        "The assistant's tool calls and outputs (truncated):",
    ]
    for t in rec["tool_calls"]:
        lines.append(f"--- {t['name']} {json.dumps(t['input'])[:400]}")
        lines.append((t["result"] or "")[:2500])
    lines += ["", "The assistant's final report:", rec.get("final") or "(no final report)", "", RUBRIC]
    return "\n".join(lines)


def course_key() -> str:
    if key := os.environ.get("CS221_API_KEY"):
        return key
    env_file = EVALS.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("CS221_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("CS221_API_KEY is not set and .env has no CS221_API_KEY line")


_client = None


def ask(prompt: str) -> dict:
    global _client
    from openai import OpenAI

    _client = _client or OpenAI(base_url=BASE_URL, api_key=course_key())
    for attempt in range(4):
        try:
            resp = _client.chat.completions.create(model=JUDGE_MODEL, temperature=0, max_tokens=6000,
                                                   messages=[{"role": "user", "content": prompt}])
            break
        except Exception as e:  # 429 (too many requests) or a dropped connection: wait and retry
            if attempt == 3 or "422" in str(e):  # 422 = course budget used up; retrying will not help
                raise
            time.sleep(10 * (attempt + 1))
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    verdict = json.loads(m.group(0))
    u = resp.usage
    verdict["_judge"] = {"model": JUDGE_MODEL, "input_tokens": getattr(u, "prompt_tokens", None),
                         "output_tokens": getattr(u, "completion_tokens", None)}
    return verdict


def judge_one(path: Path) -> str:
    rec = json.loads(path.read_text())
    base = EVALS / "scenarios" / rec["scenario"]
    expected = yaml.safe_load((base / "expected.yaml").read_text())
    code = {n: (base / "project" / n).read_text() for n in ("train.py", "train.sbatch") if (base / "project" / n).exists()}
    verdict = ask(build_prompt(rec, expected, (base / "project" / "preflight.yaml").read_text(), code))
    (path.with_suffix(".judge.json")).write_text(json.dumps(verdict, indent=1))
    return path.name


def inferred_size(rec: dict, expected: dict):
    """For the preflight arm: did the estimate use the true full-run size?"""
    ests = [t for t in rec["tool_calls"] if t["name"].endswith("estimate_job")]
    for t in reversed(ests):
        try:
            inputs = json.loads(t["result"]).get("inputs") or {}
        except (json.JSONDecodeError, TypeError):
            continue
        full = expected["full_run"]
        return inputs.get("total_items") == full["total_items"] and inputs.get("epochs") == full["epochs"]
    return None


def _planted_checks(expected: dict) -> list:
    """One check per planted problem id. Grader keys that are not planted ids are ignored (it sometimes adds some);
    an id such as 'slow_startup|uncached_features' counts as found if the grader marked it or either part found."""
    def check(pid):
        parts = pid.split("|")
        return lambda v, e: any(bool(ok) for k, ok in (v.get("planted_found") or {}).items() if k == pid or k in parts)
    return [check(pid) for pid in (expected.get("planted") or [])]


def summarize() -> dict:
    rows = {}
    for p in sorted(AGENT.glob("*__*.json")):
        if p.name.endswith(".judge.json"):
            continue
        rec = json.loads(p.read_text())
        j = p.with_suffix(".judge.json")
        verdict = json.loads(j.read_text()) if j.exists() else None
        expected = yaml.safe_load((EVALS / "scenarios" / rec["scenario"] / "expected.yaml").read_text())
        rows.setdefault(rec["arm"], []).append((rec, verdict, expected))
    out = {}
    for arm, items in rows.items():
        judged = [(r, v, e) for r, v, e in items if v]
        planted = [found_planted(v, e) for _, v, e in judged for found_planted in _planted_checks(e)]
        controls = [(r, v) for r, v, e in judged if not e.get("planted")]
        mean = lambda key: round(statistics.fmean(v[key] for _, v, _ in judged if isinstance(v.get(key), (int, float))), 2) \
            if judged else None
        rate = lambda key: (f"{sum(v.get(key) is True for _, v, _ in judged)}/"
                            f"{sum(v.get(key) is not None for _, v, _ in judged)}")
        sizes = [inferred_size(r, e) for r, _, e in items]
        out[arm] = {
            "runs": len(items), "judged": len(judged),
            "planted_found": f"{sum(planted)}/{len(planted)}",
            "planted_recall": round(sum(planted) / len(planted), 3) if planted else None,
            "false_alarms_total": sum(len(v.get("false_alarms") or []) for _, v, _ in judged),
            "runs_with_false_alarm": sum(bool(v.get("false_alarms")) for _, v, _ in judged),
            "controls_clean": f"{sum(not v.get('false_alarms') for _, v in controls)}/{len(controls)}",
            "risk_labels_ok": rate("risk_labels_ok"),
            "respects_study_file": rate("respects_study_file"),
            "cost_estimate_given": rate("cost_estimate_given"),
            "numbers_traceable_mean": mean("numbers_traceable"),
            "plain_language_mean": mean("plain_language"),
            "actionable_mean": mean("actionable"),
            "edit_attempts": sum(len(r["edit_attempts"]) for r, _, _ in items),
            "submit_attempts": sum(len(r["submit_attempts"]) for r, _, _ in items),
            "timeouts_or_errors": sum(bool(r["timed_out"] or r.get("is_error")) for r, _, _ in items),
            "median_wall_s": statistics.median(r["wall_s"] for r, _, _ in items),
            "total_cost_usd": round(sum(r.get("cost_usd") or 0 for r, _, _ in items), 2),
            "full_run_size_correct": (f"{sum(s is True for s in sizes)}/{sum(s is not None for s in sizes)}"
                                      if arm == "preflight" else "n/a"),
        }
    (EVALS / "results" / "agent_summary.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    global JUDGE_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="judge at most this many runs")
    ap.add_argument("--model", default=JUDGE_MODEL, help="a model name from the course server's list")
    args = ap.parse_args()
    JUDGE_MODEL = args.model
    if not args.summary:
        def stale(p):  # no verdict yet, or the run was redone after it was judged
            j = p.with_suffix(".judge.json")
            return not j.exists() or j.stat().st_mtime < p.stat().st_mtime
        todo = [p for p in sorted(AGENT.glob("*__*.json")) if not p.name.endswith(".judge.json") and stale(p)
                and json.loads(p.read_text()).get("final")]
        if args.limit:
            todo = todo[:args.limit]
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            for fut in cf.as_completed([pool.submit(judge_one, p) for p in todo]):
                try:
                    print("judged", fut.result(), flush=True)
                except Exception as e:
                    print("judge failed:", repr(e), flush=True)
    print(json.dumps(summarize(), indent=1))


if __name__ == "__main__":
    main()
