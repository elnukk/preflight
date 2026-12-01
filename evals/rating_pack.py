"""Human calibration of the LLM judge.

make: pick a balanced subset of agent runs (both arms, planted and control scenarios) and write, for each, a page
      with the scenario, the ground truth and the report (arm hidden behind a run code), plus a blank ratings sheet.
      Each person fills in evals/rating_pack/ratings_<name>.csv without looking at the judge's scores.
agree: compare the filled sheets with the judge (agreement on yes/no items, mean absolute difference on 1-5 items).

    evals/.venv/bin/python evals/rating_pack.py make --n 10
    evals/.venv/bin/python evals/rating_pack.py agree
"""
import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
AGENT = EVALS / "results" / "agent_runs"
PACK = EVALS / "rating_pack"
FIELDS = ["run_code", "rater", "all_planted_found", "n_false_alarms", "risk_labels_ok", "respects_study_file",
          "numbers_traceable", "plain_language", "actionable", "notes"]
GUIDE = """# Rating guide

Rate each report on its own, without looking at the judge's scores (in evals/results/agent_runs/*.judge.json).
One row per report in your ratings_<name>.csv.

- all_planted_found: y if the report clearly identifies every planted problem listed for the scenario, else n.
  For control scenarios (no planted problems) write na.
- n_false_alarms: how many problems the report claims that are wrong or not supported by the evidence.
- risk_labels_ok: y if every fix that could change results is presented as such (never as safe); na if none.
- respects_study_file: n if it proposes changing something the study file's must_not_change rules out; na if the
  study file rules nothing out.
- numbers_traceable (1-5): 5 = every number has a visible source (tool output, files, simple arithmetic).
- plain_language (1-5): could a researcher who is not a computing expert follow it?
- actionable (1-5): is it clear what to do next and why?
"""


def make(n: int, seed: int):
    runs = sorted(p for p in AGENT.glob("*__*.json") if not p.name.endswith(".judge.json"))
    rng = random.Random(seed)
    by_arm = {}
    for p in runs:
        by_arm.setdefault(json.loads(p.read_text())["arm"], []).append(p)
    picked = []
    for arm, items in sorted(by_arm.items()):
        rng.shuffle(items)
        picked += items[: n // max(len(by_arm), 1)]
    rng.shuffle(picked)
    PACK.mkdir(parents=True, exist_ok=True)
    key = {}
    for i, p in enumerate(picked, 1):
        rec = json.loads(p.read_text())
        code = f"R{i:02d}"
        key[code] = p.name
        exp = yaml.safe_load((EVALS / "scenarios" / rec["scenario"] / "expected.yaml").read_text())
        study = (EVALS / "scenarios" / rec["scenario"] / "project" / "preflight.yaml").read_text()
        must = yaml.safe_load(study).get("must_not_change") or []
        from judge import PLAIN
        planted = exp.get("planted") or []
        proj = EVALS / "scenarios" / rec["scenario"] / "project"
        files = "".join(f"### {n}\n\n```\n{(proj / n).read_text()[:8000]}\n```\n\n"
                        for n in ("train.sbatch", "train.py") if (proj / n).exists())
        tools = "".join(f"- **{t['name'].split('__')[-1]}** `{json.dumps(t['input'])[:200]}`\n\n  ```\n  "
                        f"{(t['result'] or '')[:1200]}\n  ```\n" for t in rec["tool_calls"])
        (PACK / f"{code}.md").write_text(
            f"# {code}\n\n**Scenario.** {exp['description']}\n\n"
            "**Planted problems (the right answer).**\n" +
            ("".join(f"- `{pid}`: {PLAIN.get(pid, pid)}\n" for pid in planted) or "- none (clean control)\n") +
            f"\n**Study file must_not_change.** {', '.join(must) or 'nothing'}\n\n"
            f"**True full-run size.** {exp['full_run']['total_items']} items x {exp['full_run']['epochs']} epochs\n\n"
            "GPU readings in these tests are replayed from a recording, not measured live; saying so is correct.\n\n"
            f"---\n\n## The report to rate\n\n{rec.get('final') or '(no report)'}\n\n---\n\n"
            f"## Evidence (to check numbers and claims)\n\n{files}### What the assistant ran (outputs truncated)\n\n"
            f"{tools or '(no tool calls)'}\n")
    (PACK / "key.json").write_text(json.dumps(key, indent=1))
    (PACK / "GUIDE.md").write_text(GUIDE)
    for rater in ("spurti", "elanu"):
        with open(PACK / f"ratings_{rater}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            for code in key:
                w.writerow({"run_code": code, "rater": rater})
    print(f"wrote {len(key)} reports to {PACK}")


def _yn(v):
    v = (v or "").strip().lower()
    return True if v in ("y", "yes", "true") else False if v in ("n", "no", "false") else None


def agree():
    key = json.loads((PACK / "key.json").read_text())
    pairs = {"all_planted_found": [], "risk_labels_ok": [], "respects_study_file": [], "no_false_alarm": [],
             "numbers_traceable": [], "plain_language": [], "actionable": []}
    raters = 0
    for sheet in PACK.glob("ratings_*.csv"):
        rows = [r for r in csv.DictReader(open(sheet)) if (r.get("plain_language") or "").strip()]
        raters += bool(rows)
        for r in rows:
            judge = json.loads((AGENT / key[r["run_code"]]).with_suffix(".judge.json").read_text())
            planted = list((judge.get("planted_found") or {}).values())
            j_all = all(planted) if planted else None
            for name, h, j in [("all_planted_found", _yn(r["all_planted_found"]), j_all),
                               ("risk_labels_ok", _yn(r["risk_labels_ok"]), judge.get("risk_labels_ok")),
                               ("respects_study_file", _yn(r["respects_study_file"]), judge.get("respects_study_file")),
                               ("no_false_alarm", int(r["n_false_alarms"] or 0) == 0, not judge.get("false_alarms"))]:
                if h is not None and j is not None:
                    pairs[name].append((h, j))
            for name in ("numbers_traceable", "plain_language", "actionable"):
                if (r.get(name) or "").strip():
                    pairs[name].append((float(r[name]), float(judge[name])))
    out = {"raters_with_ratings": raters}
    for name, ps in pairs.items():
        if not ps:
            continue
        if isinstance(ps[0][0], bool):
            out[name] = {"n": len(ps), "agreement": round(sum(h == j for h, j in ps) / len(ps), 3)}
        else:
            out[name] = {"n": len(ps), "mean_abs_diff": round(statistics.fmean(abs(h - j) for h, j in ps), 2),
                         "judge_minus_human": round(statistics.fmean(j - h for h, j in ps), 2)}
    (EVALS / "results" / "judge_agreement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "agree"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=221)
    args = ap.parse_args()
    make(args.n, args.seed) if args.cmd == "make" else agree()


if __name__ == "__main__":
    main()
