"""Launch-guard eval: precision and recall of the PreToolUse hook on labeled commands (evals/hook_cases.yaml).

Runs a hook file as Claude Code does (JSON on stdin) in a scratch project with train.py and train.sbatch and no
estimate, so every detected launch is stopped. Compares the hook in the working tree with one from git:

    evals/.venv/bin/python evals/hook_eval.py --baseline-ref main
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent


def stops(hook: Path, cmd: str, cwd: Path) -> bool:
    payload = {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(cwd)}
    out = subprocess.run([sys.executable, str(hook)], input=json.dumps(payload), capture_output=True, text=True)
    return bool(out.stdout.strip())


def evaluate(hook: Path, cases: dict, cwd: Path) -> dict:
    rows = [(c, True, stops(hook, c, cwd)) for c in cases["launch"]] + \
           [(c, False, stops(hook, c, cwd)) for c in cases["not_launch"]]
    tp = sum(y and p for _, y, p in rows)
    fp = sum(p and not y for _, y, p in rows)
    fn = sum(y and not p for _, y, p in rows)
    tn = sum(not y and not p for _, y, p in rows)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else None,
        "false_positives": [c for c, y, p in rows if p and not y],
        "missed_launches": [c for c, y, p in rows if y and not p],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-ref", default="main")
    ap.add_argument("--out", default=str(EVALS / "results" / "hook_eval.json"))
    args = ap.parse_args()
    cases = yaml.safe_load((EVALS / "hook_cases.yaml").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        proj = tmp / "proj"
        for sub in ("", "scripts"):
            (proj / sub).mkdir(parents=True, exist_ok=True)
        for name in ("train.py", "train.sbatch", "finetune.py", "finetune_bert.py", "extract_features.py",
                     "embed_corpus.py", "eval_model.py", "pretrain.py", "scripts/train_model.py", "plot_results.py",
                     "prepare_data.py", "train_backup.sbatch", "ds_config.json", "README.md"):
            (proj / name).write_text("# stub\n")
        old = tmp / "pre_launch_baseline.py"
        old.write_text(subprocess.run(["git", "show", f"{args.baseline_ref}:hooks/pre_launch.py"], cwd=REPO,
                                      capture_output=True, text=True, check=True).stdout)
        result = {"n_launch": len(cases["launch"]), "n_not_launch": len(cases["not_launch"]),
                  f"baseline ({args.baseline_ref})": evaluate(old, cases, proj),
                  "current": evaluate(REPO / "hooks" / "pre_launch.py", cases, proj)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    for k, v in result.items():
        if isinstance(v, dict):
            print(f"{k:16s} precision={v['precision']} recall={v['recall']} FPR={v['false_positive_rate']} "
                  f"(tp={v['tp']} fp={v['fp']} fn={v['fn']} tn={v['tn']})")
            for label in ("false_positives", "missed_launches"):
                if v[label]:
                    print(f"    {label}: {v[label]}")


if __name__ == "__main__":
    main()
