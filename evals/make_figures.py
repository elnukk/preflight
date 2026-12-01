"""Figures for the report, from evals/results/*.json. Writes PDF (for LaTeX) and PNG to evals/figures/.

    evals/.venv/bin/python evals/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVALS = Path(__file__).resolve().parent
RES, OUT = EVALS / "results", EVALS / "figures"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (validated: CVD dE 26.6, normal dE 35.2)
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
})


def accuracy():
    files = sorted(RES.glob("accuracy_*.json"))
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(3.4 * len(files), 3.2), squeeze=False)
    for ax, f in zip(axes[0], files):
        data = json.loads(f.read_text())
        rows = [r for r in data["rows"] if "error" not in r]
        lo = min(min(r["actual_s"], r["pred_low_s"], r["naive_pred_s"]) for r in rows) * 0.7
        hi = max(max(r["actual_s"], r["pred_high_s"], r["naive_pred_s"]) for r in rows) * 1.4
        xs = [lo, hi]
        ax.fill_between(xs, [x * 0.8 for x in xs], [x * 1.2 for x in xs], color="#f2f2f2", zorder=0, lw=0)
        ax.plot(xs, xs, color=TEXT2, lw=1, ls="--", zorder=1)
        ax.text(hi * 0.93, hi * 0.93 * 1.03, "perfect", color=TEXT2, ha="right", va="bottom", fontsize=7)
        for r in rows:
            ax.plot([r["actual_s"]] * 2, [r["pred_low_s"], r["pred_high_s"]], color=BLUE, lw=2, alpha=0.6, zorder=2,
                    solid_capstyle="round")
        ax.scatter([r["actual_s"] for r in rows], [r["naive_pred_s"] for r in rows], s=30, marker="s", color=ORANGE,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3, label="Naive: scale the subset run")
        ax.scatter([r["actual_s"] for r in rows], [r["pred_point_s"] for r in rows], s=34, marker="o", color=BLUE,
                   edgecolor=SURFACE, linewidth=1.5, zorder=4, label="Preflight estimate (bar: range)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_xlabel("Actual full-run time (s)")
        ax.set_ylabel("Predicted time (s)")
        s = data["summary"]
        ax.set_title(f"{s['tag']}: median error {s['median_abs_error']:.0%} (naive {s['naive_median_abs_error']:.0%}),"
                     f" in range {s['share_in_range']}", fontsize=8, color=TEXT)
        ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "accuracy")


def agent():
    p = RES / "agent_summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    arms = [a for a in ("preflight", "baseline") if a in s]

    def frac(v):
        if isinstance(v, (int, float)):
            return v
        n, d = (int(x) for x in str(v).split("/"))
        return n / d if d else None

    metrics = [("Planted problems found", "planted_found"), ("Control jobs with no false alarm", "controls_clean"),
               ("Gave runtime and dollar cost", "cost_estimate_given"),
               ("Risky fixes labeled as risky", "risk_labels_ok"), ("Respected the study file", "respects_study_file")]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    h = 0.36
    for i, arm in enumerate(arms):
        vals = [frac(s[arm][k]) for _, k in metrics]
        ys = [j + (i - 0.5) * (h + 0.04) for j in range(len(metrics))]
        color = BLUE if arm == "preflight" else ORANGE
        ax.barh(ys, [v or 0 for v in vals], height=h, color=color, edgecolor=SURFACE, linewidth=2,
                label="Claude Code + Preflight" if arm == "preflight" else "Claude Code alone")
        for y, v, (_, k) in zip(ys, vals, metrics):
            ax.text((v or 0) + 0.015, y, "n/a" if v is None else s[arm][k], va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([m for m, _ in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0%", "50%", "100%"])
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("15 planted-problem scenarios, judged against ground truth", fontsize=8, color=TEXT)
    fig.tight_layout()
    save(fig, "agent_comparison")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    print("wrote", OUT / f"{name}.pdf")


if __name__ == "__main__":
    accuracy()
    agent()
