"""The study file: the one file a researcher edits to tell Preflight about an experiment.

New studies live at <project>/preflight.yaml, a visible file next to the code. Older projects keep
.preflight/study.yaml, which is still read. The file uses plain names (`dollars`, `cluster`, `launch_guard`) and
plain tolerances (`0.002` means plus or minus 0.002, `1%` means within 1%). load() maps it onto the internal form the
tools use (`usd`, `rates`, `hook_mode`, `{abs: x}` / `{rel: x}`), and the internal names are accepted too.
"""
import copy
import re
from pathlib import Path

import yaml

DEFAULTS = {
    "name": None,
    "goal": None,
    "must_not_change": [],
    "outputs": [],
    "budget": {"gpu_hours": None, "usd": None},
    "rates": {
        "usd_per_gpu_hour": 2.0,
        "gpu_tdp_watts": 400,
        "pue": 1.3,
        "kg_co2_per_kwh": 0.2,
    },
    "hook_mode": "warn",
}

# plain name in the file -> internal name
TOP_ALIASES = {"cluster": "rates", "launch_guard": "hook_mode"}
BUDGET_ALIASES = {"dollars": "usd"}
RATE_ALIASES = {"dollars_per_gpu_hour": "usd_per_gpu_hour", "gpu_watts": "gpu_tdp_watts",
                "datacenter_overhead": "pue"}
FILE_NAME = "preflight.yaml"
LEGACY = Path(".preflight") / "study.yaml"
TOL = re.compile(r"^\s*(?:±|\+-|\+/-)?\s*([\d.]+(?:[eE][-+]?\d+)?)\s*(%?)\s*$")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def study_path(root: Path) -> Path:
    """The study file in use: preflight.yaml, else the legacy .preflight/study.yaml, else where a new one goes."""
    for p in (root / FILE_NAME, root / LEGACY):
        if p.is_file():
            return p
    return root / FILE_NAME


def parse_tolerance(value):
    """0.002 or "±0.002" -> {abs: 0.002}; "1%" -> {rel: 0.01}; {abs|rel: x} passes through. None if unreadable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return {"abs": float(value)}
    if isinstance(value, str) and (m := TOL.match(value)):
        x = float(m.group(1))
        return {"rel": x / 100} if m.group(2) else {"abs": x}
    if isinstance(value, dict) and value and set(value) <= {"abs", "rel"} \
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value.values()):
        return dict(value)
    return None


def normalize(data: dict) -> dict:
    """Map plain file names and tolerances onto the internal form. Unknown tolerances are left for validate()."""
    data = dict(data or {})
    for plain, internal in TOP_ALIASES.items():
        if plain in data:
            data[internal] = data.pop(plain)
    if isinstance(data.get("budget"), dict):
        data["budget"] = {BUDGET_ALIASES.get(k, k): v for k, v in data["budget"].items()}
    if isinstance(data.get("rates"), dict):
        data["rates"] = {RATE_ALIASES.get(k, k): v for k, v in data["rates"].items()}
    if isinstance(data.get("must_not_change"), str):
        data["must_not_change"] = [data["must_not_change"]]
    outs = []
    for out in data.get("outputs") or []:
        if isinstance(out, dict) and isinstance(out.get("metrics"), dict):
            out = {**out, "metrics": {m: parse_tolerance(t) or t for m, t in out["metrics"].items()}}
        outs.append(out)
    if "outputs" in data:
        data["outputs"] = outs
    return data


def load(root: Path) -> dict:
    path = study_path(root)
    data = yaml.safe_load(path.read_text()) if path.is_file() else {}
    study = _merge(DEFAULTS, normalize(data or {}))
    study["_found"] = path.is_file()
    study["_path"] = str(path)
    return study


def validate(data: dict) -> list[str]:
    errors = []
    for i, out in enumerate(data.get("outputs") or []):
        if not isinstance(out, dict) or not isinstance(out.get("path"), str):
            errors.append(f"outputs item {i + 1} needs a 'path' (the result file, e.g. results/metrics.json)")
            continue
        for metric, tol in (out.get("metrics") or {}).items():
            if parse_tolerance(tol) is None:
                errors.append(f"outputs item {i + 1}, metric '{metric}': write how much it may move, e.g. 0.002 "
                              f"(plus or minus 0.002) or 1% (within 1%); also accepted: {{abs: number}} or "
                              f"{{rel: number}}")
    for k, v in (data.get("budget") or {}).items():
        if k not in DEFAULTS["budget"] or not (v is None or isinstance(v, (int, float))):
            errors.append(f"budget.{k} is not a known number field (use gpu_hours or dollars)")
    for k, v in (data.get("rates") or {}).items():
        if k not in DEFAULTS["rates"] or not isinstance(v, (int, float)):
            errors.append(f"cluster.{k} is not a known number field")
    if data.get("goal") is not None and not isinstance(data["goal"], str):
        errors.append("goal must be a sentence of text")
    mnc = data.get("must_not_change")
    if mnc is not None and not (isinstance(mnc, list) and all(isinstance(x, str) for x in mnc)):
        errors.append("must_not_change must be a list of short text items")
    if data.get("hook_mode") not in (None, "warn", "block"):
        errors.append("launch_guard must be warn or block")
    return errors


def _scalar(v) -> str:
    if v is None:
        return ""
    return yaml.safe_dump(v, default_flow_style=True, width=1000).strip().removesuffix("...").strip()


def _tolerance_text(tol: dict) -> str:
    if "rel" in tol and "abs" not in tol:
        return f"{tol['rel'] * 100:g}%"
    if "abs" in tol and "rel" not in tol:
        return f"{tol['abs']:g}"
    return _scalar(tol)


def render(study: dict) -> str:
    """The study file as a commented, plain-language document."""
    s = study
    lines = [
        "# Preflight study file. This is the only file you need to edit.",
        "# Preflight reads it before every check. Fill in what you know and leave the rest blank.",
        "",
        "# A short name for this experiment.",
        f"name: {_scalar(s['name'])}",
        "",
        "# One sentence: what is this experiment for? Preflight uses it to explain trade-offs.",
        f"goal: {_scalar(s.get('goal'))}",
        "",
        "# Things Preflight must never suggest changing, in your own words. For example:",
        "#   the model, the dataset, the train/test split, batch size, learning rate,",
        "#   number of epochs, random seed, numerical precision",
    ]
    mnc = s.get("must_not_change") or []
    lines += ["must_not_change:"] + [f"  - {_scalar(x)}" for x in mnc] if mnc else ["must_not_change: []"]
    lines += [
        "",
        "# Result files that must come out the same after any speed-up, and how much each number may move:",
        "# 0.002 means plus or minus 0.002, and 1% means within 1%. Preflight checks any change that could",
        "# affect results against these before it recommends the change.",
    ]
    outs = s.get("outputs") or []
    if outs:
        lines.append("outputs:")
        for out in outs:
            lines.append(f"  - path: {_scalar(out['path'])}")
            lines.append("    metrics:")
            for metric, tol in (out.get("metrics") or {}).items():
                lines.append(f"      {metric}: {_tolerance_text(tol)}")
    else:
        lines += ["outputs: []", "#  - path: results/metrics.json", "#    metrics:", "#      val_accuracy: 0.002",
                  "#      loss: 1%"]
    b, r = s["budget"], s["rates"]
    lines += [
        "",
        "# The most you want to spend on one run. Leave blank for no limit.",
        "budget:",
        f"  gpu_hours: {_scalar(b.get('gpu_hours'))}",
        f"  dollars: {_scalar(b.get('usd'))}",
        "",
        "# Your cluster's prices and power figures. The defaults are rough guesses: check your cluster's website",
        "# or ask its admins.",
        "cluster:",
        f"  dollars_per_gpu_hour: {_scalar(r['usd_per_gpu_hour'])}",
        f"  gpu_watts: {_scalar(r['gpu_tdp_watts'])}            # power one GPU draws when busy",
        f"  datacenter_overhead: {_scalar(r['pue'])}   # extra energy for cooling and power delivery (PUE)",
        f"  kg_co2_per_kwh: {_scalar(r['kg_co2_per_kwh'])}       # carbon from the local electricity grid",
        "",
        "# What happens when a job is launched before Preflight has checked it:",
        "#   warn  = ask you first (recommended)",
        "#   block = refuse until the job has been checked",
        f"launch_guard: {s.get('hook_mode') or 'warn'}",
        "",
    ]
    return "\n".join(lines).replace(": \n", ":\n")


def update(root: Path, **fields) -> Path:
    """Create the study file if needed and merge the given fields into it. The file is rewritten from the template,
    so comments the researcher added are not kept (values are)."""
    path = study_path(root)
    current = normalize(yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}
    merged = _merge(DEFAULTS, current)
    merged = _merge(merged, normalize({k: v for k, v in fields.items() if v is not None}))
    if errors := validate(merged):
        raise ValueError("; ".join(errors))
    merged["outputs"] = [{**o, "metrics": {m: parse_tolerance(t) for m, t in (o.get("metrics") or {}).items()}}
                         for o in merged.get("outputs") or []]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(merged))
    return path
