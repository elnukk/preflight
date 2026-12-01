"""Rule-based waste and failure detectors. They report evidence; Claude reads the code and proposes the diff."""
import ast
import re
from dataclasses import asdict, dataclass, field

from .slurm import parse_mem_mb

FAILURE_RISK, SAFE, MAY_CHANGE = "failure_risk", "safe", "may_change_results"
RISK_ORDER = {FAILURE_RISK: 0, SAFE: 1, MAY_CHANGE: 2}
LABELS = {FAILURE_RISK: "Will likely fail", SAFE: "Safe fix: results stay the same",
          MAY_CHANGE: "May change results: check before using"}

# What each finding's fix would change, in plain words, and words a researcher might use for that thing in the
# study file's must_not_change list. A match means the fix is ruled out: the finding is still reported, but no
# change touching that item may be proposed.
TOUCHES = {
    "time_limit_too_short": ("the time limit in the sbatch file", ["time limit", "--time", "walltime"]),
    "time_overrequested": ("the time limit in the sbatch file", ["time limit", "--time", "walltime"]),
    "gpu_requested_unused": ("the GPU request in the sbatch file", ["gpu", "hardware", "gres"]),
    "oversized_gpu": ("the GPU type requested", ["gpu", "hardware"]),
    "memory_overrequested": ("the memory request in the sbatch file", ["memory request", "--mem"]),
    "cpus_overrequested": ("the CPU request in the sbatch file", ["cpu request", "--cpus"]),
    "dataloader_bound": ("data loading settings (worker processes, pinned memory)",
                         ["data loading", "dataloader", "num_workers", "workers"]),
    "io_bound": ("where and how the data is read", ["data loading", "data location", "storage"]),
    "gpu_underutilized": ("nothing yet: it asks for a closer look", []),
    "low_gpu_util_history": ("nothing yet: it asks for a closer look", []),
    "memory_near_limit": ("the batch size or memory-saving settings", ["batch"]),
    "memory_headroom": ("the batch size (and usually the learning rate)", ["batch", "learning rate"]),
    "no_mixed_precision": ("numerical precision", ["precision", "fp16", "bf16", "bfloat", "float", "dtype",
                                                   "numerics"]),
    "slow_startup": ("caching of precomputed features", ["cach", "feature", "embedding"]),
    "uncached_features": ("caching of precomputed features", ["cach", "feature", "embedding"]),
    "no_checkpoint": ("adds checkpoint saving", ["checkpoint"]),
    "no_subset_flag": ("adds a small-subset option", ["subset"]),
    "no_progress_markers": ("adds two progress print lines", ["print", "logging"]),
    "profile_failed": ("the bug or setup error in the script", []),
    "over_budget": ("the size or configuration of the job", ["dataset", "epoch", "model", "configuration"]),
    "early_failures": ("how jobs are checked before submitting", []),
    "previous_failures": ("the error that made earlier runs of this job fail", []),
    "timeouts": ("time limits and checkpointing", ["time limit", "checkpoint"]),
}


def study_conflicts(finding_id: str, must_not_change: list[str]) -> list[str]:
    keywords = TOUCHES.get(finding_id, ("", []))[1]
    return [item for item in must_not_change if any(k in item.lower() for k in keywords)]


def tag(f: "Finding", must_not_change: list[str]) -> dict:
    d = asdict(f)
    d["label"] = LABELS[f.risk]
    d["changes"] = TOUCHES.get(f.id, ("see the suggestion", []))[0]
    d["conflicts_with_study"] = study_conflicts(f.id, must_not_change)
    if d["conflicts_with_study"]:
        d["verification"] = ("ruled out by the study file: do not propose a change to "
                             + ", ".join(f"'{c}'" for c in d["conflicts_with_study"]))
    elif f.risk == MAY_CHANGE:
        d["verification"] = "required before recommending (verify_change against the study's outputs)"
    else:
        d["verification"] = "not needed"
    return d

LOW_UTIL_PCT = 40
COMPUTE_BOUND_UTIL_PCT = 60
CPU_PEGGED_PCT = 85
MEM_HEADROOM_FRAC = 0.5
MEM_NEAR_LIMIT_FRAC = 0.9
MEM_OVERREQUEST_FRAC = 0.25
MEM_OVERREQUEST_MIN_EXCESS_MB = 8 * 1024  # smaller excesses barely affect scheduling
SLOW_STARTUP_S = 30
STARTUP_SHARE_OF_RUN = 0.1
MIN_CPU_SAMPLES = 10  # about 2 s of steady state at the default 0.2 s sampling interval
LONG_JOB_H = 2

CHECKPOINT = re.compile(r"torch\.save|save_pretrained|save_checkpoint|ModelCheckpoint|save_state|\.save\(|"
                        r"\bTrainer\(|save_steps|resume_from_checkpoint|ckpt_path")  # HF/Lightning Trainers checkpoint by default
RESUMABLE = re.compile(r"\.exists\(|os\.path\.isfile\(")
WRITES_OUTPUT = re.compile(r"to_csv|to_parquet|np\.save|json\.dump|pickle\.dump|\.write\(|save_\w+\(|savez")
MIXED_PRECISION = re.compile(r"autocast|GradScaler|bf16|fp16|bfloat16|float16|mixed_precision")
SUBSET = re.compile(r"PREFLIGHT_SUBSET|--(subset|debug|limit|max[-_]samples|n[-_]samples|num[-_]samples|smoke)")
FEATURES = re.compile(r"\b(embed\w*|encode|extract_features|feature_extractor|get_features|hidden_states)\b")
CACHE = re.compile(r"np\.save|np\.load|torch\.load|to_parquet|read_parquet|pickle|joblib|\.exists\(|lru_cache|"
                   r"cache_dir|load_from_disk|save_to_disk|h5py|memmap")
USES_GPU = re.compile(r"\bcuda\b|\.to\(device\)|device_map|accelerator")
GPU_FRAMEWORK = re.compile(r"^\s*(import|from)\s+(torch|jax|flax|tensorflow|keras|cupy|cudf|cuml|vllm|transformers|"
                           r"accelerate|deepspeed|lightning|pytorch_lightning|sentence_transformers|numba|triton|"
                           r"xgboost|lightgbm|onnxruntime)\b|\bcuda\b", re.M)
STDERR_PATTERNS = [
    (re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|MemoryError|Killed"), "out of memory"),
    (re.compile(r"FileNotFoundError|No such file or directory"), "missing file or path"),
    (re.compile(r"ModuleNotFoundError|ImportError"), "missing Python package"),
    (re.compile(r"CUDA error|NCCL error|device-side assert"), "CUDA/NCCL error"),
    (re.compile(r"KeyError|IndexError|TypeError|ValueError|AttributeError"), "bug in the script"),
]


@dataclass
class Finding:
    id: str
    title: str
    risk: str
    confidence: str
    evidence: list[str]
    suggestion: str
    playbook: str
    est_savings: dict = field(default_factory=dict)


def argparse_defaults(tree: ast.AST) -> dict:
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
            flag = next((a.value for a in node.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")), None)
            default = next((k.value for k in node.keywords if k.arg == "default"), None)
            if flag and isinstance(default, ast.Constant):
                out[flag.lstrip("-").replace("-", "_")] = default.value
    return out


def dataloader_calls(source: str) -> list[dict]:
    """DataLoader(...) calls with their num_workers / pin_memory settings.

    None = not set, "expr" = set from something we cannot resolve; `args.x` resolves to the argparse default.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    defaults = argparse_defaults(tree)

    def value(n):
        if n is None:
            return None
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Attribute) and n.attr in defaults:
            return defaults[n.attr]
        return "expr"

    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fname = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if fname == "DataLoader":
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                calls.append({"line": node.lineno, "num_workers": value(kw.get("num_workers")),
                              "pin_memory": value(kw.get("pin_memory"))})
    return calls


def uses_gpu(source: str | None) -> bool | None:
    """None when there is no source to read."""
    return None if source is None else bool(GPU_FRAMEWORK.search(source))


def _gpu_evidence(gpu: dict) -> tuple[str, str]:
    """Confidence ceiling and a caveat for GPU-based findings."""
    if not gpu.get("measured", True):
        return "low", f"GPU numbers are simulated ({gpu.get('adapter')} adapter)"
    return "high", ""


def _with_caveat(evidence: list[str], caveat: str) -> list[str]:
    return evidence + ([caveat] if caveat else [])


def from_profile(profile: dict, source: str | None, estimate: dict | None = None) -> list[Finding]:
    out = []
    gpu, cpu = profile.get("gpu", {}), profile.get("cpu", {})
    ceiling, caveat = _gpu_evidence(gpu)

    if profile.get("exit_code") not in (None, 0) and not profile.get("timed_out"):
        stderr = "\n".join(profile.get("stderr_tail", []))
        cause = next((label for rx, label in STDERR_PATTERNS if rx.search(stderr)), "unknown error")
        last = next((l for l in reversed(profile.get("stderr_tail", [])) if l.strip()), "")
        out.append(Finding("profile_failed", f"Profile run failed: {cause}", FAILURE_RISK, "high",
                           [f"exit code {profile['exit_code']} after {profile.get('wall_s')} s", f"stderr: {last[:300]}"],
                           "Fix the error before launching; the full job would fail the same way after queueing.",
                           "playbook/failures.md"))

    if profile.get("steps_seen", 0) == 0:
        out.append(Finding("no_progress_markers", "Throughput could not be measured", SAFE, "high",
                           ["no `[preflight] step=… items=…` lines in stdout"],
                           "Print `[preflight] total_items=N epochs=E` once and `[preflight] step=S items=I` per batch "
                           "(cumulative items). Printing only, so results are unaffected.",
                           "playbook/instrumentation.md"))

    util, cpu_pct = gpu.get("mean_util_pct"), cpu.get("mean_pct")
    if cpu.get("n_samples", MIN_CPU_SAMPLES) < MIN_CPU_SAMPLES:
        cpu_pct = None  # too short a profile to say whether the job waits or computes
    if uses_gpu(source) is False:
        if cpu_pct is not None and cpu_pct < 50:
            out.append(Finding("io_bound", "Job mostly waiting: CPU idle", SAFE, "medium",
                               [f"job CPU {cpu_pct}% (100% = one core)",
                                "script uses no GPU framework, so GPU telemetry was ignored"],
                               "Find what each step waits on (disk, network, sleeps, remote calls) and overlap or "
                               "cache it.", "playbook/dataloading.md"))
        return out + _startup(profile, source, estimate)

    loaders = dataloader_calls(source) if source else []
    if util is not None and util < LOW_UTIL_PCT:
        unset_workers = [c for c in loaders if c["num_workers"] in (None, 0)]
        evidence = [f"mean GPU utilization {util}% (median {gpu.get('median_util_pct')}%)"]
        if cpu_pct is not None:
            evidence.append(f"job CPU {cpu_pct}% (100% = one core)")
        if unset_workers:
            evidence += [f"DataLoader at line {c['line']} has num_workers={c['num_workers'] or 0}" for c in unset_workers]
        if unset_workers or (cpu_pct or 0) >= CPU_PEGGED_PCT:
            out.append(Finding("dataloader_bound", "GPU waits on CPU-side data loading", SAFE,
                               "medium" if ceiling == "low" else "high", _with_caveat(evidence, caveat),
                               "Set DataLoader num_workers to the allocated CPUs minus one, pin_memory=True, "
                               "persistent_workers=True; move per-item preprocessing out of the training loop.",
                               "playbook/dataloading.md"))
        elif cpu_pct is not None and cpu_pct < 50:
            out.append(Finding("io_bound", "GPU and CPU both mostly idle: waiting on I/O or network", SAFE,
                               "medium" if ceiling == "high" else "low", _with_caveat(evidence, caveat),
                               "Stage data to local/node scratch, cache decoded data, prefetch, or batch remote calls.",
                               "playbook/dataloading.md"))
        else:
            out.append(Finding("gpu_underutilized", "GPU underutilized, cause unclear", SAFE, "low",
                               _with_caveat(evidence, caveat),
                               "Profile one step with torch.profiler to see where time goes.",
                               "playbook/dataloading.md"))

    peak, total = gpu.get("peak_mem_mb"), gpu.get("mem_total_mb")
    if peak and total:
        frac = peak / total
        if frac > MEM_NEAR_LIMIT_FRAC:
            out.append(Finding("memory_near_limit", "GPU memory nearly full on the subset", FAILURE_RISK, ceiling,
                               _with_caveat([f"peak {peak:.0f} of {total:.0f} MB ({frac:.0%})"], caveat),
                               "Longer sequences or larger batches at full scale may run out of memory. Reduce batch "
                               "size with gradient accumulation, or enable activation checkpointing.",
                               "playbook/memory.md"))
        elif frac < MEM_HEADROOM_FRAC and (util is None or util < 90):
            out.append(Finding("memory_headroom", "Room for a larger batch", MAY_CHANGE, ceiling,
                               _with_caveat([f"peak {peak:.0f} of {total:.0f} MB ({frac:.0%})"], caveat),
                               "A larger batch can raise throughput, but changes optimization dynamics (learning-rate "
                               "scaling). Only recommend after verifying metrics within the study's tolerances.",
                               "playbook/memory.md"))
        if total and peak < 0.25 * total and gpu.get("n_gpus", 1) == 1:
            out.append(Finding("oversized_gpu", "Job may fit on a smaller GPU or a MIG slice", SAFE, ceiling,
                               _with_caveat([f"uses {peak:.0f} MB of a {total:.0f} MB GPU"], caveat),
                               "Request a smaller GPU type or MIG partition if the cluster offers one; usually shorter "
                               "queues and the same results.", "playbook/slurm-requests.md"))

    return out + _startup(profile, source, estimate)


def _startup(profile: dict, source: str | None, estimate: dict | None = None) -> list[Finding]:
    """Setup time matters relative to the whole run: 55 s is noise in a 2 h job but a third of a 3 min job."""
    out = []
    ttfs, wall = profile.get("time_to_first_step_s"), profile.get("wall_s") or 0
    full_s = (((estimate or {}).get("runtime_h") or {}).get("point") or 0) * 3600
    if full_s:
        slow = ttfs is not None and ttfs > max(SLOW_STARTUP_S, STARTUP_SHARE_OF_RUN * full_s)
        share = f"{ttfs / full_s:.0%} of the estimated full run" if ttfs is not None else ""
    else:
        slow = ttfs is not None and ttfs > max(SLOW_STARTUP_S, 0.25 * wall)
        share = f"{ttfs / max(wall, 1e-9):.0%} of the profile" if ttfs is not None else ""
    if slow:
        evidence = [f"{ttfs:.0f} s before the first training step ({share})"]
        if source and FEATURES.search(source) and not CACHE.search(source):
            evidence.append("script computes features/embeddings with no sign of caching them to disk")
        out.append(Finding("slow_startup", "Expensive setup before training starts", SAFE, "medium", evidence,
                           "Cache extracted features or preprocessed data to disk and reuse them across runs "
                           "(key the cache on model + data version).", "playbook/caching.md"))
    return out


def from_source(source: str, estimate: dict | None) -> list[Finding]:
    out = []
    long_job = estimate and ((estimate.get("runtime_h") or {}).get("high") or 0) > LONG_JOB_H
    if long_job and not CHECKPOINT.search(source):
        evidence = [f"estimated up to {estimate['runtime_h']['high']} h", "no checkpoint-saving call found"]
        confidence = "medium"
        if RESUMABLE.search(source) and WRITES_OUTPUT.search(source):
            confidence = "low"
            evidence.append("the script checks for existing files and writes outputs, so it may already skip work "
                            "finished by an earlier run; check before changing anything")
        out.append(Finding("no_checkpoint", "Long job without checkpointing", FAILURE_RISK, confidence, evidence,
                           "Save model/optimizer state (or finished outputs) periodically and resume from them, so a "
                           "timeout or preemption does not discard the run.", "playbook/failures.md"))
    if not SUBSET.search(source):
        out.append(Finding("no_subset_flag", "No way to run on a small subset", SAFE, "medium",
                           ["no subset/debug/limit argument and PREFLIGHT_SUBSET is not read"],
                           "Read PREFLIGHT_SUBSET (or add --subset) so debugging and profiling do not process the "
                           "full dataset.", "playbook/instrumentation.md"))
    if FEATURES.search(source) and not CACHE.search(source):
        out.append(Finding("uncached_features", "Features/embeddings recomputed every run", SAFE, "low",
                           ["feature/embedding computation found, no disk caching found"],
                           "Compute features once, save them (np.save / parquet) and load them on later runs.",
                           "playbook/caching.md"))
    return out


def from_estimate(estimate: dict) -> list[Finding]:
    out = []
    runtime, limit = estimate.get("runtime_h") or {}, (estimate.get("sbatch") or {}).get("time_limit_h")
    if limit and runtime.get("high") and runtime["high"] > limit:
        out.append(Finding("time_limit_too_short", "Job will likely hit its time limit", FAILURE_RISK, "high",
                           [f"estimated {runtime.get('low')}–{runtime['high']} h vs --time {limit:.2f} h"],
                           f"Raise --time to about {runtime['high'] * 1.2:.2f} h (estimate +20%), or checkpoint and "
                           "resume across jobs.", "playbook/failures.md",
                           {"gpu_hours_at_risk": round(limit * estimate["inputs"]["gpus"], 3)}))
    for w in estimate.get("warnings", []):
        if "budget" in w:
            out.append(Finding("over_budget", "Estimate exceeds the study budget", FAILURE_RISK, "medium", [w],
                               "Check the configuration with the researcher before launching.", "playbook/failures.md"))
    return out


def from_history(summary: dict, job_name: str | None = None) -> list[Finding]:
    out = []
    n = summary.get("n_jobs", 0)
    if n == 0:
        return out
    mine = (summary.get("by_name") or {}).get(job_name) if job_name else None
    if mine and mine["failed"]:
        evidence = [f"job '{job_name}' was submitted {mine['runs']} times before: {', '.join(mine['states'])}"]
        if mine["completed"]:
            evidence.append(f"runs that finished took a median of {mine['median_elapsed_h']} h")
        out.append(Finding("previous_failures", "This job has failed before", FAILURE_RISK,
                           "high" if mine["failed"] >= 2 else "medium", evidence,
                           "Look at the last failed run's log (slurm-<jobid>.out) and fix that error before "
                           "resubmitting; a short profile_run reproduces most early failures in seconds.",
                           "playbook/failures.md"))
    if summary["n_early_failures"]:
        out.append(Finding("early_failures", "Jobs failing in their first minutes", FAILURE_RISK, "high",
                           [f"{summary['n_early_failures']} of {n} jobs failed within 10 minutes",
                            f"{summary['gpu_hours_failed']} GPU-hours spent in failed jobs"],
                           "Run a short profile (profile_run) before each submission; most early failures are "
                           "path, package or config errors visible in seconds.", "playbook/failures.md",
                           {"gpu_hours_failed": summary["gpu_hours_failed"]}))
    if summary["n_timeouts"]:
        out.append(Finding("timeouts", "Jobs hitting their time limit", FAILURE_RISK, "high",
                           [f"{summary['n_timeouts']} of {n} jobs ended in TIMEOUT"],
                           "Estimate runtime before launching and checkpoint long jobs.", "playbook/failures.md"))
    if n >= 3 and (eff := summary.get("median_cpu_eff")) is not None and eff < 0.25:
        out.append(Finding("cpus_overrequested", "CPUs requested but mostly idle", SAFE, "medium",
                           [f"median CPU efficiency {eff:.0%} across {n} jobs"],
                           "Request fewer CPUs (--cpus-per-task), unless DataLoader workers should be using them.",
                           "playbook/slurm-requests.md"))
    if n >= 3 and (eff := summary.get("median_mem_eff")) is not None and eff < 0.25:
        out.append(Finding("memory_overrequested", "Memory requested but unused", SAFE, "medium",
                           [f"median memory efficiency {eff:.0%} across {n} jobs"],
                           "Lower --mem to about 1.5× the observed peak; smaller requests schedule sooner.",
                           "playbook/slurm-requests.md"))
    if n >= 3 and (frac := summary.get("median_time_used_frac")) is not None and frac < 0.25:
        out.append(Finding("time_overrequested", "Time limits far above actual runtime", SAFE, "medium",
                           [f"median job used {frac:.0%} of its time limit"],
                           "Set --time closer to the estimate (+20%); shorter limits fit backfill and start sooner.",
                           "playbook/slurm-requests.md"))
    if (util := summary.get("median_gpu_util_pct")) is not None and util < LOW_UTIL_PCT:
        out.append(Finding("low_gpu_util_history", "Past GPU jobs mostly idle", SAFE, "high",
                           [f"median GPU utilization {util}% across GPU jobs (Slurm accounting)"],
                           "Profile the most expensive job and check data loading.", "playbook/dataloading.md"))
    return out


def local_imports(source: str, folder) -> tuple[str, list[str]]:
    """Source of modules the script imports from its own folder, and local-looking imports that were not found.

    `from functions import *` hides GPU code in functions.py; reading it avoids a false "GPU never used".
    """
    from pathlib import Path
    folder = Path(folder)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "", []
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level:
            names.add((node.module or "").split(".")[0])
    found, missing = [], []
    for name in sorted(n for n in names if n):
        for cand in (folder / f"{name}.py", folder / name / "__init__.py"):
            if cand.is_file():
                found.append(cand.read_text(errors="replace"))
                break
        else:
            star = re.search(rf"^\s*from\s+{re.escape(name)}\s+import\s+\*", source, re.M)
            if star:
                missing.append(name)
    return "\n".join(found), missing


def from_requests(sbatch: dict, profile: dict | None, source: str | None, estimate: dict | None,
                  unresolved_imports: list[str] | None = None) -> list[Finding]:
    """Compare what the sbatch file requests with what one profiled run used."""
    out = []
    gpus = sbatch.get("gpus")
    if gpus and uses_gpu(source) is False:
        gpu_hours = ((estimate or {}).get("gpu_hours") or {}).get("point")
        evidence = [f"sbatch requests {gpus} GPU(s)", "the script imports no GPU framework and never mentions CUDA"]
        if unresolved_imports:
            evidence.append("it imports modules Preflight could not read (" + ", ".join(unresolved_imports) +
                            "), which may use the GPU")
        out.append(Finding("gpu_requested_unused", "GPU requested but the script never uses one", SAFE,
                           "low" if unresolved_imports else "medium", evidence,
                           "Drop --gres/--gpus and run on a CPU partition, unless the sbatch script also runs other "
                           "GPU programs.", "playbook/slurm-requests.md",
                           {"gpu_hours": gpu_hours} if gpu_hours else {}))
    req = parse_mem_mb(sbatch["mem"]) if sbatch.get("mem") else None
    peak = ((profile or {}).get("cpu") or {}).get("peak_rss_mb")
    if req and peak and peak < MEM_OVERREQUEST_FRAC * req and req - 1.5 * peak >= MEM_OVERREQUEST_MIN_EXCESS_MB:
        out.append(Finding("memory_overrequested", "Memory requested but unused", SAFE, "low",
                           [f"--mem={sbatch['mem']} ({req:.0f} MB) vs {peak:.0f} MB peak in the profile",
                            "measured on a subset; the full run may need more"],
                           "Lower --mem to about 1.5× the full-run peak; confirm with MaxRSS from sacct after the first "
                           "full run.", "playbook/slurm-requests.md"))
    return out


def mixed_precision_finding(profile: dict, source: str) -> Finding | None:
    gpu = profile.get("gpu", {})
    util = gpu.get("mean_util_pct")
    if not (util and util >= COMPUTE_BOUND_UTIL_PCT and USES_GPU.search(source) and not MIXED_PRECISION.search(source)):
        return None
    ceiling, caveat = _gpu_evidence(gpu)
    return Finding("no_mixed_precision", "Compute-bound in full precision", MAY_CHANGE, ceiling,
                   _with_caveat([f"mean GPU utilization {util}%", "no autocast/bf16 found"], caveat),
                   "bf16 autocast often gives 1.5–2× on recent GPUs but changes numerics; verify metrics against "
                   "the study's tolerances first.", "playbook/precision.md")


def diagnose(profile: dict | None = None, estimate: dict | None = None, source: str | None = None,
             history_summary: dict | None = None, sbatch: dict | None = None, study: dict | None = None,
             extra_source: str = "", unresolved_imports: list[str] | None = None,
             job_name: str | None = None) -> dict:
    """extra_source: text of local modules the script imports; it counts for the text-based checks.
    job_name: the Slurm job name (default: from the sbatch file), to look up earlier runs of this job."""
    findings: list[Finding] = []
    if source is not None and extra_source:
        source = source + "\n" + extra_source
    if profile:
        findings += from_profile(profile, source, estimate)
        if source and (f := mixed_precision_finding(profile, source)):
            findings.append(f)
    if source:
        findings += from_source(source, estimate)
    if estimate:
        findings += from_estimate(estimate)
    if history_summary:
        findings += from_history(history_summary, job_name or (sbatch or (estimate or {}).get("sbatch") or {}).get("job_name"))
    if sbatch := sbatch or (estimate or {}).get("sbatch"):
        findings += from_requests(sbatch, profile, source, estimate, unresolved_imports)

    seen, unique = set(), []
    for f in findings:
        if f.id not in seen:
            seen.add(f.id)
            unique.append(f)
    if any(f.id == "slow_startup" for f in unique):
        unique = [f for f in unique if f.id != "uncached_features"]
    unique.sort(key=lambda f: RISK_ORDER[f.risk])
    must_not_change = [str(x) for x in (study or {}).get("must_not_change") or []]
    tagged = [tag(f, must_not_change) for f in unique]
    counts = {r: sum(f.risk == r for f in unique) for r in RISK_ORDER}
    counts["ruled_out_by_study"] = sum(bool(t["conflicts_with_study"]) for t in tagged)
    return {"findings": tagged, "counts": counts, "waste": waste_summary(unique, study)}


def waste_summary(findings: list["Finding"], study: dict | None) -> dict:
    """GPU-hours (and dollars) at stake in this check: lost if a failure risk happens, saved by the safe fixes."""
    rate = (((study or {}).get("rates") or {}).get("usd_per_gpu_hour")) or 2.0
    at_risk = sum(f.est_savings.get("gpu_hours_at_risk") or 0 for f in findings if f.risk == FAILURE_RISK)
    avoidable = sum(f.est_savings.get("gpu_hours") or 0 for f in findings if f.risk == SAFE)
    past = sum(f.est_savings.get("gpu_hours_failed") or 0 for f in findings)
    out = {"gpu_hours_at_risk": round(at_risk, 3), "usd_at_risk": round(at_risk * rate, 2),
           "gpu_hours_avoidable": round(avoidable, 3), "usd_avoidable": round(avoidable * rate, 2)}
    if past:
        out.update(gpu_hours_spent_on_failed_jobs=round(past, 3), usd_spent_on_failed_jobs=round(past * rate, 2))
    out["basis"] = ("at risk: GPU-hours allocated before the job is killed (time limit); avoidable: GPU-hours of a "
                    "GPU the script never uses; spent on failed jobs: from Slurm history")
    return out
