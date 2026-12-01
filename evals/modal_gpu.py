"""Real-GPU evals on Modal: every job on its own NVIDIA GPU, so the NVML adapter reads real telemetry.

What runs (each task in its own container with one GPU, in parallel):
  1. tests       the server test suite on real hardware (NVML / nvidia-smi adapters were untested before);
  2. accuracy    profile a subset -> estimate -> run the full job and time it, for 14 real-data jobs on 8 public
                 datasets from non-computational fields (evals/accuracy_configs_realdata.yaml: medical imaging,
                 satellite images, sleep EEG, psychology and social-science text); each is also diagnosed;
  3. traces      (only with --traces) a real telemetry recording of each GPU scenario (preflight-record), which
                 can replace the synthetic traces in the scenario and agent evals (--traces real_L4). Off by
                 default: each real-data job already saves its own real GPU readings in its accuracy row.
Before that, a CPU-only step downloads the public datasets once into the Modal volume `preflight-data`.

Results are written back locally: evals/results/accuracy_gpu-<GPU>.json, evals/results/modal_gpu-<GPU>.log and
evals/traces/real_<GPU>/<job>.json.

Cost control: one GPU per task, a 30-minute ceiling per task. Use your own workspace (not a class one):

    MODAL_PROFILE=snimbali modal run evals/modal_gpu.py                 # tests + 14 real-data jobs, L4 GPUs
    MODAL_PROFILE=snimbali modal run evals/modal_gpu.py --traces        # also record the 8 scenario traces
    MODAL_PROFILE=snimbali modal run evals/modal_gpu.py --only real     # only tasks whose name contains "real"
    MODAL_PROFILE=snimbali MODAL_GPU=T4 modal run evals/modal_gpu.py    # cheaper, slower
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
GPU = os.environ.get("MODAL_GPU", "L4")  # GPU type for every task, e.g. MODAL_GPU=T4
EVALS = REPO / "evals"
# Only the real-data jobs run here. The 8 synthetic benchmark jobs (evals/accuracy_configs_gpu.yaml) were dropped:
# they repeat the laptop accuracy eval on made-up data. Add that file back to this list to include them.
CONFIGS = ["evals/accuracy_configs_realdata.yaml"]
GPU_SCENARIOS = ["s02_gpu_unused", "s03_dataloader_bound", "s04_no_checkpoint_long", "s05_slow_startup_features",
                 "s09_over_budget_config", "s12_fp32_trap", "s14_clean_gpu", "s15_history_failures"]
HF_JOBS = ("real_goemo", "real_tweets", "real_embed")  # jobs that read Hugging Face data and models

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.4", "torchvision", "numpy", "pyyaml", "pytest", "mcp>=2.3,<3", "psutil>=5.9",
                 "nvidia-ml-py>=13.615.71", "medmnist", "mne", "transformers", "datasets",
                 "sentence-transformers")
    .env({"DATA_DIR": "/data", "TORCH_HOME": "/data/torch", "HF_HOME": "/data/hf"})
    .add_local_dir(str(REPO), "/preflight", ignore=[".git", "**/.venv", "**/__pycache__", "evals/results/**",
                                                     "**/.preflight/**", "evals/realdata/data/**",
                                                     "evals/retro/**", "evals/rating_pack/**"])
)
app = modal.App("preflight-gpu-evals", image=image)
data = modal.Volume.from_name("preflight-data", create_if_missing=True)


@app.function(volumes={"/data": data}, cpu=2.0, memory=8192, timeout=60 * 60)
def prepare() -> str:
    import subprocess

    out = subprocess.run(["python", "/preflight/evals/realdata/prepare_data.py", "--data-dir", "/data"],
                         capture_output=True, text=True)
    data.commit()
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-3000:])
    return "\n".join(line for line in out.stdout.splitlines() if "ready" in line)


@app.function(gpu=GPU, cpu=4.0, memory=16384, volumes={"/data": data}, timeout=30 * 60)
def gpu_task(task: dict) -> dict:
    import os
    import subprocess

    os.chdir("/preflight")
    env = {**os.environ, "PYTHONPATH": "/preflight/server/src", "PREFLIGHT_ADAPTER": "nvml",
           "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}  # jobs read the volume only, like a cluster node
    if task["name"].startswith(HF_JOBS) and Path("/data/hf").exists():
        # the datasets library writes cache files next to the data; give each container its own copy so parallel
        # containers never write to the shared volume (about 1.5 GB, copied before any timing starts)
        import shutil

        shutil.copytree("/data/hf", "/tmp/hf", dirs_exist_ok=True)
        env["HF_HOME"] = "/tmp/hf"
    out = {**task, "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip()}
    t0 = time.time()
    if task["kind"] == "tests":
        r = subprocess.run(["python", "-m", "pytest", "-q", "server/tests"], capture_output=True, text=True, env=env)
        out["log"] = r.stdout[-3000:] + r.stderr[-1000:]
    elif task["kind"] == "accuracy":
        r = subprocess.run(["python", "evals/run_accuracy.py", "--configs", task["configs"], "--name", task["name"],
                            "--tag", "one", "--python", "python"], capture_output=True, text=True, env=env)
        out["log"] = r.stdout[-3000:] + r.stderr[-3000:]
        p = Path("/preflight/evals/results/accuracy_one.json")
        out["rows"] = json.loads(p.read_text())["rows"] if p.exists() else []
    elif task["kind"] == "trace":
        dest = f"/tmp/{task['name']}.json"
        r = subprocess.run(["python", "-m", "preflight_mcp.record", "--out", dest, "--pattern", task["name"],
                            "--interval", "0.2", "--", "python", "train.py"], cwd=task["dir"],
                           env={**env, "PREFLIGHT_SUBSET": str(task["subset"])}, capture_output=True, text=True,
                           timeout=900)
        out["log"] = r.stdout[-1500:] + r.stderr[-1500:]
        out["trace"] = json.loads(Path(dest).read_text()) if Path(dest).exists() else None
    out["task_s"] = round(time.time() - t0, 1)
    return out


def config_names(path: str) -> list[str]:
    return re.findall(r"\bname:\s*([\w-]+)", (REPO / path).read_text())


@app.local_entrypoint()
def main(only: str = "", skip_prepare: bool = False, traces: bool = False, configs: str = "", tag: str = ""):
    """--configs a.yaml,b.yaml replaces the default job list; --tag names a separate output file."""
    gpu = GPU
    config_files = configs.split(",") if configs else CONFIGS
    sys.path.insert(0, str(EVALS))
    from acc_summary import summarize

    tasks = [{"kind": "tests", "name": "tests"}]
    tasks += [{"kind": "accuracy", "name": n, "configs": c} for c in config_files for n in config_names(c)]
    if traces:
        tasks += [{"kind": "trace", "name": s, "dir": f"/preflight/evals/scenarios/{s}/project", "subset": 20000}
                  for s in GPU_SCENARIOS]
    tasks = [t for t in tasks if only in t["name"]]
    print(f"{len(tasks)} GPU tasks on {gpu}: " + ", ".join(f"{t['kind']}:{t['name']}" for t in tasks), flush=True)

    if not skip_prepare and any("real" in t["name"] for t in tasks):
        print("downloading datasets into the preflight-data volume (first time only) ...", flush=True)
        print(prepare.remote(), flush=True)

    results = EVALS / "results"
    traces_dir = EVALS / "traces" / f"real_{gpu}"
    results.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)
    acc_path = results / f"accuracy_gpu-{gpu}{tag}.json"
    rows = {r["name"]: r for r in json.loads(acc_path.read_text())["rows"]} if acc_path.exists() else {}
    log = [f"run {time.strftime('%Y-%m-%d %H:%M')} on {gpu}"]
    for res in gpu_task.map(tasks, order_outputs=False, return_exceptions=True):
        if isinstance(res, BaseException):
            print(f"  task failed: {res!r}", flush=True)
            log.append(f"== failed task ==\n{res!r}")
            continue
        status = ""
        if res["kind"] == "accuracy":
            for r in res["rows"]:
                rows[r["name"]] = r
                status = r.get("error") or (f"actual {r['actual_s']:.0f}s pred {r['pred_point_s']:.0f}s "
                                            f"err {r['rel_error']:+.0%} in_range={r['in_range']}")
            status = status or "no result"
        elif res["kind"] == "trace":
            if res.get("trace"):
                (traces_dir / f"{res['name']}.json").write_text(json.dumps(res["trace"], indent=1))
                status = f"{len(res['trace'].get('samples', []))} samples"
            else:
                status = "no trace"
        else:
            status = (res["log"].strip().splitlines() or ["?"])[-1]
        print(f"  {res['kind']:8s} {res['name']:26s} {res['task_s']:6.0f}s  {res['gpu']}  {status}", flush=True)
        log.append(f"== {res['kind']} {res['name']} ({res['gpu']}, {res['task_s']}s) ==\n{res['log']}")

    if rows:
        ordered = sorted(rows.values(), key=lambda r: (r.get("set", ""), r["name"]))
        summary = summarize(ordered, f"gpu-{gpu}{tag}")
        acc_path.write_text(json.dumps({"summary": summary, "rows": ordered}, indent=1))
        print(json.dumps(summary, indent=1))
    (results / f"modal_gpu-{gpu}{tag}.log").write_text("\n\n".join(log) + "\n")
