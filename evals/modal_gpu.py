"""Real-GPU runs on Modal, for the very end once everything else is final (GPU credit is limited).

Runs inside one Modal container with an NVIDIA GPU, so the NVML adapter reads real telemetry:
  1. the test suite (checks the NVML / nvidia-smi adapters on real hardware);
  2. the estimate-accuracy eval (evals/run_accuracy.py) on the GPU configs;
  3. a real telemetry recording of each GPU scenario with preflight-record, to replace the synthetic traces.
Results are written back to evals/results/ locally.

Cost control: one container, one GPU, a hard timeout. Check the workspace first (`modal profile current`) and switch
with `modal profile activate <name>` if needed. Then:

    modal run evals/modal_gpu.py                 # default: L4 GPU, 40 min ceiling
    modal run evals/modal_gpu.py --gpu T4        # cheaper, slower
"""
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.4", "numpy", "pyyaml", "pytest", "mcp>=2.3,<3", "psutil>=5.9", "nvidia-ml-py>=13.615.71")
    .add_local_dir(str(REPO), "/preflight", ignore=[".git", "**/.venv", "**/__pycache__", "evals/results/**",
                                                     "**/.preflight/**"])
)
app = modal.App("preflight-gpu-evals", image=image)


@app.function(gpu="L4", timeout=40 * 60)
def run_all(gpu_label: str = "L4") -> dict:
    import json
    import os
    import subprocess

    os.chdir("/preflight")
    env = {**os.environ, "PYTHONPATH": "/preflight/server/src", "PREFLIGHT_ADAPTER": "nvml"}
    out = {"gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}
    out["tests"] = subprocess.run(["python", "-m", "pytest", "-q", "server/tests"], capture_output=True, text=True,
                                  env=env).stdout[-2000:]
    acc = subprocess.run(["python", "evals/run_accuracy.py", "--configs", "evals/accuracy_configs_gpu.yaml",
                          "--tag", f"gpu-{gpu_label}", "--python", "python"], capture_output=True, text=True, env=env)
    out["accuracy_log"] = acc.stdout[-6000:] + acc.stderr[-2000:]
    p = Path(f"/preflight/evals/results/accuracy_gpu-{gpu_label}.json")
    out["accuracy"] = json.loads(p.read_text()) if p.exists() else None
    traces = {}
    for name in ("s03_dataloader_bound", "s12_fp32_trap", "s14_clean_gpu"):
        proj = Path("/preflight/evals/scenarios") / name / "project"
        dest = f"/tmp/{name}.json"
        subprocess.run(["python", "-m", "preflight_mcp.record", "--out", dest, "--pattern", name, "--interval", "0.2",
                        "--", "python", "train.py"], cwd=proj, env={**env, "PREFLIGHT_SUBSET": "20000"},
                       capture_output=True, text=True, timeout=600)
        if Path(dest).exists():
            traces[name] = json.loads(Path(dest).read_text())
    out["traces"] = traces
    return out


@app.local_entrypoint()
def main(gpu: str = "L4"):
    import json

    result = run_all.with_options(gpu=gpu).remote(gpu)
    results = REPO / "evals" / "results"
    results.mkdir(parents=True, exist_ok=True)
    if result.get("accuracy"):
        (results / f"accuracy_gpu-{gpu}.json").write_text(json.dumps(result["accuracy"], indent=1))
    for name, trace in (result.get("traces") or {}).items():
        (REPO / "evals" / "traces" / f"real_{gpu}_{name}.json").write_text(json.dumps(trace, indent=1))
    (results / f"modal_gpu-{gpu}.log").write_text(
        f"GPU: {result['gpu']}\n\n== tests ==\n{result['tests']}\n\n== accuracy ==\n{result['accuracy_log']}\n")
    print(f"GPU: {result['gpu']}")
    print(result["tests"][-300:])
    print(result["accuracy_log"][-1500:])
