# Preflight

Preflight is a Claude Code plugin for researchers who run experiments on shared GPU clusters. Before a job is
launched, it runs the job briefly on a small slice of the data, estimates what the full run will take and cost
(runtime, GPU-hours, dollars, energy, CO2), and lists what is likely to fail or be wasted. Every suggested fix is
tagged by whether it could change the study's results, and nothing is changed without the researcher's approval.

Elanu Karakus and Spurti Nimbali, CS221 (Stanford, Autumn 2026).

## Install

You need [Claude Code](https://claude.com/claude-code) and [uv](https://docs.astral.sh/uv/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`, or `brew install uv`). Then:

```bash
claude plugin marketplace add elnukk/preflight
claude plugin install preflight@preflight
```

Restart Claude Code. The first check takes a little longer while uv installs the server's Python packages.

To try it without installing, clone the repo and run `claude --plugin-dir path/to/preflight`.

## Use

In your project folder, inside Claude Code:

| Command | What it does |
|---|---|
| `/preflight:setup` | Creates `preflight.yaml`, pre-filled from your code. This is the only file you edit. |
| `/preflight:preflight train.sbatch` | Profiles the job on a subset, estimates the full run and reports what to fix. |

`preflight.yaml` holds, in plain words: the experiment's goal, things Preflight must never suggest changing
(`must_not_change`), result files that must stay the same and by how much each number may move (`0.002` or `1%`),
a budget, your cluster's prices, and the launch guard mode. See the comments in the file.

**Findings and tags.** Each finding is labeled *Will likely fail*, *Safe fix (results stay the same)* or *May change
results (check before using)*. It also says what the fix would change, and is marked *ruled out by your study file*
when it touches something listed under `must_not_change`. Fixes that may change results are recommended only after
`verify_change` reruns the original and the changed job on the same subset and finds every protected number within
its tolerance.

**Launch guard.** When Claude is about to launch a job (`sbatch`, `srun`, `torchrun`, `accelerate launch`,
`python train.py`, also through `ssh`), a hook checks the newest Preflight check of those files. The launch goes
through only if the files were checked after their last edit and the check found no failure risks; otherwise it
asks first (`warn`) or refuses (`block`), says which risks remain, and, on a cluster, how often this job was
submitted in the last 30 days and how many of those runs failed. Reading or editing job files (`cat train.sbatch`,
`git add train.sbatch`) is never stopped. Prefix a command with `PREFLIGHT_SKIP=1` to launch anyway.

**After a fix.** Once you approve a fix, Claude applies it and checks again (reusing the profile when only the
sbatch file changed). Each check also says what is at stake: GPU-hours and dollars lost if a failure risk happens,
and saved by the safe fixes. In an interactive session Claude asks which findings you will act on and which look
wrong, and records your answers in `.preflight/feedback.jsonl`.

**Telemetry.** GPU readings come from NVML or `nvidia-smi` when a GPU is present. On a machine without one, a replayed
trace is used and every report says the GPU numbers are simulated. Choose with `PREFLIGHT_ADAPTER` (`auto`, `nvml`,
`nvidia-smi`, `mock`).

**Progress lines.** To measure speed, a script prints `[preflight] total_items=N epochs=E` once and
`[preflight] step=S items=I` per batch (cumulative items), and reads `PREFLIGHT_SUBSET` to run on a subset. Preflight
suggests this two-line patch when a script lacks it.

## Repository

| Path | What it is |
|---|---|
| `.claude-plugin/plugin.json`, `marketplace.json` | Plugin manifest (declares the MCP server) and the marketplace entry used by the install commands |
| `server/src/preflight_mcp/server.py` | MCP server: tools `capabilities`, `init_study`, `profile_run`, `estimate_job`, `diagnose`, `verify_change`, `slurm_history`, `record_feedback` |
| `server/src/preflight_mcp/profile.py` | Runs a job on a subset and measures throughput, startup time, CPU, memory and GPU use |
| `server/src/preflight_mcp/estimate.py` | Turns a profile into low/point/high runtime, GPU-hours, cost, energy and CO2 |
| `server/src/preflight_mcp/diagnose.py` | Rule-based detectors, risk classes and tags linking findings to the study file |
| `server/src/preflight_mcp/verify.py` | Checks a change against the study's protected outputs and tolerances |
| `server/src/preflight_mcp/study.py` | Reads and writes the study file (`preflight.yaml`) |
| `server/src/preflight_mcp/slurm.py` | Parses `sacct` accounting history |
| `server/src/preflight_mcp/adapters/` | Telemetry adapters: NVML, nvidia-smi, mock (replays a trace) |
| `server/src/preflight_mcp/record.py` | `preflight-record`: records a real GPU trace for the mock adapter |
| `hooks/pre_launch.py` | The launch guard (Claude Code PreToolUse hook) |
| `skills/preflight/`, `skills/setup/` | The `/preflight:preflight` and `/preflight:setup` commands |
| `skills/compute-efficiency/` | The skill that encodes the measure, diagnose, propose, verify, report loop, with playbook pages |
| `benchmarks/` | Two small training jobs (pure Python, PyTorch) used in tests and demos |
| `server/tests/` | Unit and integration tests (`cd server && uv run pytest`) |
| `evals/` | Evaluation suite, described below |

## Evaluations

Set up the evaluation environment once (Python 3.12 with PyTorch):

```bash
uv venv --python 3.12 evals/.venv && VIRTUAL_ENV=evals/.venv uv pip install torch numpy pyyaml -e server
```

| Command | What it measures | Output |
|---|---|---|
| `evals/.venv/bin/python evals/hook_eval.py --baseline-ref main` | Launch-guard precision and recall on 86 labeled commands, old vs new hook | `evals/results/hook_eval.json` |
| `evals/.venv/bin/python evals/run_pipeline.py [--traces real_L4]` | Detection of planted problems in 15 scenarios by the tools alone (no LLM), with the true job size vs rules only | `evals/results/pipeline.json` |
| `evals/.venv/bin/python evals/run_accuracy.py` | Estimate vs actual runtime on 12 jobs that are run in full, plus a naive baseline | `evals/results/accuracy_laptop-cpu.json` |
| `evals/.venv/bin/python evals/run_agent.py [--traces real_L4]` | Claude Code end to end on the 15 scenarios, with Preflight and without (baseline) | `evals/results/agent_runs/` |
| `evals/.venv/bin/python evals/judge.py` | LLM judge scores for each agent run against the ground truth, and the summary table | `evals/results/agent_summary.json` |
| `modal run evals/modal_gpu.py` | On real NVIDIA GPUs (one per job): tests; estimate accuracy and diagnosis for 8 benchmark jobs and 14 real-data jobs; real telemetry traces of the GPU scenarios | `evals/results/accuracy_gpu-*.json`, `evals/traces/real_*/` |

Scenarios live in `evals/scenarios/<name>/`: `project/` is what the agent sees, `expected.yaml` is the ground truth.
GPU behaviour in scenarios comes from traces in `evals/traces/`; the synthetic ones are labeled as such, and
`--traces real_L4` swaps in real recordings from the Modal run.

Real-data jobs live in `evals/realdata/`: four scripts written in the style of lab code (image classification, sleep
staging from EEG, text classification, sentence embeddings) run as 14 jobs on 8 public datasets: PathMNIST,
BloodMNIST, DermaMNIST and OrganAMNIST (MedMNIST v2), EuroSAT, Sleep-EDF, GoEmotions and TweetEval. Each job has the
sbatch file a researcher would submit. `evals/realdata/prepare_data.py` downloads the data;
`evals/accuracy_configs_realdata.yaml` lists the jobs.

## AI-generated and human-written code

The course asks which files were fully or partially AI-generated. Claude Code (Claude Opus 5.5) was used throughout.

| Files | Origin |
|---|---|
| Initial version of `server/`, `hooks/`, `skills/compute-efficiency/`, `benchmarks/`, `.claude-plugin/plugin.json` (commit `e509023`) | TODO (Elanu): say which parts were written by hand and which with Claude Code |
| Launch-guard parsing in `hooks/pre_launch.py`; `server/src/preflight_mcp/verify.py`; the plain-language study file in `study.py`; study-file tags, short-profile guard, startup and memory thresholds in `diagnose.py`; throughput spread and power source in `profile.py` / `estimate.py`; `skills/setup/`; changes to `skills/preflight/` and `skills/compute-efficiency/`; `.claude-plugin/marketplace.json`; the tests added for these | Generated by Claude Code, reviewed by TODO |
| `evals/` (all scripts, scenarios, traces, labeled command set) and this README | Generated by Claude Code, reviewed by TODO |
