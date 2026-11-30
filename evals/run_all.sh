#!/bin/bash
# Rerun every local evaluation in order (about 2 hours on a laptop). The accuracy eval measures wall-clock time, so
# it runs first and alone. GPU runs are separate: modal run evals/modal_gpu.py
set -e
cd "$(dirname "$0")/.."
PY=evals/.venv/bin/python
mkdir -p evals/results
echo "[1/6] launch guard";        $PY evals/hook_eval.py --baseline-ref main      > evals/results/hook_eval.log 2>&1
echo "[2/6] estimate accuracy";   $PY evals/run_accuracy.py --tag laptop-cpu      > evals/results/accuracy_laptop-cpu.log 2>&1
echo "[3/6] scenario suite";      $PY evals/run_pipeline.py                       > evals/results/pipeline.log 2>&1
echo "[4/6] retrospective";       $PY evals/run_retro.py evals/retro/corpus       > evals/results/retro.log 2>&1
echo "[5/6] agent runs";          $PY evals/run_agent.py --arms preflight baseline -j 2 > evals/results/agent.log 2>&1
echo "[6/6] judge and figures";   $PY evals/judge.py > evals/results/judge.log 2>&1; $PY evals/make_figures.py >> evals/results/judge.log 2>&1
echo "done"
