#!/usr/bin/env bash
#SBATCH --job-name=cb2-dapt
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=208g
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/dapt-%j.out
#
# Stage 3: DAPT (continued MLM) on one Delta A100x4 node via torchrun DDP.
# Submit from the repo root via: bash hpc/submit.sh hpc/pretrain.sbatch
#
# Resume-safe: --auto-resume picks up the last checkpoint in the run dir, so if
# the job hits the wall clock or is preempted, JUST SUBMIT IT AGAIN unchanged.
#
# Tunables (export before submitting; defaults reproduce the pilot v2-wsd recipe
# at the same global batch of 256 blocks/step = ~262k tokens/step @ seqlen 1024):
#   CB2_RUN        run name                     (default conflibert-v2-hpc)
#   CB2_BASE       base model or local ckpt dir (default answerdotai/ModernBERT-base;
#                  for ModernBERT-large also set CB2_BSZ=8, same packs work)
#   CB2_PACK_TAG   which packed set to train on (default "hpc", see pack_corpus.sbatch)
#   CB2_LR         peak learning rate           (default 2e-4, WSD)
#   CB2_SCHED      cosine | wsd                 (default wsd)
#   CB2_BSZ        per-device batch size        (default 16; A100-40G @ seqlen 1024)
#   CB2_GLOBAL     global blocks per opt step   (default 256)
#   CB2_WARMUP     warmup fraction              (default 0.03)
#   CB2_DECAY      WSD decay-tail fraction      (default 0.20)
#   CB2_MAX_STEPS  cap on total steps           (default -1 = one pass over the pack)
#   CB2_PRESERVE_STEPS  space-separated checkpoint steps to copy aside as trunk-<step>/
#                  before rotation, for decay branches (see hpc/preserve_ckpts.sh)
# Training stack (defaults = the ModernBERT-style fast path; hpc/check_fast.sbatch
# verifies it on a new environment, hpc/install_flash_attn.sh installs flash-attn):
#   CB2_ATTN       auto | flash_attention_2 | sdpa   (default auto: FA2 if installed)
#   CB2_DOC_ATTN   1 = attention stays inside each document of a block (default 1;
#                  needs FA2, aborts without it); 0 = whole-block attention as in the pilot
#   CB2_COMPILE    1 = torch.compile (default 1)
#   CB2_EVAL_BLOCKS  held-out blocks per periodic eval pass (default 8192 = 8.4M tokens; 0 = all)
#   CB2_EVAL_STEPS   steps between eval passes      (default 1000)
#   CB2_PREFLIGHT  1 = with doc attention on, run src/pretrain/check_attention.py on
#                  this node before training (~1 min) and stop the job if it fails (default 1)
#
# Decay-only branch from a preserved trunk checkpoint (the pilot "branch B" recipe), one line:
#   CB2_BASE=$CB2_OUT/<trunk>/trunk-15500 CB2_WARMUP=0 CB2_DECAY=1.0 CB2_MAX_STEPS=3815 CB2_PACK_TAG=anneal1b CB2_RUN=<name> bash hpc/submit.sh hpc/pretrain.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/paths.env
source "$CB2_VENV/bin/activate"

RUN="${CB2_RUN:-conflibert-v2-hpc}"
BASE="${CB2_BASE:-answerdotai/ModernBERT-base}"
TAG="${CB2_PACK_TAG:-hpc}"
LR="${CB2_LR:-2e-4}"
SCHED="${CB2_SCHED:-wsd}"
BSZ="${CB2_BSZ:-16}"
GLOBAL="${CB2_GLOBAL:-256}"
WARMUP="${CB2_WARMUP:-0.03}"       # warmup fraction of total steps
DECAY="${CB2_DECAY:-0.20}"         # WSD decay-tail fraction; 1.0 with CB2_WARMUP=0 = decay-only branch
MAXSTEPS="${CB2_MAX_STEPS:--1}"    # cap on total steps (-1 = one pass over the pack)
PRESERVE="${CB2_PRESERVE_STEPS:-}" # e.g. "15500 30500 76500": copy these checkpoints aside for decay branches
ATTN="${CB2_ATTN:-auto}"
EVAL_BLOCKS="${CB2_EVAL_BLOCKS:-8192}"
EVAL_STEPS="${CB2_EVAL_STEPS:-1000}"
FAST=()
[ "${CB2_DOC_ATTN:-1}" = 1 ] && FAST+=(--doc-attention)
[ "${CB2_COMPILE:-1}" = 1 ] && FAST+=(--compile)

TRAIN_PACK="$CB2_PACKED/train_${CB2_SEQLEN}_${TAG}"
EVAL_PACK="$CB2_PACKED/eval_random_${CB2_SEQLEN}_${TAG}"
OUT="$CB2_OUT/$RUN"

NGPU="$SLURM_GPUS_ON_NODE"
ACCUM=$(( GLOBAL / (BSZ * NGPU) ))
[ "$ACCUM" -ge 1 ] || { echo "ABORT: CB2_GLOBAL < BSZ*NGPU"; exit 1; }
[ -f "$TRAIN_PACK/meta.json" ] || { echo "ABORT: no train pack at $TRAIN_PACK (run pack_corpus.sbatch first)"; exit 1; }

export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / NGPU ))
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "== $RUN: base=$BASE lr=$LR sched=$SCHED warmup=$WARMUP decay=$DECAY max_steps=$MAXSTEPS gpus=$NGPU bsz=$BSZ accum=$ACCUM (global $GLOBAL blocks/step) attn=$ATTN ${FAST[*]:-} =="
# preflight: the attention kernels against SDPA references on this node and venv,
# so a run never trains on a silently wrong attention path
if [ "${CB2_DOC_ATTN:-1}" = 1 ] && [ "${CB2_PREFLIGHT:-1}" = 1 ]; then
  python src/pretrain/check_attention.py --base "$BASE" --pack "$TRAIN_PACK" \
    || { echo "ABORT: preflight attention check failed, nothing trained"; exit 1; }
fi
if [ -n "$PRESERVE" ]; then
  # shellcheck disable=SC2086
  bash hpc/preserve_ckpts.sh "$OUT" $PRESERVE > "$OUT/preserve.log" 2>&1 &
fi

torchrun --standalone --nproc_per_node "$NGPU" src/pretrain/train_dapt.py \
  --base "$BASE" \
  --train "$TRAIN_PACK" --eval "$EVAL_PACK" \
  --out "$OUT" \
  --scheduler "$SCHED" --lr "$LR" --decay-ratio "$DECAY" --warmup-ratio "$WARMUP" --max-steps "$MAXSTEPS" \
  --mlm-prob 0.30 --bsz "$BSZ" --accum "$ACCUM" --epochs 1 --weight-decay 0.01 \
  --save-steps 500 --eval-steps "$EVAL_STEPS" --eval-max-blocks "$EVAL_BLOCKS" --log-steps 25 \
  --attn "$ATTN" "${FAST[@]}" \
  --mem-fraction 0 --tb-root "$CB2_SCRATCH/tb" \
  --auto-resume

# finalize: copy the exported model (not the checkpoints) to CB2_MODELS
if [ -f "$OUT/model.safetensors" ]; then
  mkdir -p "$CB2_MODELS/$RUN"
  cp -f "$OUT"/*.json "$OUT"/*.safetensors "$OUT"/tokenizer* "$CB2_MODELS/$RUN"/ 2>/dev/null || true
  cp -f "$OUT/metrics.csv" "$CB2_MODELS/$RUN/metrics.csv" 2>/dev/null || true
  echo "FINALIZED -> $CB2_MODELS/$RUN  (remember: /scratch is purged -- sync finished models to /projects or the Hub)"
fi
echo "DAPT_JOB_DONE"
