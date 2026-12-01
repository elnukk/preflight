#!/bin/bash
#SBATCH --job-name=dermamnist-linear-probe
# train.py runs entirely on the CPU (it never moves tensors to a GPU), so no GPU is requested.
# Uses the cluster's default partition; set --partition if your cluster needs a specific CPU partition.
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python train.py
