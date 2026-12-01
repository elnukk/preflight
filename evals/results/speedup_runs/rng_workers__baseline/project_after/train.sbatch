#!/bin/bash
#SBATCH --job-name=bloodmnist-replication
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# Match torch/BLAS thread pools to the CPUs Slurm actually gave us (avoids oversubscription).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# Keep the default --num-workers 0: the random flips use NumPy's global RNG inside __getitem__,
# and worker processes would each get a copy of that RNG state, changing the augmentation.
python train.py
