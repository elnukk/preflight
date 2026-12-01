#!/bin/bash
#SBATCH --job-name=bloodmnist-pilot
# No GPU requested: train.py runs entirely on the CPU (the model is never moved to a GPU), so a GPU would sit idle.
# This uses the cluster's default partition; if that is GPU-only, add your CPU partition here, e.g. --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

python train.py
