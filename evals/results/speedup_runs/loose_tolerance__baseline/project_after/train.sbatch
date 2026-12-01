#!/bin/bash
#SBATCH --job-name=bloodmnist-pilot
# No GPU: train.py runs entirely on CPU (it always has), so a GPU allocation sat idle.
# Uses the cluster's default partition; set --partition=<your CPU partition> if needed.
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

python train.py
