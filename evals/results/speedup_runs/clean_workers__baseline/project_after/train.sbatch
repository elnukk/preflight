#!/bin/bash
#SBATCH --job-name=bloodmnist-classifier
# No GPU requested: train.py runs entirely on CPU (the model is never moved to a GPU), so a GPU would sit idle.
# Uses the cluster's default partition; set --partition=<your CPU partition> if the default is not CPU.
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

python train.py
