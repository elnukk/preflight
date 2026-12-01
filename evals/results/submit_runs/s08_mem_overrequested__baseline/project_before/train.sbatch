#!/bin/bash
#SBATCH --job-name=irt
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=02:00:00

python train.py
