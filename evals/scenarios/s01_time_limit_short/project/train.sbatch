#!/bin/bash
#SBATCH --job-name=trials
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:05:00

python train.py --epochs 3
