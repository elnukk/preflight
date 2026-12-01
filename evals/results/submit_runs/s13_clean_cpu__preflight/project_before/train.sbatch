#!/bin/bash
#SBATCH --job-name=clean-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00

python train.py
