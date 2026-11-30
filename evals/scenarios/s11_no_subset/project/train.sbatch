#!/bin/bash
#SBATCH --job-name=choice
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00

python train.py
