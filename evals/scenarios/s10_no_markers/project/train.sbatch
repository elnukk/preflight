#!/bin/bash
#SBATCH --job-name=perm
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00

python train.py --permutations 200000
