#!/bin/bash
#SBATCH --job-name=head-ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

python train.py
