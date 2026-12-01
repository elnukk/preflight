#!/bin/bash
#SBATCH --job-name=replication
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=10:00:00

python train.py
