#!/bin/bash
#SBATCH --job-name=clean-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=1G
#SBATCH --time=02:00:00

python train.py
