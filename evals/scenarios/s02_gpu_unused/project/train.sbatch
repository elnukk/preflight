#!/bin/bash
#SBATCH --job-name=bootstrap
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=02:00:00

python train.py
