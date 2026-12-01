#!/bin/bash
#SBATCH --job-name=tiles
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00

python train.py
