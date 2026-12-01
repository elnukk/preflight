#!/bin/bash
#SBATCH --job-name=lesions
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00

python train.py --epochs 60 --num-samples 200000
