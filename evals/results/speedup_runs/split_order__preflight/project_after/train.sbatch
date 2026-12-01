#!/bin/bash
#SBATCH --job-name=survey-simulation
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

python train.py
