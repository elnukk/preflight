#!/bin/bash
#SBATCH --job-name=rt-model
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00

python train.py --data data/participants.csv
