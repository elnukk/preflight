#!/bin/bash
#SBATCH --job-name=goemo-distilbert
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/nlp/bin/activate
python train.py --data-dir $SCRATCH/hf --dataset goemotions --model distilbert-base-uncased --epochs 2
