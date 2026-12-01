#!/bin/bash
#SBATCH --job-name=tweets-distilbert
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/nlp/bin/activate
python train.py --data-dir $SCRATCH/hf --dataset tweet_sentiment --model distilbert-base-uncased --epochs 2
