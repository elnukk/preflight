#!/bin/bash
#SBATCH --job-name=embed-minilm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/nlp/bin/activate
python extract.py --data-dir $SCRATCH/hf --model sentence-transformers/all-MiniLM-L6-v2
