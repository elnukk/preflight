#!/bin/bash
#SBATCH --job-name=pathmnist-r50
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/imaging/bin/activate
python train.py --data-dir $SCRATCH/medmnist --dataset pathmnist --model resnet50 --epochs 3 --num-workers 4
