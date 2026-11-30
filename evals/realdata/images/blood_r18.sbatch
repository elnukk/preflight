#!/bin/bash
#SBATCH --job-name=bloodmnist-r18
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/imaging/bin/activate
python train.py --data-dir $SCRATCH/medmnist --dataset bloodmnist --model resnet18 --epochs 20
