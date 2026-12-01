#!/bin/bash
#SBATCH --job-name=eurosat-r18
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/geo/bin/activate
python train.py --data-dir $GROUP_HOME/eurosat --dataset eurosat --model resnet18 --epochs 10 --num-workers 4
