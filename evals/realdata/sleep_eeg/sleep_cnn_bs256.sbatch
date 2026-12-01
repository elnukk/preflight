#!/bin/bash
#SBATCH --job-name=sleep-cnn-bs256
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.12 cuda/12.4
source ~/envs/sleep/bin/activate
python train.py --data-dir $GROUP_HOME/sleep-edf --subjects 12 --epochs 100 --batch-size 256
