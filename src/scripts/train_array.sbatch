#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=opengpu.p
#SBATCH --account=ugrad.a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00              # partition max is 7 days
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

CONFIGS=(vit_high_epoch_CE rvit rvitB rvitS)
CFG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "Task $SLURM_ARRAY_TASK_ID -> config: $CFG on $(hostname)"

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

python -m src.train -c "$CFG"