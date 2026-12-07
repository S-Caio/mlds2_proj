#!/bin/bash
#SBATCH --job-name=har_train
#SBATCH --output=logs/train_logs/train_%j.out
#SBATCH --error=logs/train_logs/train_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
# Trains cnn + gru for median kernels 1, 3, 5, 9 -> models/, results/clean_accuracy.csv.
# logs/train_logs/ must exist before submitting.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p models results cache
source env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job $SLURM_JOB_ID on $(hostname) started $(date)"
python raw_windows.py            # builds cache/raw_windows.npz (seconds)
python train_classifiers.py "$@"
echo "Finished $(date)"
