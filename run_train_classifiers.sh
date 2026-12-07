#!/bin/bash
#SBATCH --job-name=har_train
#SBATCH --output=logs/train_logs/train_%A_%a.out
#SBATCH --error=logs/train_logs/train_%A_%a.err
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
# One array task per seed: trains cnn + gru + feat for median kernels 1, 3, 5, 9
#   -> models/seed<S>/, results/clean_accuracy_seed<S>.csv
# The seed changes weight initialisation and batch order (the data split is fixed).
# logs/train_logs/ must exist before submitting.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p models results cache
source env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
SEED="${SLURM_ARRAY_TASK_ID:-0}"

echo "Job ${SLURM_ARRAY_JOB_ID:-}_${SEED} on $(hostname) started $(date)"
[ -f cache/raw_windows.npz ] || python raw_windows.py
python train_classifiers.py --seed "$SEED" --models-dir "models/seed$SEED" \
    --results "results/clean_accuracy_seed$SEED.csv" "$@"
echo "Finished $(date)"
