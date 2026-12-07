#!/bin/bash
#SBATCH --job-name=har_stream
#SBATCH --output=logs/attack_logs/stream_%A_%a.out
#SBATCH --error=logs/attack_logs/stream_%A_%a.err
#SBATCH --array=0-8
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
# Stream-level attack (stream_attack.py), official split: 3 seeds x 3 architectures = 9 tasks.
# Needs models/seed<S>/ (run_train_classifiers.sh). Results go next to the per-window runs
# (results/runs/seed<S>/stream__...), so bootstrap_results.py picks them up.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ARCHS=(cnn gru feat)
ID="${SLURM_ARRAY_TASK_ID:-0}"
SEED=$((ID / 3)); ARCH=${ARCHS[$((ID % 3))]}
echo "Job ${SLURM_ARRAY_JOB_ID:-}_${ID} (seed $SEED, $ARCH) on $(hostname) started $(date)"
python stream_attack.py --arch "$ARCH" --seed "$SEED" --models-dir "models/seed$SEED" \
    --out-dir "results/runs/seed$SEED" "$@"
echo "Finished $(date)"
