#!/bin/bash
#SBATCH --job-name=har_tabular
#SBATCH --output=logs/tabular_logs/tabular_%A_%a.out
#SBATCH --error=logs/tabular_logs/tabular_%A_%a.err
#SBATCH --array=0-17
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
# Tabular classifiers (svm_rbf, svm_linear, xgb, rf, logreg, mlp) on our 561 clean features, same subject splits
# and seeds as the NN runs (train_classifiers.py): array task i -> split = i // 3 - 1 (-1 = official,
# 0..4 = CV fold), seed = i % 3. Needs output/har_features_scaled.parquet (run_process_data.sh first).
#   -> output/tabular/models/<split>/seed<S>/<arch>.joblib, output/tabular/results/clean_accuracy_tabular.csv
# logs/tabular_logs/ must exist before submitting.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

eval "$(conda shell.bash hook)"
conda activate ml_ds_proj
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

I="${SLURM_ARRAY_TASK_ID:-0}"
FOLD=$(( I / 3 - 1 ))
SEED=$(( I % 3 ))
echo "Job ${SLURM_ARRAY_JOB_ID:-}_${I} (fold $FOLD, seed $SEED) on $(hostname) started $(date)"
python train_tabular.py --fold "$FOLD" --seed "$SEED" "$@"
echo "Finished $(date)"
