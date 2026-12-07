#!/bin/bash
#SBATCH --job-name=har_cv
#SBATCH --output=logs/cv_logs/cv_%A_%a.out
#SBATCH --error=logs/cv_logs/cv_%A_%a.err
#SBATCH --array=0-4
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
# Subject cross-validation: one task per fold (raw_windows.fold_split: 6 test subjects per fold, so
# every one of the 30 subjects is a test subject exactly once). Per fold, seed 0:
#   train cnn/gru/feat (median k 1,3,5,9) -> models/fold<F>/
#   run_attacks.py main + defense             -> results/runs_cv/fold<F>/
#   stream_attack.py                          -> results/runs_cv/fold<F>/
# Then: python bootstrap_results.py --runs results/runs_cv --out results/cv   (bootstrap over all 30 subjects)
# logs/cv_logs/ must exist before submitting. Re-submitting is cheap: existing models are loaded and
# finished runs skipped. (--task-id/--n-tasks are explicit: run_attacks.py would otherwise read the
# SLURM array id of THIS job and run only a slice of the fold's runs.)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results/cv
source env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
F="${SLURM_ARRAY_TASK_ID:-0}"
echo "Job ${SLURM_ARRAY_JOB_ID:-}_${F} (fold $F) on $(hostname) started $(date)"
python train_classifiers.py --fold "$F" --seed 0 --models-dir "models/fold$F" --results "results/cv/clean_accuracy_fold$F.csv"
python run_attacks.py --task-id 0 --n-tasks 1 --fold "$F" --seed 0 --only main,defense --models-dir "models/fold$F" --out-dir "results/runs_cv/fold$F"
for A in cnn gru feat; do
    python stream_attack.py --fold "$F" --seed 0 --arch "$A" --models-dir "models/fold$F" --out-dir "results/runs_cv/fold$F"
done
echo "Finished $(date)"
