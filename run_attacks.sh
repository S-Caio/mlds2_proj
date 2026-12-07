#!/bin/bash
#SBATCH --job-name=har_attack
#SBATCH --output=logs/attack_logs/attack_%A_%a.out
#SBATCH --error=logs/attack_logs/attack_%A_%a.err
#SBATCH --array=0-197
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
# 66 runs (run_attacks.py --list) x 3 seeds = 198 array tasks; task i -> seed i / 66, run i % 66.
# Runs whose summary.csv already exists are skipped, so re-submitting only computes new runs.
# The seed selects models/seed<S>/ and the attack randomness (random draw + search).
# Needs the trained models: submit after run_train_classifiers.sh, e.g.
#   jt=$(sbatch --parsable run_train_classifiers.sh); sbatch --dependency=afterok:$jt run_attacks.sh
# logs/attack_logs/ must exist before submitting.
# Afterwards: python summarize_results.py && python bootstrap_results.py

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

NRUNS=$(python run_attacks.py --list | wc -l)
ID="${SLURM_ARRAY_TASK_ID:-0}"
SEED=$((ID / NRUNS)); TASK=$((ID % NRUNS))
echo "Job ${SLURM_ARRAY_JOB_ID:-}_${ID} (seed $SEED, run $TASK/$NRUNS) on $(hostname) started $(date)"
python run_attacks.py --seed "$SEED" --task-id "$TASK" --n-tasks "$NRUNS" \
    --models-dir "models/seed$SEED" --out-dir "results/runs/seed$SEED" "$@"
echo "Finished $(date)"
