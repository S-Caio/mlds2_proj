#!/bin/bash
#SBATCH --job-name=har_attack
#SBATCH --output=logs/attack_logs/attack_%A_%a.out
#SBATCH --error=logs/attack_logs/attack_%A_%a.err
#SBATCH --array=0-25
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
# One array task per run of run_attacks.experiment_list() (26 runs: 13 per architecture).
# Needs the trained models: submit after run_train_classifiers.sh, e.g.
#   jid=$(sbatch --parsable run_train_classifiers.sh); sbatch --dependency=afterok:$jid run_attacks.sh
# logs/attack_logs/ must exist before submitting. Afterwards: python summarize_results.py

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source env_setup.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) started $(date)"
python run_attacks.py "$@"
echo "Finished $(date)"
