#!/bin/bash
#SBATCH --job-name=har_featurize
#SBATCH --output=logs/featurize_logs/featurize_%A_%a.out
#SBATCH --error=logs/featurize_logs/featurize_%A_%a.err
#SBATCH --array=0-17
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
# Each array task featurizes every 18th config (task-id::n-tasks) with 8 worker processes.
# Needs output/scaler_minmax.csv (from the clean run) to exist: submit run_process_data.sh first, e.g.
#   jid=$(sbatch --parsable run_process_data.sh); sbatch --dependency=afterok:$jid run_featurize_perturbed.sh
# logs/featurize_logs/ must exist before submitting (SLURM opens the log files before the script runs).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

source env_setup.sh            # conda env (CONDA_ENV, default ml_ds_proj) or the Anaconda module
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) started $(date)"
python featurize_perturbed.py "$@"
echo "Finished $(date)"
