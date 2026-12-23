#!/bin/bash
#SBATCH --job-name=har_eval_pert
#SBATCH --output=logs/eval_logs/eval_%A_%a.out
#SBATCH --error=logs/eval_logs/eval_%A_%a.err
#SBATCH --array=0-23
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
# ASR of the clean-trained tabular models and Noam's NNs on every config in perturbed_data/caio
# (evaluate_perturbed.py); each array task takes every 24th config -> output/perturbed_eval/parts/.
# Then: python plot_asr.py. logs/eval_logs/ must exist before submitting.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

eval "$(conda shell.bash hook)"
conda activate ml_ds_proj
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) started $(date)"
python evaluate_perturbed.py "$@"
echo "Finished $(date)"
