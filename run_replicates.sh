#!/bin/bash
#SBATCH --job-name=har_replicates
#SBATCH --output=logs/replicate_logs/rep_%A_%a.out
#SBATCH --error=logs/replicate_logs/rep_%A_%a.err
#SBATCH --array=0-9
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
# One perturbation replicate per array task (array index = seed): perturb, featurize, evaluate, drop the data.
# Results -> output/replicates/<grid>/. logs/replicate_logs/ must exist before submitting.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

eval "$(conda shell.bash hook)"
conda activate ml_ds_proj
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) started $(date)"
python run_replicates.py "$@"
echo "Finished $(date)"
