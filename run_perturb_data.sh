#!/bin/bash
#SBATCH --job-name=har_perturb
#SBATCH --output=logs/perturb_logs/perturb_%j.out
#SBATCH --error=logs/perturb_logs/perturb_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs perturbed_data

source env_setup.sh            # conda env (CONDA_ENV, default ml_ds_proj) or the Anaconda module
export OMP_NUM_THREADS=1

echo "Job $SLURM_JOB_ID on $(hostname) started $(date)"
python perturb_data.py --jobs "$SLURM_CPUS_PER_TASK" "$@"
echo "Finished $(date)"
