# Sourced by the run_*.sh SLURM scripts.
_had_u=0; [[ $- == *u* ]] && _had_u=1; set +u     # module/conda scripts are not nounset-safe
# Activates $CONDA_ENV (default: ml_ds_proj, see environment.yml). If conda is not on PATH (e.g. in a
# batch job of a user without a personal conda install) the cluster's Anaconda module is loaded first;
# if the env does not exist, the module's base environment is used instead (it already has numpy, scipy,
# pandas, pyarrow, statsmodels, matplotlib and torch; only `spectrum`, needed by har_utils.py, is missing:
# `pip install --user spectrum`).
if ! command -v conda >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    module load "${ANACONDA_MODULE:-Anaconda3/2023.07-2}"
fi
eval "$(conda shell.bash hook)"
if ! conda activate "${CONDA_ENV:-ml_ds_proj}" 2>/dev/null; then
    echo "conda env '${CONDA_ENV:-ml_ds_proj}' not found, using $(conda info --base)" >&2
fi
echo "python: $(command -v python)"
[ "$_had_u" = 1 ] && set -u; true
