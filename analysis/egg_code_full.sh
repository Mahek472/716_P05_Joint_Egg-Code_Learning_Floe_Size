#!/bin/bash
#SBATCH --job-name=eggcode_full
#SBATCH --partition=compute
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=eggcode_full.%j.out
# sbatch egg_code_full.sh [--limit 5] [--out DIR]

set -u
GROUP=$(groups | awk '{print $1}')
DATA=/share/$GROUP/$USER/ai4arctic_raw/nc
OUT=/share/$GROUP/$USER/eggcode_results

ENVDIR=/usr/local/usrapps/$GROUP/$USER/seaice
set +u
module load conda
eval "$(conda shell.bash hook)"
conda activate "$ENVDIR" || { echo "cannot activate $ENVDIR - does the env exist?"; exit 1; }
set -u
python -c "import numpy, pandas, xarray, netCDF4, matplotlib" || { echo "env is missing packages (matplotlib?)"; exit 1; }

cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)   cpus: $SLURM_CPUS_PER_TASK   start: $(date)"
python egg_code_full.py --data "$DATA" --out "$OUT" "$@"
echo "end: $(date)"
