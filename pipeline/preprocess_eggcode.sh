#!/bin/bash
#SBATCH --job-name=eggcode_prep
#SBATCH --partition=compute
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=eggcode_prep.%j.out
# sbatch preprocess_eggcode.sh [--limit 5] [--out DIR]

set -u
GROUP=$(groups | awk '{print $1}')
DATA=/share/$GROUP/$USER/ai4arctic_raw/nc
OUT=/share/$GROUP/$USER/eggcode_targets
RTT=/share/$GROUP/$USER/rtt_sic

ENVDIR=/usr/local/usrapps/$GROUP/$USER/seaice
set +u
module load conda
eval "$(conda shell.bash hook)"
conda activate "$ENVDIR" || { echo "cannot activate $ENVDIR - does the env exist?"; exit 1; }
set -u
python -c "import numpy, pandas, xarray, netCDF4" || { echo "env is missing packages"; exit 1; }

cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)   cpus: $SLURM_CPUS_PER_TASK   start: $(date)"
python preprocess_eggcode.py --data "$DATA" --out "$OUT" --rtt "$RTT" "$@"
echo "end: $(date)"
