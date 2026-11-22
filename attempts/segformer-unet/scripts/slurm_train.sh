#!/bin/bash
# Submit from attempts/segformer-unet (logs/ and outputs/ are created there):
#   sbatch --export=ALL,CONFIG=configs/e001_segformer_b3.yaml,FOLD=0 scripts/slurm_train.sh
# The coursework partition allows 2 hours per job. Training saves every epoch and exits with
# code 3 shortly before the limit; this script then resubmits itself to continue.
#SBATCH --job-name=aigc
#SBATCH --partition=coursework
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f pyproject.toml ] || { echo "Submit from attempts/segformer-unet"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
CONFIG=${CONFIG:?set CONFIG}
FOLD=${FOLD:-0}

echo "job=$SLURM_JOB_ID node=$(hostname) config=$CONFIG fold=$FOLD start=$(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

uv run --frozen python scripts/train.py --config "$CONFIG" --fold "$FOLD" --time-budget-min 110
code=$?
echo "exit=$code end=$(date)"

if [ "$code" -eq 3 ]; then
    echo "Resubmitting to continue training."
    sbatch --export=ALL,CONFIG="$CONFIG",FOLD="$FOLD" scripts/slurm_train.sh
fi
exit $code
