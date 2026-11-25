#!/bin/bash
# Submit from attempts/segformer-unet. Arguments after the script name go to scripts/predict.py:
#   sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0
#   sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0 --split val
#SBATCH --job-name=aigc-pred
#SBATCH --partition=coursework
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
[ -f pyproject.toml ] || { echo "Submit from attempts/segformer-unet"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
echo "job=$SLURM_JOB_ID node=$(hostname) args=$* start=$(date)"
uv run --frozen python scripts/predict.py "$@"
echo "exit=$? end=$(date)"

# Part of a training chain (slurm_train.sh with PREDICT_AFTER=1): start the next run now.
if [ -n "${NEXT_CONFIG:-}" ]; then
    echo "Starting the next run: $NEXT_CONFIG"
    sbatch --export=ALL,CONFIG="$NEXT_CONFIG",FOLD="${FOLD:-0}",NEXT_CONFIG= scripts/slurm_train.sh
fi
