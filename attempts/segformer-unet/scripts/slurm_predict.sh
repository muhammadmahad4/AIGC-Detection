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
code=$?
echo "exit=$code end=$(date)"

# Chain with MAKE_PSEUDO=1 (set by slurm_train.sh): this run's test maps -> pseudo-labels for the next run,
# using the run's own threshold from best.json.
if [ "$code" -eq 0 ] && [ -n "${PSEUDO_RUN:-}" ]; then
    THR=$(uv run --frozen python -c "import json; print(json.load(open('outputs/$PSEUDO_RUN/best.json'))['best_thr'])")
    echo "Pseudo-labels from $PSEUDO_RUN at threshold $THR"
    uv run --frozen python scripts/make_pseudo.py --probs-dir "outputs/$PSEUDO_RUN/probs_test" \
        --threshold "$THR" --out "outputs/pseudo/${PSEUDO_RUN}_test_pseudo.csv"
    code=$?
fi

# Part of a training chain (slurm_train.sh with PREDICT_AFTER=1): start the next run, only if all went well.
if [ -n "${NEXT_CONFIG:-}" ]; then
    if [ "$code" -ne 0 ]; then
        echo "Prediction or pseudo-labelling failed (exit $code): NOT starting $NEXT_CONFIG"
        exit $code
    fi
    echo "Starting the next run: $NEXT_CONFIG"
    sbatch --export=ALL,CONFIG="$NEXT_CONFIG",FOLD="${FOLD:-0}",NEXT_CONFIG=,MAKE_PSEUDO= scripts/slurm_train.sh
fi
exit $code
