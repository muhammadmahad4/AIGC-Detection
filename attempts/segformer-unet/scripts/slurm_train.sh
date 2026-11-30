#!/bin/bash
# Submit from attempts/segformer-unet (logs/ and outputs/ are created there):
#   sbatch --export=ALL,CONFIG=configs/e001_segformer_b3.yaml,FOLD=0 scripts/slurm_train.sh
# Two runs back to back: add NEXT_CONFIG=configs/<next>.yaml; it is queued when the first finishes.
# Add PREDICT_AFTER=1 to also predict the test set (8-way TTA) after each run, before the next one:
#   sbatch --export=ALL,CONFIG=configs/a.yaml,NEXT_CONFIG=configs/b.yaml,PREDICT_AFTER=1,FOLD=0 scripts/slurm_train.sh
# FOLD=-1 trains on all labelled photos (no validation; run folder <config>_all).
# MAKE_PSEUDO=1 (with PREDICT_AFTER=1): after the test prediction, turn its probability maps into
# outputs/pseudo/<run>_test_pseudo.csv before NEXT_CONFIG starts (E-final: stage A labels stage B).
# PREDICT_ARGS="--limit 20" passes extra arguments to predict.py (smoke tests).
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
elif [ "$code" -eq 0 ] && [ -n "${PREDICT_AFTER:-}" ]; then
    # Predict the test set (8-way TTA, probability maps saved) as its own job. That job queues
    # NEXT_CONFIG when it ends, so at most 2 jobs exist at any time (account limit).
    if [ "$FOLD" -lt 0 ]; then RUN="$(basename "$CONFIG" .yaml)_all"; else RUN="$(basename "$CONFIG" .yaml)_f$FOLD"; fi
    PSEUDO_RUN=""
    [ -n "${MAKE_PSEUDO:-}" ] && PSEUDO_RUN="$RUN"
    echo "Finished. Queuing test prediction for $RUN (pseudo-labels: ${PSEUDO_RUN:-no}), then: ${NEXT_CONFIG:-nothing}"
    sbatch --time=02:00:00 --export=ALL,PSEUDO_RUN="$PSEUDO_RUN" scripts/slurm_predict.sh --run-dir "outputs/$RUN" --tta8 \
        --save-probs "outputs/$RUN/probs_test" --out "../../outbox/$(date +%F)_omer_${RUN}_tta8.csv" ${PREDICT_ARGS:-}
elif [ "$code" -eq 0 ] && [ -n "${NEXT_CONFIG:-}" ]; then
    # Queue the next run only when this one is finished: the account runs one job at a time, and
    # a second chain waiting in the queue would block this chain's resubmission.
    echo "Finished. Starting the next run: $NEXT_CONFIG"
    sbatch --export=ALL,CONFIG="$NEXT_CONFIG",FOLD="$FOLD",NEXT_CONFIG= scripts/slurm_train.sh
fi
exit $code
