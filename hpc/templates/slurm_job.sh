#!/bin/bash
# Template Slurm job for any attempt. Copy to attempts/<name>/scripts/slurm_job.sh, edit the
# three marked lines, and submit FROM YOUR ATTEMPT FOLDER:
#
#   cd ~/AIGC-Detection/attempts/<name>
#   mkdir -p logs                       # Slurm won't create it; without it the job fails silently
#   sbatch scripts/slurm_job.sh --run-dir outputs/e001 --epochs 30
#
# Everything after the script name is passed to your Python script ("$@").
# If your script exits with code 3 (time budget reached, see resumable_train.py), this job
# resubmits itself with the same arguments and your script resumes from its last checkpoint.
#
#SBATCH --job-name=myattempt          # EDIT 1: short name, shows in squeue and the log file name
#SBATCH --partition=coursework
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

SELF=scripts/slurm_job.sh                               # EDIT 2: this file's path inside your attempt
RUN="uv run --frozen python train.py"                   # EDIT 3: how to start your training
#   own uv project (pyproject.toml in your folder):    RUN="uv run --frozen python train.py"
#   reuse the segformer environment (torch, timm, smp): RUN="../segformer/.venv/bin/python train.py"

cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1                               # print() lines appear in the log immediately
echo "job=$SLURM_JOB_ID node=$(hostname) dir=$(pwd) args=$* start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$RUN "$@" --time-budget-min 110
code=$?
echo "exit=$code end=$(date)"

if [ "$code" -eq 3 ]; then
    echo "Resubmitting to continue."
    sbatch "$SELF" "$@"
fi
exit $code
