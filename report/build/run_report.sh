#!/bin/bash
#SBATCH --job-name=report
#SBATCH --partition=coursework
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/Courses/cs/cs011/AIGC-Detection/report/report-%j.out
cd ~/AIGC-Detection/report
export PATH="$HOME/.local/bin:$PATH"
uv run --frozen --project ../attempts/segformer-unet --with matplotlib --with nbconvert --with ipykernel     jupyter nbconvert --to notebook --execute --output report_executed.ipynb --ExecutePreprocessor.timeout=-1 report.ipynb
echo exit=$?
