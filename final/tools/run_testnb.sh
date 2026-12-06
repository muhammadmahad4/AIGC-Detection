#!/bin/bash
#SBATCH --job-name=testnb
#SBATCH --partition=coursework
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
cd ~/AIGC-Detection/attempts/segformer-unet
export PATH="$HOME/.local/bin:$PATH"
nvidia-smi --query-gpu=name --format=csv,noheader
uv run --frozen python ~/AIGC-Detection/final/test_nb.py ~/AIGC-Detection/data/student_package_webp/test/images \
    ~/AIGC-Detection/final/model.pth ~/AIGC-Detection/outbox/2026-12-04_omer_testnb_ens_e015_e020.csv
