#!/bin/bash
# One-time setup on the HPC LOGIN node (it has internet; compute nodes may not).
# Run from this attempt's folder:  cd attempts/segformer-unet && bash scripts/hpc_setup.sh
# The dataset lives at the repo root (../../data), shared by all attempts.
set -euo pipefail
[ -f pyproject.toml ] || { echo "Run this from attempts/segformer-unet"; exit 1; }
mkdir -p logs outputs ../../data   # Slurm will not create the log directory itself

echo "== Disk usage =="
du -sh ../../data 2>/dev/null || true

echo "== uv =="
if ! command -v uv >/dev/null 2>&1; then
    [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "== Python environment (downloads PyTorch with CUDA, a few GB; fast if cached) =="
uv sync

echo "== Dataset =="
if [ ! -f ../../data/student_package_webp/train.csv ]; then
    ZIP=$(ls ../../data/*.zip 2>/dev/null | head -1 || true)
    if [ -z "$ZIP" ]; then
        echo "No dataset in ../../data. Upload the zip there first (see hpc/README.md)."; exit 1
    fi
    unzip -q "$ZIP" -d ../../data/
fi
echo "train images: $(ls ../../data/student_package_webp/train/images | wc -l)"

echo "== Pre-download ImageNet encoder weights into the cache =="
uv run python -c "
import sys; sys.path.insert(0, 'src')
from aigc.models import build_model
for enc in ['mit_b0', 'mit_b3']:
    build_model({'arch': 'segformer', 'encoder': enc})
    print('cached', enc)
"

echo "== Tests =="
uv run pytest -q

echo "Setup done."
