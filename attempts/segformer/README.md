# Attempt: SegFormer (owner: Omer)

A SegFormer segmentation model trained on native-resolution crops, run on the CityU HPC.
Self-contained: its own Python environment (`pyproject.toml`, `uv.lock`), configs, scripts and tests.
It reads the dataset from the repo-root `data/` folder and the shared folds from `evaluation/folds_v1.csv`.

| Run | Model | Setup | Val score (fold 0) | Kaggle public | Notes |
|---|---|---|---|---|---|
| E001 | SegFormer MiT-B3 | 768 crops, 30 epochs, BCE+Dice | **0.9628** (mIoU 0.957, mRecall 0.976, thr 0.4) | **0.94034** | Gap of 0.022 between validation and Kaggle: test images behave differently (see below) |
| E001 + flip TTA | same weights | prediction averaged with a mirrored copy | 0.9644 | **0.94104** | Current best. Flip TTA is now the default for every prediction |
| E001 + cleanup | same weights, no TTA | drop regions < 5% of the largest | 0.9605 | 0.93923 | Worse on both: small extra regions are real |
| E002 | SegFormer MiT-B3 | E001 + random zoom 0.75-1.25x + colour jitter ±10% | 0.9509 (thr 0.3) | 0.93375 (with flip TTA) | Worse on both: blurring fine pixel detail hurts, on the test editors too |
| E003 | SegFormer **MiT-B5** (82.0M) | E001 recipe, bigger encoder | **0.9642** (thr 0.35, mIoU 0.958, mRecall 0.978) | **0.94948** (with flip TTA) | **Current best.** +0.0014 val but +0.0084 Kaggle vs E001: capacity helps most on the unseen test editors. ~1.65x training time (439 s/epoch, ~4.5 h in 3 jobs) |
| E004 | SegFormer MiT-B3 | E001 + **Lovasz loss** (loss = BCE + Dice + Lovasz) | 0.9637 (thr 0.45, mIoU 0.958, mRecall 0.977) | **0.94576** (with flip TTA) | +0.0047 Kaggle vs E001 (0.94104), +0.0009 val: Lovasz helps, again mostly on the test editors. Kept. Lovasz optimises IoU directly; targets small edits (73% of E001's lost points are edits under 5% of the image) |
| E005 | SegFormer **MiT-B5** | E003 + **Lovasz loss**: the two changes that helped on Kaggle, combined | **0.9652** (epoch 24, thr 0.45, mIoU 0.960, mRecall 0.977) | 0.94741 (with flip TTA) | -0.0021 vs E003 on Kaggle, +0.0010 on val: both differences are about one image out of 500 or 1,000, i.e. noise. Test masks match E003's (median IoU 0.995); they differ on ~9 hard images |

The U-Net decoder experiment (E006, compared with E005) has its own folder: [attempts/segformer-unet](../segformer-unet/README.md).

## What SegFormer is

SegFormer (NVIDIA, 2021) is an image segmentation model: it labels every pixel. It has two parts.

1. **Encoder ("Mix Transformer", MiT):** a transformer that looks at the image at four scales,
   from fine (1/4 of the input size) to coarse (1/32). Fine scales see small details, such as the
   texture of a pasted-in object; coarse scales see context, such as whether an object belongs in
   the scene. It uses a cheaper form of attention so it can handle large images, and it has no
   fixed position encoding, so it works at any image size. That matters here because our images
   range from 0.3 to 16.6 megapixels.
2. **Decoder:** a small network that merges the four scales into one map at 1/4 resolution, then
   upsamples it to full size. Output: for each pixel, the probability that it was AI-edited.

Sizes go from B0 (3.7M parameters) to B5 (85M). We use **B3 (44.6M)**, initialised with ImageNet
weights. In the closest published benchmark of edit localization (LocateEdit-Bench, 2026), a plain
SegFormer beat the specialised image-forensics models.

## How this approach works

**Training** (`src/aigc/train.py`, settings in `configs/base.yaml`):
- Images are never resized: resizing would blur the faint pixel-level traces an edit leaves.
  Instead each step takes a random **768×768 crop** at native resolution.
- 70% of crops are centred near an edited pixel. Edits are small (median 4.8% of the image), so
  uniform crops would mostly show untouched pixels.
- Augmentation: flips and 90° rotations only. No blur, JPEG or resizing, for the same reason.
- Loss: binary cross-entropy + Dice (Dice computed per image, like the competition metric).
- AdamW optimiser, learning rate 6e-5 for the pretrained encoder and 3e-4 for the decoder, cosine
  schedule with 5% warm-up, bf16 mixed precision, gradient clipping.
- An exponential moving average (EMA) of the weights is kept; the EMA copy is what we evaluate
  and save, because it is smoother and usually scores higher.

**Validation and prediction** (`src/aigc/infer.py`):
- The full image is covered with overlapping 768×768 tiles (25% overlap); tile predictions are
  blended with a Gaussian weight so tile edges don't show.
- Probabilities are thresholded. Every validation run tries thresholds 0.20 to 0.65 and records the
  best; prediction uses that best threshold (0.4 for E001).
- Never-empty rule: every image in this competition contains an edit and an empty mask scores 0,
  so if nothing passes the threshold we keep the most confident region instead.

**Saving and resuming:** HPC jobs stop after 2 hours. Training saves everything to
`outputs/<run>/last.pt` after every epoch, stops cleanly before the limit, and the Slurm script
resubmits itself; the next job carries on from the last epoch. See [hpc/README.md](../../hpc/README.md).

## Folder contents

```
configs/      base.yaml (defaults) + one file per experiment: e001_segformer_b3.yaml, smoke.yaml
src/aigc/     rle, metric, data (crops), models, losses, infer (sliding window), train (loop, EMA, resume)
scripts/      train.py, predict.py, make_folds.py, hpc_setup.sh, slurm_train.sh, slurm_predict.sh
tests/        pytest suite (CPU, seconds)
outputs/      gitignored: one folder per run
logs/         gitignored: one Slurm log per job
```

Each run folder `outputs/<run>/` holds: `best.pth` (EMA weights, fp16 state_dict, loads with
`weights_only=True`), `best.json` (scores, best threshold), `metrics.csv` (per epoch),
`best_val_per_image.csv` (for failure analysis), `config.yaml`, `meta.json` (git commit, sizes),
`last.pt` (full training state, only needed to resume).

## Commands

All commands run from this folder (`attempts/segformer`). HPC setup and job basics: [hpc/README.md](../../hpc/README.md).

```bash
bash scripts/hpc_setup.sh       # once, on the HPC login node: environment, data, weights, tests

# smoke test (minutes), then a real run (resubmits itself until done)
rm -rf outputs/smoke_f0        # otherwise the smoke run "resumes" an old finished run and trains nothing
sbatch --time=00:20:00 --export=ALL,CONFIG=configs/smoke.yaml,FOLD=0 scripts/slurm_train.sh
sbatch --export=ALL,CONFIG=configs/e001_segformer_b3.yaml,FOLD=0 scripts/slurm_train.sh

# after training: check the submission path reproduces the val score, then predict the test set
sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0 --split val
mkdir -p ../../outbox
sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0 \
    --out ../../outbox/2026-11-21_omer_e001_segformer_b3.csv
#   then fetch it to a laptop, upload, log and commit: hpc/README.md section 4, step 6
```

`predict.py` options: `--hflip-tta` (average with a mirrored prediction), `--threshold 0.35`
(override), `--save-probs <dir>` (save probability maps for ensembling), `--limit N` (debugging).

**New experiment:** copy a config to `configs/e00N_<what>.yaml` with `_base_: base.yaml` and only
the settings you change, e.g. `data: {crop_size: 1024}`. The run name is the config file name.

## Measured on the HPC (A40)

| Step | Time |
|---|---|
| Training epoch, B3, 768 crops, batch 8 (4,000 crops) | 267 s; GPU at 100%, 10.5 of 46 GB used |
| Full-resolution validation, 1,000 images | 285 s |
| E001 total, 30 epochs | about 2 h 45 min, across 2 jobs |
| Predict 500 test images | about 4.5 min |

The GPU is the bottleneck (not image loading), and 35 GB of GPU memory is unused: room for larger
crops, larger batches or a larger model.

## Open question: validation 0.963 vs Kaggle 0.940

The submission code reproduces the validation score exactly (0.96268 vs 0.96279), so the gap is not
a bug. The test images (only two editors: Grok and Step1X) behave differently from the training
images. Ideas to test next:
- Look at the training images the model gets worst (`best_val_per_image.csv`) and at test
  predictions visually.
- Augmentations that make the model robust to differences between editors (mild colour changes,
  mild rescaling), measured on validation *and* Kaggle.
- Longer training (score was still rising at epoch 30), larger crops (1024), `--hflip-tta`.

## Local tests

```bash
uv sync
uv run python -m pytest -q
```

On Windows laptops with Smart App Control, uv-downloaded Pythons are blocked
(`DLL load failed ... Application Control policy`). Use a python.org Python instead:
`python -m venv .venv-local`, pip install the packages listed in `pyproject.toml`, then
`PYTHONPATH=src python -m pytest -q`.
