# Attempt: SegFormer encoder + U-Net decoder (owner: Omer)

Same pipeline as [attempts/segformer](../segformer/README.md) (copied 23 Nov 2026), with one
architectural change: the **decoder**. The encoder is still a fully fine-tuned MiT transformer
(MiT-B5 by default here), pretrained on ImageNet-1k.

| Run | Model | Setup | Val score (fold 0) | Kaggle public | Notes |
|---|---|---|---|---|---|
| E006 | U-Net decoder + MiT-B5 + Lovasz | E005 recipe, decoder swapped | **0.9672** (epoch 29, thr 0.4, mIoU 0.963, mRecall 0.978) | **0.94979** (with flip TTA) | New best. vs E005 (only the decoder differs): +0.0020 val, +0.0024 Kaggle |
| E007 | U-Net decoder + MiT-B5 + Lovasz | E006 trained for **50 epochs** instead of 30 | **0.9702** (epoch 44, thr 0.4, mIoU 0.966, mRecall 0.981) | **0.95435** (with flip TTA) | **New best, rank 10.** +0.0030 val, +0.0046 Kaggle vs E006. Val flat from epoch 39 (0.9699 → 0.9702 → 0.9702): 50 epochs is about the limit. ~8 h in 5 jobs |
| E008 | U-Net decoder + MiT-B5 + Lovasz | E007 + **pseudo-labelled public test images** (E007's predictions, most confident 80%) | 0.9699 (epoch 39) | **0.96052** (with flip TTA) | **New best.** +0.0062 Kaggle vs E007, val unchanged (-0.0003): the gain is on the test editors (Grok, Step1X), as intended. Kaggle slightly optimistic: it trained on those 500 images. ~9 h |
| E009 | E008 weights | **8-way TTA** (all flips + 90° rotations) instead of one flip; prediction only | not run | **0.96100** | +0.0005 vs E008 (one flip): within noise, but not worse, so 8-way TTA is kept for final predictions. `predict.py --tta8`, ~4x slower |
| E010 | U-Net decoder + MiT-B5 + Lovasz | **Pseudo-labels round 2**: labeller E008 (not E007), each pseudo image shown twice per epoch | **0.9710** (epoch 44, thr 0.45, mIoU 0.967, mRecall 0.980) | **0.96545** (8-way TTA) | **New best.** +0.0045 vs E009 (same TTA): a second round with a better teacher still helps | ~9.5 h. Chained: then E010 test prediction, then E011 |
| E011 | U-Net decoder + **ConvNeXt-Large** (ImageNet-22k, 203M) + Lovasz | E010's pseudo-labels, 30 epochs, batch 4 x 2 accumulation, val every 10 | **0.9788** (epoch 29, thr 0.4, mIoU 0.976, mRecall 0.986) | 0.51912: **broken file, not the model** | best.pth saved in fp16 overflowed (decoder BatchNorm running_var > 65,504 → inf in 210 channels); predict.py scored the same validation photos 0.539. Fixed: `compact_state` keeps such tensors in fp32; `scripts/export_best.py` rebuilds best.pth from last.pt | Bigger encoder. ~2x B5 per step, ~11 h |

## Why a U-Net decoder

E001's validation errors are concentrated in **small edits**: 73% of its lost points come from edits
covering under 5% of the image, while edits over 20% score 0.987. SegFormer's own decoder is very
light: it merges the encoder's four scales into one map at **1/4 resolution** and then enlarges it 4×
to full size. On a 150×150-pixel edit, a few pixels of blurry boundary are a large share of its area.

A **U-Net decoder** rebuilds the mask step by step (1/32 → 1/16 → 1/8 → 1/4 → 1/2 → full size).
At each step it adds back detail from the matching encoder stage through "skip connections", and
its last layers work at full resolution, so boundaries can be sharper. Cost: about 3M more
parameters (84.7M total with B5) and somewhat slower training, since part of it runs at full
resolution.

## Differences from attempts/segformer

- `configs/base.yaml`: `model.arch: unet`, `model.encoder: mit_b5`. Everything else identical,
  including the Lovasz option (`loss.lovasz_weight`, off by default; E006 turns it on).
- Code in `src/`, `scripts/`, `tests/` is the same as segformer on 23 Nov. Fixes made in one folder
  must be copied to the other by hand.

## Next runs (decided 25 Nov 2026)

Kaggle public is the target (it is built like the hidden test set). In this order:

1. **E008** (done, Kaggle 0.96052): pseudo-labels from E007. Kept 400 of 500 test images (confidence >= 0.844;
   quantiles 10/25/50/75%: 0.726 / 0.881 / 0.951 / 0.980).
2. **E009** (done, Kaggle 0.96100): 8-way TTA on E008. Within noise but kept.
3. **E010** (done, val 0.9710, Kaggle 0.96545): pseudo-labels round 2 (labeller E008), then **E011**: ConvNeXt-Large encoder with the
   same labels. Submitted as one chain (25 Nov): the account runs one job at a time, so E010 trains,
   predicts the test set, then starts E011, which predicts at the end too (`NEXT_CONFIG`,
   `PREDICT_AFTER` in `scripts/slurm_train.sh`).
4. **E012: 1024 crops** instead of 768, for more context. ~12 h.
5. Then `omer-final` (best recipe on all 5,000 images + pseudo-labels), and ensembling in the last week.

## Pseudo-labels (E008)

`scripts/make_pseudo.py` turns a run's saved test probability maps (`predict.py --save-probs`) into
a training CSV: same threshold and never-empty rule as the submission, keeping the most confident
80% of images. Set `data.pseudo_csv` in a config to add them to training (validation is unchanged).

## Commands (HPC, from this folder)

```bash
cd ~/AIGC-Detection/attempts/segformer-unet
bash scripts/hpc_setup.sh      # once: environment (fast, uses the uv cache), checks, tests
rm -rf outputs/smoke_f0 && sbatch --time=00:20:00 --export=ALL,CONFIG=configs/smoke.yaml,FOLD=0 scripts/slurm_train.sh
sbatch --export=ALL,CONFIG=configs/e006_unet_lovasz_b5.yaml,FOLD=0 scripts/slurm_train.sh
# after training:
sbatch scripts/slurm_predict.sh --run-dir outputs/e006_unet_lovasz_b5_f0 --hflip-tta \
    --out ../../outbox/<date>_omer_e006_unet_lovasz_b5_hflip.csv
```

Everything else (outputs, resume, prediction options, analysis scripts): see
[attempts/segformer/README.md](../segformer/README.md) and [hpc/README.md](../../hpc/README.md).
