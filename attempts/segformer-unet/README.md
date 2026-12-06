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
| E011 | U-Net decoder + **ConvNeXt-Large** (ImageNet-22k, 203M) + Lovasz | E010's pseudo-labels, 30 epochs, batch 4 x 2 accumulation, val every 10 | **0.9788** (epoch 29, thr 0.4, mIoU 0.976, mRecall 0.986) | **0.97287** after the fix (first upload 0.51912 was a broken file) | **New best, class rank 5.** +0.0074 Kaggle and +0.0078 val vs E010, in 30 epochs, still rising. Bug found on the way: best.pth saved in fp16 overflowed (decoder BatchNorm running_var > 65,504 → inf in 210 channels); predict.py scored the same validation photos 0.539. Fixed: `compact_state` keeps such tensors in fp32; `scripts/export_best.py` rebuilds best.pth from last.pt |
| E012 | ConvNeXt-L + U-Net + Lovasz | E011 + **pseudo-labels round 3** (labeller E011; confidence 0.85/0.94/0.97/0.99, kept >= 0.923) | 0.9789 (epoch 29, thr 0.4, mIoU 0.976, mRecall 0.986) | 0.97239 | Tie with E011 (val +0.0001, Kaggle -0.0005): labels from the same model are self-distillation, its test masks match E011's (median IoU 0.998). Best by the rule (val), by a hair |
| E013 | ConvNeXt-L + U-Net + Lovasz + **high-pass stem** | E012 + 30 SRM filters x RGB into the first conv, zero-init (`src/aigc/highpass.py`) | 0.9772 (epoch 29, thr 0.4, mIoU 0.973, mRecall 0.986) | 0.97353 (best Kaggle so far) | vs E012: Kaggle +0.0011 (< 0.003, noise), val -0.0017, so by the rule the stem is **dropped**. Slower mid-training (0.9755 vs 0.9770 at epoch 19) |
| E014 | ConvNeXt-L + U-Net + Lovasz | E012 + **1024 crops + 45 epochs** (batch 2 x 4 accumulation, val tiles 1024) | **0.9816** (epoch 39, thr 0.35, mIoU 0.979, mRecall 0.988) | **0.97574** | **New best, class rank 4** (0.00004 behind 3rd). +0.0022 Kaggle vs E013, +0.0034 vs E012 (same labels); val +0.0027 vs E012 | Two changes, as instructed. Chained with E015 |
| E015 | E014 + **JPEG-trace inputs** | 2 extra channels: DCT-lattice consistency + colour table (`src/aigc/jpegtrace.py`), zero-init stem | **0.9902** (epoch 44, thr 0.4, mIoU 0.988, mRecall 0.994) | **0.98981** | **Class rank 1** (2nd: 0.98149). +0.0141 Kaggle and +0.0086 val vs E014, the largest single-change gain since E001 | Only change vs E014: `data.aux` + `model.extra_in` | Bigger encoder. ~2x B5 per step, ~11 h |
| E016 | E015 **without pseudo-labels** | 4,000 labelled training photos only, 45 epochs (22,500 updates vs E015's 27,000) | **0.9911** (epoch 39, thr 0.4, mIoU 0.989, mRecall 0.995) | 0.97479 | Ablation. Val equal to E015 (+0.0009), **Kaggle -0.0150**: pseudo-labels only help on the test editors' photos. Val-to-Kaggle gap 0.016 without them (E015: 0.002). Last epoch within 0.0004 of best. Chained: then E017 (60 epochs) |
| E017 | E016 + **60 epochs** | No pseudo-labels, 30,000 updates | 0.9899 (epoch 39, thr 0.35, mIoU 0.988, mRecall 0.994) | **0.97900** | Best without pseudo-labels. **Kaggle +0.0042 vs E016** while val -0.0012: more training helps on unseen editors, validation can't see it. Val peaked at epoch 39 and stayed flat (last 0.9895). Still -0.0108 vs E015 |
| E018 | E017 + **JPEG-map dropout** | `data.aux_dropout: 0.3`: 30% of crops get lattice 0.5 / colour table 1.0, label unchanged | **0.9910** (epoch 49, thr 0.45, mIoU 0.990, mRecall 0.995) | **0.97982** | Best without pseudo-labels by the rule (Kaggle +0.0008 = noise, val +0.0011). Diagnosis (29 Nov): E017 loses 57% of its points on 14 test photos it under-segments, where the missed part looks untouched in the colour table and E007 (no JPEG inputs) is right on 9. Dropout fixed 2-3 of them, worsened 5: net flat |
| E019 | E018 on **all 5,000 photos** (E-final stage A, plan B) | No validation fold: last epoch (59), fixed threshold 0.4. ~12.5 min/epoch | not measured (no val fold) | 0.97927 | Kaggle -0.0005 vs E018 (noise): 25% more labelled photos did not move the public score, so the gap to E015 is about the test editors, not labelled-data volume. Still behind 3rd (0.98076, -0.0015) and 2nd (0.98149, -0.0022). Chained: its test maps gave E020's pseudo-labels (all 400 kept, confidence >= 0.947) |
| E020 | E019 + **pseudo-labels from E019** (E-final stage B) | All 5,000 photos + 400 pseudo x2, 60 epochs, last epoch, threshold 0.4 | not measured (no val fold) | 0.98637 | Below E015 (-0.0034): **E015 stays**. Diagnosis vs E015 masks: E020 loses 46% of its points on 12 photos, 11 under-segmented, where JPEG models (E019 0.60) are blind and RGB models (E011 0.85, E014 0.86) are right. E019 was not confident there, so none were pseudo-labelled; E015's teacher E011 (RGB) was. Teacher choice, not the recipe, made E015 |
| ENS1 | Ensembles of saved 8-way-TTA maps | Mean of probability maps, threshold = mean of members' thresholds, never-empty rule (no training) | n/a | **E015+E020 0.99338**, E015+E014+E020 0.99132, E015+E014 0.98939 | **New best, +0.0036 vs E015.** Two strong JPEG models trained on different data and different teachers (fold 0 + E011 labels; all photos + E019 labels) fix each other's errors. Adding the weaker RGB E014 hurts (-0.0021) |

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

## Next runs (decided 26 Nov 2026)

Base: **E011** (ConvNeXt-L 22k + U-Net + Lovasz, 768 crops, pseudo-labels shown twice, 30 epochs,
8-way TTA, Kaggle 0.97287). Each run keeps the previous best's exact config, **including 30 epochs**,
and changes one thing. "Best" = higher Kaggle if the gap is >= 0.003, otherwise higher validation.

| Run | One change | Code |
|---|---|---|
| E012 | Pseudo-labels round 3, labeller E011 (8-way TTA maps) | config |
| E013 | High-pass residual stem (30 SRM filters x RGB, zero-init) on E012 | models.py |
| E014 | 1024 crops + 45 epochs on E012 (changed 27 Nov; E013's stem dropped by the rule) | config |
| E015 | JPEG-trace input channels on E014 (chained after E014) | jpegtrace.py + loader + stem |
| E016 | 50 epochs on the best so far | config |
| E017 | Bigger CNN (ConvNeXt-XL 22k) on the best so far | config |
| E018 | Stochastic depth + 60 epochs on the best so far | small |
| then | ENS (ensemble check), PP (hole filling check), E-final (all 5,000 photos) | |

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
