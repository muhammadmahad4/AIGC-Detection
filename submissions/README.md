# Submissions log

Every CSV we upload to Kaggle goes in this folder **and** gets a row in the table below, newest at
the bottom. This table is how we track progress and it feeds the report.

**File name:** `YYYY-MM-DD_<who>_<run>_<short-description>.csv`, e.g. `2026-11-21_omer_e001_segformer_b3.csv`

**Before uploading:** `python evaluation/check_submission.py submissions/<file>.csv` must say "OK to upload."

**Made on the HPC?** Jobs write CSVs to `~/AIGC-Detection/outbox/` there. Fetch them all at once
from your laptop (repo root), then upload, log and commit from the laptop:
`scp "<acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/outbox/*.csv" submissions/`
(details: [hpc/README.md](../hpc/README.md), section 4, step 6).

**Model:** in Notes, write the name of the model folder on the [shared Google Drive](https://drive.google.com/drive/folders/1VDtjXvMeXY79ZUuKRufu1ibrPEz5XuXg?usp=drive_link) (naming and
upload steps: [hpc/README.md](../hpc/README.md), section 4, step 7), so every submission can be
traced to its weights.

**Val score** = score on fold 0 of `evaluation/folds_v1.csv`, from `evaluation/score.py` (or the
same metric computed by your own code on the same images). It is how we compare work without
using up Kaggle submissions.

| Date | Who | File | Approach (attempt folder, run) | Val score (fold 0) | Kaggle public | Notes |
|---|---|---|---|---|---|---|
| ? | ? | (not saved) | ? | ? | 0.88701 | First submission of the group; whoever made it, please fill this row in |
| 2026-11-21 | Omer | [2026-11-21_omer_e001_segformer_b3.csv](2026-11-21_omer_e001_segformer_b3.csv) | `attempts/segformer`, E001: SegFormer MiT-B3, 768 crops, 30 epochs, threshold 0.4 | 0.9628 | **0.94034** | Rank 14 on 21 Nov. Val vs Kaggle gap 0.022: test images differ from training images. Model: `2026-11-21_omer_segformer-b3_e001_val0.9628_kaggle0.9403` (Drive) |
| 2026-11-22 | Omer | [2026-11-22_omer_e001_segformer_b3_hflip.csv](2026-11-22_omer_e001_segformer_b3_hflip.csv) | `attempts/segformer`, E001 + horizontal-flip TTA (same weights, prediction averaged with a mirrored copy), threshold 0.4 | 0.9644 | **0.94104** | +0.0017 on val, +0.0007 on Kaggle (within Kaggle noise of about 0.005). Kept as the default way of predicting. Model: same E001 folder (Drive) |
| 2026-11-22 | Omer | [2026-11-22_omer_e001_segformer_b3_clean005.csv](2026-11-22_omer_e001_segformer_b3_clean005.csv) | `attempts/segformer`, E001 (no TTA) + cleanup: drop predicted regions smaller than 5% of the largest (`postprocess.py --min-rel 0.05`) | 0.9605 | 0.93923 | Probe, compare with 0.94034 (same model, no cleanup): -0.0011 on Kaggle, -0.003 on val. Small extra regions are mostly real edit pieces on test too. Cleanup dropped |
| 2026-11-22 | Omer | [2026-11-22_omer_e002_segformer_b3_robust_hflip.csv](2026-11-22_omer_e002_segformer_b3_robust_hflip.csv) | `attempts/segformer`, E002: E001 + robustness augmentation (random zoom 0.75-1.25x, colour jitter ±10%), flip TTA, threshold 0.3 | 0.9509 | 0.93375 | Worse on both: -0.012 val, -0.0073 Kaggle vs E001 + flip TTA (0.94104). Fine pixel detail helps on the test editors too; blurring it hurts. Augmentation dropped. Model: `2026-11-22_omer_segformer-b3-robust_e002_val0.9509_kaggle0.9338` (Drive) |
| 2026-11-23 | Omer | [2026-11-23_omer_e003_segformer_b5_hflip.csv](2026-11-23_omer_e003_segformer_b5_hflip.csv) | `attempts/segformer`, E003: SegFormer **MiT-B5** encoder (82M, vs 44.6M B3), E001 recipe otherwise, flip TTA, threshold 0.35 | 0.9642 | **0.94948** | New best, rank 9. +0.0084 on Kaggle vs E001 + flip TTA, but only +0.0014 on val: the bigger encoder helps most on the unseen test editors. Model: `2026-11-22_omer_segformer-b5_e003_val0.9642_kaggle0.9495` (Drive) |
| 2026-11-23 | Omer | [2026-11-23_omer_e004_lovasz_b3_hflip.csv](2026-11-23_omer_e004_lovasz_b3_hflip.csv) | `attempts/segformer`, E004: E001 (MiT-B3) + **Lovasz loss** (BCE + Dice + Lovasz), flip TTA, threshold 0.45 | 0.9637 | **0.94576** | +0.0047 on Kaggle vs E001 + flip TTA (0.94104), only +0.0009 on val: like the B5 encoder, Lovasz helps most on the test editors. Lovasz kept. Model: `2026-11-23_omer_segformer-b3-lovasz_e004_val0.9637_kaggle0.9458` (Drive) |
| 2026-11-24 | Omer | [2026-11-24_omer_e005_lovasz_b5_hflip.csv](2026-11-24_omer_e005_lovasz_b5_hflip.csv) | `attempts/segformer`, E005: MiT-B5 + Lovasz loss (E003 + E004's change), flip TTA, threshold 0.45 | **0.9652** | 0.94741 | Best val, but -0.0021 vs E003 on Kaggle. One image wrong instead of right moves Kaggle by ~0.002, so this is noise: E003 and E005 test masks agree almost everywhere (median IoU 0.995) and differ on ~9 hard images. Model: `2026-11-24_omer_segformer-b5-lovasz_e005_val0.9652_kaggle0.9474` (Drive) |
| 2026-11-24 | Omer | [2026-11-24_omer_e006_unet_lovasz_b5_hflip.csv](2026-11-24_omer_e006_unet_lovasz_b5_hflip.csv) | `attempts/segformer-unet`, E006: E005 with a **U-Net decoder** (MiT-B5 + Lovasz), flip TTA, threshold 0.4 | **0.9672** | **0.94979** | New best on both. vs E005 (only the decoder differs): +0.0020 val, +0.0024 Kaggle, both in the same direction. Probability maps saved on the HPC (`outputs/e006_unet_lovasz_b5_f0/probs_test`). Model: `2026-11-24_omer_unet-b5-lovasz_e006_val0.9672_kaggle0.9498` (Drive) |
| 2026-11-25 | Omer | [2026-11-25_omer_e007_unet_lovasz_b5_long_hflip.csv](2026-11-25_omer_e007_unet_lovasz_b5_long_hflip.csv) | `attempts/segformer-unet`, E007: E006 trained for **50 epochs** instead of 30, flip TTA, threshold 0.4 (best epoch 44) | **0.9702** | **0.95435** | New best, rank 10. +0.0030 val, +0.0046 Kaggle vs E006: longer training helps on both. Val flat after epoch 39. Test probability maps on the HPC (`outputs/e007_unet_lovasz_b5_long_f0/probs_test`), used as E008's pseudo-labels. Model: `2026-11-25_omer_unet-b5-lovasz-long_e007_val0.9702_kaggle0.9544` (Drive) |
| 2026-11-25 | Omer | [2026-11-25_omer_e008_pseudo_unet_b5_hflip.csv](2026-11-25_omer_e008_pseudo_unet_b5_hflip.csv) | `attempts/segformer-unet`, E008: E007 recipe + **pseudo-labels** (E007's predictions on 400 of the 500 public test images, most confident 80%), flip TTA | 0.9699 | **0.96052** | New best. +0.0062 Kaggle vs E007, val unchanged: the model learned the test editors (Grok, Step1X). Slightly optimistic, since it trained on these same images; the hidden set is different images from the same editors. Model: `2026-11-25_omer_unet-b5-pseudo_e008_val0.9699_kaggle0.9605` (Drive) |
| 2026-11-25 | Omer | [2026-11-25_omer_e009_e008_tta8.csv](2026-11-25_omer_e009_e008_tta8.csv) | `attempts/segformer-unet`, E009: E008's weights, **8-way TTA** (all flips + 90° rotations) instead of one flip | not run | **0.96100** | New best, but +0.0005 is within noise. Not worse, so 8-way TTA is kept for final predictions. Leaderboard on 25 Nov: we are 10th; 3rd place is 0.97578, 1st 0.97999. Model: same E008 folder (Drive) |
| 2026-11-25 | Omer | [2026-11-25_omer_e010_pseudo2_unet_b5_f0_tta8.csv](2026-11-25_omer_e010_pseudo2_unet_b5_f0_tta8.csv) | `attempts/segformer-unet`, E010: **pseudo-labels round 2** (labeller E008, not E007; each pseudo image shown twice per epoch), U-Net + MiT-B5 + Lovasz, 50 epochs, 8-way TTA, threshold 0.45 | **0.9710** | **0.96545** | New best. +0.0045 vs E009 (same 8-way TTA), +0.001 val. Leaderboard on 26 Nov: we are 12th; 1st 0.98076, 3rd 0.97578, 6th 0.97126. Model: `2026-11-25_omer_unet-b5-pseudo2_e010_val0.9710_kaggle0.9655` (Drive) |
| 2026-11-26 | Omer | [2026-11-26_omer_e011_pseudo2_convnext_l_f0_tta8.csv](2026-11-26_omer_e011_pseudo2_convnext_l_f0_tta8.csv) | `attempts/segformer-unet`, E011: **ConvNeXt-Large** (ImageNet-22k) + U-Net + Lovasz, pseudo-labels round 2, 30 epochs, 8-way TTA | 0.9788 | 0.51912 | **Broken weights file, not a bad model.** best.pth was saved in fp16 and a decoder BatchNorm statistic overflowed to inf; masks came out shattered (median 78 pieces per image vs 1). Same file scored 0.539 on validation through predict.py. Fixed and re-predicted in the next row |
| 2026-11-26 | Omer | [2026-11-26_omer_e011_convnext_l_fixed_tta8.csv](2026-11-26_omer_e011_convnext_l_fixed_tta8.csv) | `attempts/segformer-unet`, E011 with **fixed weights** (best.pth rebuilt from last.pt by `scripts/export_best.py`), 8-way TTA, threshold 0.4 | **0.9788** (0.9844 on 200 val images with 8-way TTA via predict.py) | **0.97287** | **New best, rank 5 of the class.** +0.0074 vs E010: the CNN encoder (ConvNeXt-L, ImageNet-22k) beats MiT-B5 on both validation and Kaggle, with 30 epochs instead of 50, validation still rising. Leaderboard 26 Nov: 1st 0.98076, 3rd 0.97578, 4th 0.97403. Model: `2026-11-26_omer_convnext-l-pseudo2_e011_val0.9788_kaggle0.9729` (Drive) |

## Notes

- The public leaderboard uses 500 images, so differences under about 0.005 are mostly noise. The
  final ranking (top-3 bonus) uses 500 different hidden images, scored by running our final
  `test.ipynb` + `model.pth`. Choose models by val score, not by small leaderboard gains.
- Leaderboard reference on 16 Nov: 1st 0.96841, 2nd 0.96369, 3rd 0.95964.
