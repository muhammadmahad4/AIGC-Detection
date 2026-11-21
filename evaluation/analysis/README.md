# Analysis: why is Kaggle (0.940) lower than validation (0.963)?

E001 scores 0.963 on fold 0 but 0.940 on the Kaggle public test set. The submission code is not the
cause (it reproduces the validation score). Three hypotheses, checked on 21 Nov 2026:

| # | Hypothesis | Check | Result |
|---|---|---|---|
| 1 | **Leakage between folds:** several training images are edits of the same photo, so validation is inflated | Perceptual hashes of all 5,500 images ([image_survey.py](image_survey.py)) | **Ruled out.** Only 2 near-duplicate pairs among the 5,000 training images. The folds are fine and validation is honest |
| 2 | **The model is less sure on test images** (e.g. the two test editors differ from the training editors) | Compare probability maps on validation vs test ([attempts/segformer/scripts/analyze_probs.py](../../attempts/segformer/scripts/analyze_probs.py)) | Pending: needs the HPC |
| 3 | **Test images differ globally** (size, compression, colour) | Image statistics, same survey | **Ruled out at this level.** Size, compression (bytes per pixel), brightness and saturation have the same distributions; test contrast is very slightly lower (median 0.234 vs 0.247) |

So the difference is in the *edits*, not the photos: most likely the two test editors (Grok and
Step1X, from `manifest.json`) leave different traces from the editors in the training set, whose
editors are not documented. Hypothesis 2 measures this directly.

Side finding: 5 test images are near-identical to a training image (same source photo):
005040~001000, 005285~004414, 005368~000631, 005202~002437, 005087~004349. Too few to matter.

## Files

- `image_survey.py`: perceptual hashes + statistics for all train and public test images
  (numpy, pandas, pillow, scipy). About 2 minutes from the zip on a 16-core laptop.
- `results/image_stats.csv`: per image: split, size, bytes per pixel, brightness, contrast,
  saturation, hash.
- `results/similar_pairs.csv`: image pairs within 12 differing hash bits. Real near-duplicates
  have `hash_distance <= 6` and `thumb_mean_abs_diff` under about 8; the rest are false matches.
