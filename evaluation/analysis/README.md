# Analysis: why is Kaggle (0.940) lower than validation (0.963)?

E001 scores 0.963 on fold 0 but 0.940 on the Kaggle public test set. The submission code is not the
cause (it reproduces the validation score). Three hypotheses, checked on 21 Nov 2026:

| # | Hypothesis | Check | Result |
|---|---|---|---|
| 1 | **Leakage between folds:** several training images are edits of the same photo, so validation is inflated | Perceptual hashes of all 5,500 images ([image_survey.py](image_survey.py)) | **Ruled out.** Only 2 near-duplicate pairs among the 5,000 training images. The folds are fine and validation is honest |
| 2 | **The model is less sure on test images** (e.g. the two test editors differ from the training editors) | Compare probability maps on validation vs test ([attempts/segformer/scripts/analyze_probs.py](../../attempts/segformer/scripts/analyze_probs.py)) | **Only a small part.** Confidence is almost the same (median 0.991 test vs 0.993 val); matching confidence predicts 0.957 on test, so about 0.006 of the gap. The other ~0.017 is **confident mistakes** |
| 2b | **The confident mistakes are small false regions** (test predictions are more fragmented: 10.6% vs 7.1% of images with >5 regions, and about 20% larger) | Drop regions smaller than 5% of the largest ([postprocess.py](../../attempts/segformer/scripts/postprocess.py)), on val and as a Kaggle probe | **Ruled out.** Val -0.003, Kaggle -0.0011 (0.93923 vs 0.94034). The small regions are mostly real edit pieces, also on test. The mistakes are in the main regions (wrong extent or wrong place) |
| 4 | **The model relies on editor-specific shortcuts** (exact scale / colour of the training editors' output) | E002: train with random zoom (0.75-1.25x) and colour jitter | **Ruled out.** Val -0.012, Kaggle -0.0073 (0.93375 vs 0.94104). Fine native-resolution detail is useful on the test editors too |

| 5 | **The model lacks capacity to generalise to new editors** | E003: MiT-B5 encoder (82M) instead of B3 (44.6M) | **Supported.** Val +0.0014 only, but Kaggle +0.0084 (0.94948 vs 0.94104): the gap shrank from 0.023 to 0.015. A bigger pretrained encoder transfers much better to the test editors |

**Does validation predict Kaggle?** In all four changes tested so far, validation and Kaggle moved
in the same direction (flip TTA: both up; cleanup: both down; E002: both down; E003: both up). But
the size differs by change type: for E003 (model capacity) Kaggle moved six times more than
validation. Validation uses the same editors as training, so it underestimates gains in
generalisation. Use it to screen direction; judge generalisation changes on Kaggle.
| 3 | **Test images differ globally** (size, compression, colour) | Image statistics, same survey | **Ruled out at this level.** Size, compression (bytes per pixel), brightness and saturation have the same distributions; test contrast is very slightly lower (median 0.234 vs 0.247) |

So the difference is in the *edits*, not the photos: most likely the two test editors (Grok and
Step1X, from `manifest.json`) leave different traces from the editors in the training set, whose
editors are not documented. The model is about as confident on test as on validation but makes more
confident mistakes there, and those mistakes are not just small stray regions. Without test labels,
the remaining levers are training-side: robustness augmentation (E002), stronger or longer
training, and ensembling different model families, judged on Kaggle.

Side finding: 5 test images are near-identical to a training image (same source photo):
005040~001000, 005285~004414, 005368~000631, 005202~002437, 005087~004349. Too few to matter.

## Files

- `image_survey.py`: perceptual hashes + statistics for all train and public test images
  (numpy, pandas, pillow, scipy). About 2 minutes from the zip on a 16-core laptop.
- `results/image_stats.csv`: per image: split, size, bytes per pixel, brightness, contrast,
  saturation, hash.
- `results/similar_pairs.csv`: image pairs within 12 differing hash bits. Real near-duplicates
  have `hash_distance <= 6` and `thumb_mean_abs_diff` under about 8; the rest are false matches.
