# Evaluation: score your work the same way as everyone else

Kaggle has the test labels; we don't. To compare work locally, everyone scores predictions on the
**same 1,000 training images**: fold 0 of [folds_v1.csv](folds_v1.csv).
Train on folds 1 to 4, predict fold 0, score with the script below. Same images, same metric, so
everyone's numbers are directly comparable, whatever tool you used (Colab, notebook, HPC).

These scripts need only `numpy` and `pandas`. Run them from the **repo root**.

## 1. Score predictions on the validation fold

Save your fold-0 predictions in the Kaggle format, one row per image:

```
ID,Predicted
000002,1234 5 2234 7
000007,88 40 ...
```

`ID` keeps its leading zeros (read and write IDs as strings). `Predicted` is the RLE of your binary
mask, made with `mask_to_rle` from [rle.py](rle.py).

```bash
python evaluation/score.py my_fold0_preds.csv
python evaluation/score.py my_preds.csv --fold all             # score every ID in the file
python evaluation/score.py my_preds.csv --per-image scores.csv # per-image scores, for failure analysis
```

It prints the score, mIoU, mRecall, the number of empty predictions, results split by edit size,
and the 10 worst images. It needs `data/student_package_webp/train.csv` (or pass `--labels <path>`).

## 2. Check a Kaggle submission before uploading

```bash
python evaluation/check_submission.py submissions/<file>.csv
```

Checks: columns are exactly `ID,Predicted`; IDs match the 500 test images (leading zeros kept);
every RLE is valid for the image size; no empty masks. "OK to upload." means it is safe to submit.

## Using the code in your own notebook

```python
import sys; sys.path.insert(0, "evaluation")      # path to this folder
from rle import mask_to_rle, rle_to_mask
from metric import image_score, competition_score

gt = rle_to_mask(row.annotation, row.height, row.width)    # labels from train.csv
iou, recall = image_score(my_binary_mask, gt)
```

## Rules of the metric (what the code implements)

- Score = 0.7 × mIoU + 0.3 × mRecall. IoU and Recall are computed **per image**, then averaged, so
  a tiny edit counts as much as a huge one.
- If the prediction is empty and the truth is not, that image scores 0. Every image in this
  competition contains an edit, so **never submit an empty mask**.
- Recall is counted twice (inside IoU and on its own), so slightly over-predicting is cheaper than
  under-predicting: the best threshold is usually below 0.5.
- RLE: column-major order (down each column, then the next column), 1-based positions,
  `start length` pairs.

## The split: folds_v1.csv

The one train/validation split for the whole team. Columns: `ID`, `fold` (0 to 4), `area_frac`
(share of the image that is edited).

- 5 folds of 1,000 images, stratified by edited-area size, so every fold has the same mix of small
  and large edits (median 4.8% in every fold).
- Made once, with seed 4487, by `attempts/segformer/scripts/make_folds.py`.
- **Validation = fold 0, training = folds 1 to 4**, unless you are deliberately doing full 5-fold
  cross-validation. Training code reads this file too, to know which images to hold out.
- Never regenerate or edit it. If we ever need a new split, it becomes `folds_v2.csv` and
  everyone switches together.

Read it with IDs as strings to keep leading zeros:
`pd.read_csv("evaluation/folds_v1.csv", dtype={"ID": str})`.

## Files

- `folds_v1.csv`: the split above
- `rle.py`: `mask_to_rle` (copied verbatim from the TA template), `rle_to_mask`, `rle_problems`
- `metric.py`: `image_score`, `competition_score`
- `score.py`, `check_submission.py`: the two scripts above
- `test_evaluation.py`: self-test, `python -m pytest evaluation -q`
