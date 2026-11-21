# Final Canvas submission (deadline 6 Dec 2026, 23:59)

One ZIP uploaded through the Canvas assignment, containing:

1. **Project report notebook** (`.ipynb`), from [report/](../report/README.md).
2. **`test.ipynb`**: built from the TA template in this folder. The TA changes only the paths at the
   top and runs it on the 500 hidden images; that run decides the top-3 bonus.
3. **`model.pth`**: our final weights. May contain an ensemble (confirmed by the TA); no size or
   time limit (TA), but we keep the run under an hour on one GPU.
4. **Environment `.txt`**: Python version and packages needed to run `test.ipynb`.

## Files here

- `TestTemplate_2026_Inference_Verification_ColumnMajor.ipynb`: the TA's template. Fill in only
  `build_model`, `load_model`, `predict_binary_mask`; do not touch the `mask_to_rle` cell.
- `requirements.txt`: the course's recommended environment (`PTL>=0.3.0` in it looks like a typo
  for Pillow; don't install `PTL`).

## Checklist (from the plan, section 10)

- [ ] `model.pth` is a plain dictionary of tensors (the template loads with `weights_only=True`).
- [ ] Model built with `pretrained=False` and all model code inside the notebook: assume the TA's
      machine has no internet and only the listed packages.
- [ ] Works for any image size, returns a 0/1 mask of exactly `(height, width)`, never empty.
- [ ] Runs on CPU and on a small GPU.
- [ ] Dry run in a fresh Colab on 1 Dec, and again on the final files: install only what the
      environment `.txt` lists, run all cells, upload the CSV to Kaggle, and confirm the score
      matches our own submission.
