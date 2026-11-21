# Shared files every attempt uses

## folds/folds_v1.csv

The one train/validation split for the whole team. Columns: `ID`, `fold` (0 to 4), `area_frac`
(share of the image that is edited).

- 5 folds of 1,000 images, stratified by edited-area size, so every fold has the same mix of small
  and large edits (median 4.8% in every fold).
- Made once, with seed 4487, by `attempts/segformer/scripts/make_folds.py`.
- **Validation = fold 0, training = folds 1 to 4**, unless you are deliberately doing full 5-fold
  cross-validation.
- Never regenerate or edit it. If we ever need a new split, it becomes `folds_v2.csv` and
  everyone switches together.

Read it with IDs as strings to keep leading zeros:
`pd.read_csv("shared/folds/folds_v1.csv", dtype={"ID": str})`.
