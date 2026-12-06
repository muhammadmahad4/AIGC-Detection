# Final Canvas submission (deadline 6 Dec 2026, 23:59)

One ZIP uploaded through the Canvas assignment, containing:

1. **`report.ipynb`**: the project report, from [report/](../report/README.md), with its data folder
   `report_data/`.
2. **`test.ipynb`** (this folder): built from the TA template. The TA changes only the paths at the top
   and runs it on the 500 hidden images.
3. **`model.pth`**: the final model, an ensemble of E015 + E020 (U-Net + ConvNeXt-Large with JPEG-trace
   inputs). Plain dictionary `{"e015": state_dict, "e020": state_dict}`, loads with `weights_only=True`,
   813 MB. Not in git: it is in `checkpoints/FINAL_2026-12-04_omer_ensemble-e015-e020_kaggle0.9934/`
   and the shared Drive, or rebuilt with `tools/make_model_pth.py`.
4. **`environment.txt`** (this folder): Python version and packages needed to run `test.ipynb`.

Plus `pseudo_labels/` and a short `README.txt` for the TA.

**Result:** public Kaggle 0.99338, rank 1. `test.ipynb` + `model.pth` run on the public test set give
the same score (0.00014% of pixels differ from our submitted CSV), in 52 minutes on one A40.

## Files here

- `test.ipynb`: the submitted test notebook. Template cells kept verbatim; our code is in the three
  cells under "Student implementation" (JPEG-trace maps, model, tiled 8-way TTA inference).
- `environment.txt`: the packages and versions `test.ipynb` was verified with.
- `pseudo_labels/`: the pseudo-labels of the public test photos made by each teacher in our pipeline
  (E007, E008, E011, E019), so each training stage of the report can be rerun on its own.
- `TestTemplate_2026_Inference_Verification_ColumnMajor.ipynb`: the TA's original template.
- `requirements.txt`: the course's recommended environment (`PTL>=0.3.0` in it looks like a typo
  for Pillow; don't install `PTL`).
- `tools/`: how the deliverables were made and checked. Run from the repo root unless noted.
  - `make_test_nb.py`: builds `test.ipynb` from the template.
  - `make_model_pth.py`: builds `model.pth` from the E015 and E020 checkpoints (on the HPC).
  - `nb_to_py.py` + `run_testnb.sh`: run `test.ipynb` end to end on the public test set as a Slurm job.
  - `cmp_csv.py`: compares two submission CSVs mask by mask (run from `attempts/segformer-unet/`).

## Checklist

- [x] `model.pth` is a plain dictionary of tensors (the template loads with `weights_only=True`).
- [x] Model built without pretrained downloads and all model code inside the notebook.
- [x] Works for any image size, returns a 0/1 mask of exactly `(height, width)`, never empty.
- [x] Runs on GPU in bf16 and on CPU in fp32.
- [x] Full run on the final files: CSV uploaded to Kaggle, score matches our best submission.
