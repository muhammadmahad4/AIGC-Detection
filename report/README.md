# Project report

What the course wants (grading in [docs/lecture7_project_overview.pdf](../docs/lecture7_project_overview.pdf)):
a report notebook with reproducible training code, execution outputs, observations and analysis.
30% technical correctness, 30% experiments and analysis, 20% clear and concise writing.

## Files

- `report.ipynb`: the report, executed, with all outputs saved. Sections: data and metric, method
  (all code inline), JPEG-trace maps, the reproduction pipeline (runnable), all 20 experiments and
  3 ensembles, failure analysis, validation vs Kaggle, the final model check, conclusions, and a
  personal test on our own photos.
- `report_data/`: everything the notebook reads besides the dataset and `model.pth`:
  - `runs/<run>/`: per-run logs of E001-E020 (`metrics.csv`, `best.json`, `config.yaml`, `meta.json`,
    `best_val_per_image.csv`).
  - `analysis/`: test-set analysis tables (teacher confidence per photo, agreement between models).
  - `personal_test/`: our own photos, the AI editors' outputs, the competition-style composites, true
    edit masks, and `prepare_composites.py`, which made them.
- `build/`: how the notebook is made.
  - `make_report_nb.py` + `report_lib.py`: generate `report.ipynb` (run from the repo root:
    `python report/build/make_report_nb.py`). `report_lib.py` holds the method code cells.
  - `run_report.sh`: executes it on the HPC (Slurm, one GPU, about 20 minutes).

## Running it

The notebook finds its inputs both in the repo and in the Canvas ZIP layout: the dataset in
`data/student_package_webp/`, `report_data/` next to the notebook, and `model.pth` and
`pseudo_labels/` next to the notebook or in [final/](../final/README.md). Training cells run in a short
smoke mode by default (`RUN_FULL = False`); `RUN_FULL = True` runs the full configurations (about
56 GPU-hours on one A40).
