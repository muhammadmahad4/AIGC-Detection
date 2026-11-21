# Report and presentation

What the course wants (grading in [docs/lecture7_project_overview.pdf](../docs/lecture7_project_overview.pdf)):

- **Project report notebook (.ipynb)**: reproducible training code, execution outputs, observations
  and analysis. 30% technical correctness, 30% experiments and analysis (parameter comparisons,
  failure analysis), 20% clear and concise writing.
- **Presentation** (optional, 10%, tentatively week 13).

## Folders

- `figures/`: plots and images for the report (training curves, example predictions, failure cases).
  Name them so it's clear what they show, e.g. `e001_val_curve.png`, `failures_small_edits.png`.
- `notes/`: drafts, outlines, observations worth writing up. Plain markdown is fine.
- `presentation/`: slides.
- The report notebook itself goes directly in this folder when it starts: `report.ipynb`.

## Where the material comes from

- Experiments and scores: [submissions/README.md](../submissions/README.md) and each attempt's
  README under [attempts/](../attempts/README.md).
- Method descriptions: the attempt READMEs (e.g. what SegFormer is and how we train it).
- Dataset facts: [attempts/segformer/README.md](../attempts/segformer/README.md) and
  [docs/PLAN.md](../docs/PLAN.md).
- Failure analysis: per-image scores from `evaluation/score.py --per-image` or a run's
  `best_val_per_image.csv`.
