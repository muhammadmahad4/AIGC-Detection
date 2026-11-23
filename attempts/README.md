# Attempts: everyone's experiments

One folder per approach. Inside your folder, do it however you like: Colab notebooks, Jupyter,
plain scripts, HPC jobs. The repo is where we **keep track** of the work; it doesn't matter where
the code actually ran.

| Folder | Owner | Approach | Best val score (fold 0) | Status |
|---|---|---|---|---|
| [segformer/](segformer/README.md) | Omer | SegFormer (MiT-B3/B5 transformer, fully fine-tuned), native-resolution crops, HPC | 0.9642 (Kaggle **0.94948**, E003 B5) | E001-E004 done (Lovasz helps: 0.94576 on B3), E005 (B5 + Lovasz) running |
| [segformer-unet/](segformer-unet/README.md) | Omer | Same MiT encoder with a U-Net decoder, for sharper small-edit boundaries | pending | E006 (U-Net + B5 + Lovasz) after E005 |
| *your folder* | | | | |

## Adding your attempt

1. Create `attempts/<short-name>/`, e.g. `attempts/dinov3-lora/` or `attempts/unet-colab/`.
2. Add a `README.md` in it with at least:
   - **What**: the idea in two or three sentences, and the model.
   - **How to run**: where it runs (Colab / HPC / laptop) and the commands or notebook order.
   - **Results**: a small table, one row per run: settings, val score on fold 0, Kaggle score.
3. Put code and notebooks in your folder. Keep notebooks' outputs if they show results (the report
   needs them), but never commit data or model weights: `data/`, `outputs/`, `checkpoints/`, `*.pth`
   and `*.pt` are gitignored everywhere.
4. Add a row to the table above.

## Shared rules (so results can be compared and combined)

- **Data:** the dataset lives in the repo-root `data/student_package_webp/` (gitignored). From your
  folder that is `../../data/student_package_webp/`. On Colab, use your own copy.
- **Folds:** always use [evaluation/folds_v1.csv](../evaluation/folds_v1.csv). Train on folds 1
  to 4, validate on fold 0. Never make your own split: scores on different images can't be compared.
- **Scoring:** report scores from [evaluation/score.py](../evaluation/README.md), or your own code if
  it computes the same metric on the same fold-0 images.
- **Kaggle submissions:** save the CSV in [submissions/](../submissions/README.md) and log it there.
- **Ensembling later:** if a model looks good, also save its fold-0 probability maps (8-bit PNG,
  one per image) so we can combine models. Store them outside git (HPC or shared drive).
