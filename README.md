# CS4487 Project: finding AI-edited pixels (Course Project Group 26)

> **🏆 Rank #1 on the course Kaggle leaderboard, public score 0.99338** (final, Dec 2026).

**The task:** each image has a region edited by AI. We predict a mask marking the edited pixels.
Score = 0.7 × mIoU + 0.3 × mRecall.

**Final model:** an ensemble of two U-Net + ConvNeXt-Large networks (E015 + E020) that see the photo plus two
JPEG-trace maps computed from it (where the photo was, and was not, decoded from the original JPEG), trained with
pseudo-labels of the public test photos. The path there, from 0.887 to 0.99338 in 20 experiments:
[submissions/README.md](submissions/README.md). The full story, code and analysis: [report/report.ipynb](report/report.ipynb).
The Canvas deliverables (test notebook, environment, checklist): [final/](final/README.md).

**New to ML or to this project?** Read [learnings/README.md](learnings/README.md) first: a
plain-language FAQ on the task, scoring, the models and our experiments. How the model names relate:

```
Machine learning          programs that learn patterns from examples instead of hand-written rules
└─ Neural networks        ML models made of layers of adjustable numbers (weights); "deep learning"
   ├─ CNNs                one design (architecture): small filters slide over the image
   │  ├─ ResNet           a specific CNN (Mahad)
   │  └─ ConvNeXt         a modern CNN; ConvNeXt-Large is the encoder of our final model (E011-E020)
   └─ Transformers        another architecture, built around "attention": every part can look at every other part
      ├─ ViT              transformer for images: cuts the image into patches
      │  └─ DINOv3        a ViT pretrained by Meta on a billion images (Ashar)
      └─ SegFormer        a transformer designed for segmentation (Omer)
         └─ MiT-B0 … B5   size options of SegFormer's encoder: B3 = E001/E002, B5 = E003
```

## Where things are

| Folder | What's in it | Do I add things here? |
|---|---|---|
| [attempts/](attempts/README.md) | Everyone's experiments, one folder per approach | **Yes: make your own folder** |
| [submissions/](submissions/README.md) | Every CSV we upload to Kaggle + a log of scores | **Yes: every Kaggle upload** |
| [report/](report/README.md) | The final report notebook, the data it reads, and the scripts that build it | Done |
| [evaluation/](evaluation/README.md) | The one train/validation split everyone must use (`folds_v1.csv`) + scoring scripts: score your predictions, check a CSV before upload | Use it; never edit the split |
| [hpc/](hpc/README.md) | How to use the CityU GPU cluster: commands, limits, git workflow | Add tips you learn |
| [final/](final/README.md) | The Canvas deliverables: `test.ipynb`, environment, pseudo-labels, the tools that made and checked them | Done |
| [learnings/](learnings/README.md) | Plain-language FAQ: how the task, scoring, models and experiments work | Add answers to questions you had |
| [docs/](docs/) | Course material, Kaggle pages, lectures, **[PLAN.md](docs/PLAN.md)** (strategy) | Rarely |
| [presentation/](presentation/) | Progress and final slides | Rarely |
| `data/` | The dataset (not in git, 15 GB). Unzip it here | Local only |
| `checkpoints/` | Downloaded model weights (not in git). Every model we keep also goes to the [shared Google Drive models folder](https://drive.google.com/drive/folders/1VDtjXvMeXY79ZUuKRufu1ibrPEz5XuXg?usp=drive_link), named `date_who_method_run_valScore` ([how](hpc/README.md)) | Local only |

## I want to...

**...try my own idea.** Make `attempts/<your-idea>/`, put your notebooks or code there, add a short
README (what, how to run, results). Use any tool: Colab, Jupyter, the HPC. Rules in
[attempts/README.md](attempts/README.md).

**...know if my model is good.** Train on folds 1 to 4 of `evaluation/folds_v1.csv`, predict
fold 0, save the predictions as `ID,Predicted`, then run
`python evaluation/score.py my_preds.csv`. Everyone uses the same images, so scores compare fairly.
Details: [evaluation/README.md](evaluation/README.md).

**...submit to Kaggle.** Run `python evaluation/check_submission.py <file>.csv`, upload, then put
the CSV in `submissions/` and add a row to [submissions/README.md](submissions/README.md).

**...train on the HPC.** Read [hpc/README.md](hpc/README.md). Code goes up with `git pull`, results
come back with `scp`. One job at a time for the whole team, so say in the group chat when you use it.

**...see how the final model works.** [attempts/segformer-unet/README.md](attempts/segformer-unet/README.md) (code and every
experiment), or section 3 of [report/report.ipynb](report/report.ipynb).

## Getting the data

Download `CS4487_course_project_trainingset_webp.zip` (15 GB) from the
[course Google Drive](https://drive.google.com/drive/folders/10MGOpNVfT03xCVwYfQk0In17T0DmCIa8)
and unzip it into `data/`, so you get `data/student_package_webp/train.csv`,
`data/student_package_webp/train/images/`, `data/student_package_webp/test/images/`.

Quick facts: 5,000 training images, 500 public test images. **Every image contains an edit** (no
empty masks), so never predict an empty mask: it scores 0. Edits are small (median 4.8% of the
image). Images are large and vary in size (0.3 to 16.6 megapixels). Test images come from two AI
editors: Grok and Step1X.

## Never commit

The dataset, model weights (`*.pth`, `*.pt`), `outputs/` folders, `.env`, `kaggle.json`, or any
password (including the HPC account's). The `.gitignore` already blocks the common ones.
