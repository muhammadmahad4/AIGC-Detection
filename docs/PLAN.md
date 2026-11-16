# CS4487 Project Plan: AI-Edited Image Localization

Written 17 Nov 2026. Deadline: **6 Dec 2026, 23:59** (19 days). Team: 3 technical members (A, B, C) plus 1 report writer.

## 1. Read this first

**The task is segmentation, not classification.** There is no "accuracy". For each image we output a binary mask of AI-edited pixels, and the score is

```
Score = 0.7 × mIoU + 0.3 × mRecall      (both computed per image, then averaged)
```

Our target is a **score of 0.98**. The public leaderboard on 16 Nov was 0.968 / 0.964 / 0.960, so 0.98 is above everyone today. It is an ambitious target, not a guaranteed one: if the ground-truth masks are noisy at the boundaries, the ceiling may sit below 0.98. Nobody can guarantee a top-3 finish; this plan is built to make it likely.

**Five facts that decide the strategy:**

1. **The bonus is decided by the TAs running our `test.ipynb` + `model.pth` on 500 reserved images.** The Kaggle leaderboard does not decide it. A notebook that crashes on the TA's machine scores zero, so packaging is a first-class workstream (section 10).
2. **The Kaggle leaderboard is only 500 images.** Differences below about 0.005 are noise, which means the current top 3 are statistically tied. We select models on 5-fold cross-validation over the 5,000 training images, never on the leaderboard.
3. **One failed image costs 0.002.** If either mask is empty and the other is not, that image scores 0 on both metrics. To reach 0.98 we can afford almost no catastrophic images.
4. **Recall is counted twice** (inside IoU and again on its own), so slightly over-predicting beats under-predicting. The best threshold will likely be below 0.5.
5. **Images are stored as lossless WebP.** That suggests low-level editing traces (noise, generator artefacts) survive in the pixels. If the EDA confirms it, we must train at native resolution and never downscale.

## 2. Questions to email the TA today

The answers change the plan, so send these on day 1 (TA: He Jiaqi). Until answered, assume the "if no" column.

| Question | If yes | If no |
|---|---|---|
| Are ImageNet / DINOv3 / SAM pretrained backbones allowed? | Main plan as written | Fall back to section 6, track "from scratch" |
| Is external data allowed (public edit-localization datasets, our own synthetic edits)? | Add pretraining stage (section 8) | Skip it |
| May we pseudo-label the 500 public test images? | Add in phase 3 | Skip it |
| Can `model.pth` hold several networks (an ensemble)? | Ensemble of 2 to 3 | Single model with averaged weights |
| Extra pip packages (`timm`, `segmentation-models-pytorch`) on the TA machine? Internet access there? | Use them | Copy the model code into the notebook, torch + torchvision only |
| Limits on checkpoint size, inference time, GPU memory? | Size the final model to fit | Stay under 1 GB and 1 s per image to be safe |

Also note: `requirements.txt` lists `PTL>=0.3.0`, which looks like a typo for Pillow. Ask or ignore; do not install `PTL`.

## 3. Compute

| Platform | Use for | Verdict |
|---|---|---|
| **CityU HPC (Burgundy, Slurm) and CSLAB** | All serious training | **Primary.** The course slide says access details come by email. Request accounts today; queue time is the main risk. |
| **Kaggle Notebooks** | Steady background runs, fold training | **Secondary.** About 30 GPU-hours per week per person (commonly reported, check your quota page), so about 90 per week for three. Upload the data once as a private Kaggle dataset. |
| **Google Colab free** | EDA, debugging, the final clean-environment test | **Not enough on its own.** Unpublished limits, sessions die, the 14 GB zip must be re-copied every session. |
| Colab Pro (optional, ~US$10) | Burst capacity in the last week | Buy only if HPC queues are bad. |

So: yes, the project is *startable* on Colab, but a top-3 run needs HPC or Kaggle GPUs. A large backbone at 1024-pixel crops needs 16 to 24 GB of GPU memory with mixed precision.

**Compute budget rule:** run ablations on **fold 0 only** with a short schedule. Only finalists get all 5 folds.

## 4. Phase 0 (17 to 18 Nov): foundations

Nothing else starts until these are done. Everyone depends on them.

1. **Access:** HPC and CSLAB accounts, Kaggle team under the Canvas group name, TA email sent.
2. **Data:** download the 14.2 GB zip once, upload to Kaggle as a private dataset and to HPC scratch. Decode all masks from RLE to PNG once.
3. **Shared utilities** (verified code is in the appendix): RLE decode, the exact competition metric, a submission writer.
4. **Round-trip test:** decode every training RLE, re-encode with the TA's `mask_to_rle`, and assert the string is identical. This proves our reading of column-major, 1-based order.
5. **Two probe submissions** that tell us about the hidden test labels:
   - Submit the empty `sample_submission.csv`. The score equals **exactly the fraction of test images whose true mask is empty**.
   - Submit all-ones masks. Together with the first probe this gives the mean edited-area fraction in the test set.
6. **Folds:** one `folds.csv` committed to git, used by everyone. 5 folds, stratified by mask-area bin, and **grouped by source image** if the EDA finds several edits of the same photo (otherwise CV leaks and lies to us).
7. **EDA** (section 5).

## 5. EDA: questions that change decisions

| Question | How to check | Decision it drives |
|---|---|---|
| Image sizes and aspect ratios, train vs test | Histogram from `train.csv` and test files | Crop size, sliding-window settings |
| Share of empty masks | Count empty RLEs, plus probe 1 | Whether we need an image-level "edited or not" head, or must never output an empty mask |
| Mask area distribution, number of blobs | Per-image stats | Small-object handling, stratification, minimum blob size |
| Are unedited pixels untouched originals, or is the whole image regenerated? | Plot a high-pass residual (image minus median blur) and local noise variance, inside vs outside the mask | If the mask is visible in the noise: native resolution, no resizing, add a noise stream. If not: semantic model, larger context |
| Do mask edges snap to an 8- or 16-pixel grid? | Histogram of boundary coordinates mod 8 and mod 16 | Reveals latent-space blending; tells us what patch size and alignment matter |
| Are masks tight object outlines or loose shapes? | Look at 100 overlays | Boundary loss, dilation in post-processing |
| Duplicate or sibling images (same source photo) | Perceptual hash clustering across train and test | Grouped folds; leakage warning |
| Edit types (add, remove, replace) | Eyeball 200 samples, tag in a sheet | Failure-analysis categories for the report |

Deliverable: one EDA notebook with these plots. It goes straight into the report.

## 6. Model plan: three tracks

Each person owns one track. All tracks share folds, metric, and logging, so results are directly comparable and every run becomes a row in the report's ablation table.

### Track A (member A): pipeline and strong hierarchical baseline
- Owns the repo, data loader, training loop, CV, and the experiment log.
- Model: **SegFormer (MiT-B3, then B5)** and **ConvNeXt-V2 + UPerNet**. In the closest published benchmark for instruction-based edits (LocateEdit-Bench), plain SegFormer beat the specialised forensic networks, so this is the proven baseline.
- Goal: first leaderboard submission by 20 Nov.

### Track B (member B): foundation-model backbone
- Model: **DINOv3 ViT-L/16 with LoRA** (rank 32 on the QKV projections, backbone frozen) and a light convolutional decoder. A 2026 paper reports this simple recipe beating specialised detectors by 17 F1 points, and LoRA beating full fine-tuning, especially on small datasets. We have only 5,000 images, so this fits.
- Starting recipe from that paper's repo: AdamW, lr 3e-4, cosine schedule, 5 warm-up epochs, 512 crops. We then push the crop size up.
- Compare: ViT-B vs ViT-L, LoRA rank 16/32/64, LoRA vs full fine-tune with layer-wise lr decay, 512 vs 768 vs 1024 crops.
- DINOv3 weights are licence-gated on Hugging Face; request access on day 1. Fallback: DINOv2 or a SAM-family encoder.

### Track C (member C): forensic signal, inference, and packaging
- **Noise stream:** add a second input of high-pass residuals (SRM filters or a constrained first conv layer) fused into Track A's model. Worth it only if the EDA shows noise traces.
- **Inference stack:** sliding-window prediction at native resolution, test-time augmentation, threshold search, post-processing, ensembling (section 9).
- **Owns `test.ipynb` and `model.pth` from week 1**, not the last night (section 10).

### If pretrained weights are forbidden
Train a U-Net-style ConvNeXt from scratch at native-resolution crops with the noise stream, heavy copy-paste augmentation, and a longer schedule. Expect a lower ceiling; self-supervised pretraining on the 5,500 images themselves is the main lever.

## 7. Training recipe (shared defaults)

Change one thing at a time from these defaults.

| Item | Default | Variants to test |
|---|---|---|
| Input | Random native-resolution crops, 768 px | 512, 1024; resize-whole-image instead of crops |
| Augmentation | Horizontal flip, 90° rotations, mild colour jitter | Random scale 0.75 to 1.25 (may destroy noise traces, so measure it); copy-paste of edited regions between images |
| Do **not** add | JPEG compression, blur, strong resizing | Test set is lossless like the training set, so these only erase signal. Add back only if section 5 shows the test set differs |
| Loss | BCE + Dice, 1:1, Dice computed per image | + Lovász hinge; Tversky weighted towards recall (FN weight 0.7); boundary loss |
| Optimiser | AdamW, weight decay 0.05, cosine schedule, 5% warm-up | lr: 3e-4 for LoRA and decoders, 1e-5 to 6e-5 for fully fine-tuned backbones |
| Stability | Mixed precision, gradient clipping 1.0, EMA of weights (0.999) | With and without EMA |
| Length | 30 epochs for ablations, 60 to 100 for finalists | |
| Batch | 4 to 8 with gradient accumulation to an effective 16 | |
| Sampling | Make sure most crops contain some edited pixels (about 70%) | 50%, 90% |
| Seed | Fixed and logged; finalists run with 2 seeds | |

**Model selection:** keep the checkpoint with the best *competition score* on the validation fold (full images, sliding window), not the lowest loss.

## 8. Extra levers, in order of expected value

1. **Higher resolution and sliding-window inference.** Usually the biggest single gain in localization.
2. **Threshold and post-processing tuned on out-of-fold predictions** (section 9). Free points.
3. **Ensemble of different families** (one hierarchical model + one DINOv3). Different errors, so they average well.
4. **Pseudo-labelling the 500 public test images** with the ensemble, then retraining (only if the TA allows it).
5. **External pretraining** (only if allowed): train first on public edit-localization data, then fine-tune on ours. Candidates: DiffSeg30k (on Hugging Face), PromptForge-350k, DEAL-300K, MagicBrush. Check availability; several are announced but not yet released.
6. **Self-made synthetic data** (only if allowed): inpaint random regions of real photos with an open diffusion model and use the inpainting mask as the label.

## 9. Inference and post-processing

All of this is fitted on saved out-of-fold probability maps, so it costs no GPU time.

- **Sliding window** at native resolution, 25 to 50% overlap, blended with a Gaussian window. Pad to a multiple of the patch size.
- **TTA:** horizontal flip first. Then test vertical flip, 90° rotations, and scales 0.75 / 1.0 / 1.25. Keep only what improves CV.
- **Threshold:** sweep 0.20 to 0.60. Expect the optimum below 0.5 because of the recall term.
- **Empty-mask rule:** set by the EDA and probe 1. If the data has no empty masks, never output one: when the thresholded mask is empty, fall back to the highest-probability blob. If empties exist, add an image-level classifier head and tune its cut-off separately.
- **Clean-up:** remove blobs under a minimum area, fill holes, try a 1 to 3 pixel dilation. Each is kept only if CV improves.
- **Ensemble:** average probabilities with weights fitted on out-of-fold predictions. Maximum 3 networks so the TA run stays fast.

## 10. Final deliverable: do not lose the bonus here

- `test.ipynb` follows the TA template exactly. We only fill in `build_model`, `load_model`, `predict_binary_mask`. The `mask_to_rle` cell stays untouched.
- `model.pth` is a plain dictionary of tensors (the template loads with `weights_only=True`, which rejects pickled objects). For an ensemble: `{"model_a": state_dict, "model_b": state_dict}`. Save in half precision if size matters.
- Build the model with `pretrained=False`. The notebook must run **with no internet**.
- Handle any image size, including images smaller than the crop and odd dimensions. The output must be exactly `(height, width)` with values 0 and 1.
- Must also run on CPU and on a small GPU: batch size 1, mixed precision only when CUDA is present.
- **Dry run on 1 Dec, then again on the final files:** fresh Colab session, install only what our environment `.txt` lists, run all cells, upload the resulting CSV to Kaggle, and confirm the score matches our own submission to 4 decimals.
- Also submit: report notebook with training code and outputs, and the short environment `.txt`.

## 11. Timeline

| Dates | Phase | Exit gate |
|---|---|---|
| 17 to 18 Nov | 0: access, data, EDA, folds, metric, probes | RLE round-trip passes; probe scores recorded; `folds.csv` committed |
| 18 to 21 Nov | 1: one baseline per track | A leaderboard score ≥ 0.93; CV and leaderboard agree within 0.01 |
| 21 to 28 Nov | 2: ablations on fold 0 | Best single model CV ≥ 0.96; first working `test.ipynb` |
| 28 Nov to 2 Dec | 3: 5-fold finalists, ensemble, TTA, thresholds, pseudo-labels | Ensemble CV ≥ 0.975; dry run passes on 1 Dec |
| 3 Dec | **Model freeze.** No new ideas after this | Final training on all 5,000 images started |
| 4 to 5 Dec | 4: packaging, final dry run, report notebook | Zip uploaded to Canvas on 5 Dec |
| 6 Dec | Buffer only | |

The score gates are estimates. If CV and the leaderboard disagree by more than 0.01, stop and fix validation (usually leakage between folds) before doing anything else.

## 12. Team workflow

- **Repo layout:** `src/` (data, models, losses, metric, inference), `configs/` (one YAML per experiment), `notebooks/` (EDA, report), `scripts/` (train, predict, submit). Notebooks call into `src/`; no copy-pasted training code.
- **Environment:** Python 3.10, PyTorch 2.9, `timm`, `segmentation-models-pytorch`, `albumentations`, `opencv-python`, `pandas`, `wandb`. Managed with `uv`; versions pinned.
- **Experiment log:** one shared Weights & Biases project (or one shared spreadsheet). Every run has an ID `E###`, owner, config file, git commit, fold, CV score, and leaderboard score if submitted. **A run that is not logged did not happen.** This log becomes the report's experiment section.
- **Out-of-fold predictions:** every finalist saves its probability maps (8-bit PNG) to shared storage. Ensembling and threshold tuning need them.
- **Git:** short-lived branch per experiment, small pull requests, one other member reviews. Never commit data or checkpoints.
- **Kaggle submissions:** a shared, limited budget. Submit only when CV improves by at least 0.003, and record the CV and leaderboard pair each time.
- **Stand-up:** 15 minutes daily: what ran, what the number was, what runs next. Decisions are made on CV numbers.
- **Report writer:** gets the EDA notebook on 18 Nov and the experiment log weekly. 60% of the grade is technical correctness plus experiments and analysis, so every ablation and a failure-case gallery (worst 50 validation images, grouped by edit type) go in.

## 13. Risks

| Risk | Mitigation |
|---|---|
| Overfitting the 500-image leaderboard | Select on 5-fold CV only |
| CV leakage from sibling images | Grouped folds after the hash check |
| TA notebook failure | Track C owns it from week 1; two clean dry runs |
| Pretrained weights disallowed | Ask today; fallback in section 6 |
| HPC queue delays | Kaggle quota as a floor; ablations on one fold |
| Reserved test set differs from training data | Keep one robust, less-tuned model in the ensemble; avoid over-fitted post-processing |
| Last-week chaos | Hard freeze on 3 Dec |

## Appendix: verified helper code

Tested on 17 Nov: round-trips against the TA's encoder on 200 random masks and reproduces the TA's assertion.

```python
import numpy as np

def rle_to_mask(rle, h, w):
    """Column-major, 1-based 'start length' pairs -> (h, w) uint8 mask. Empty/NaN -> all zeros."""
    m = np.zeros(h * w, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        v = np.array(rle.split(), dtype=np.int64)
        for s, l in zip(v[0::2] - 1, v[1::2]):
            m[s:s + l] = 1
    return m.reshape((h, w), order="F")

def image_score(pred, gt):
    """Returns (IoU, Recall) for one image under the competition rules."""
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() and not g.any():
        return 1.0, 1.0
    if not p.any() or not g.any():
        return 0.0, 0.0
    tp = (p & g).sum()
    return tp / (p | g).sum(), tp / g.sum()

def competition_score(preds, gts):
    s = np.array([image_score(p, g) for p, g in zip(preds, gts)])
    return 0.7 * s[:, 0].mean() + 0.3 * s[:, 1].mean()
```

Read `train.csv` with `dtype={"ID": str}` (or the equivalent for its ID column) so leading zeros in IDs survive.

## References

- DINOv3 + LoRA baseline for image forensics: https://arxiv.org/abs/2604.16083 (code: https://github.com/Irennnne/DINOv3-IML)
- LocateEdit-Bench (SegFormer strongest on instruction-based edits): https://arxiv.org/abs/2602.05577
- PromptForge-350k: https://arxiv.org/abs/2603.29386
- ManipBench / ManipShield: https://arxiv.org/abs/2511.14259
- DiffSeg30k: https://arxiv.org/abs/2511.19111
- DEAL-300K: https://arxiv.org/abs/2511.23377
- DinoLizer: https://arxiv.org/abs/2511.20722
- CityU HPC account request: https://www.cityu.edu.hk/its/services-facilities/hpc-account-request
