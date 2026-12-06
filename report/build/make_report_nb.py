"""Build report/report.ipynb. Run from the repo root: python report/build/make_report_nb.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import report_lib as L  # noqa: E402

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(keepends=True)})


# =====================================================================================================
md(r"""
# Finding AI-edited pixels: CS4487 Course Project, Group 26

**Members:** Mohammad Omer Bin ABDULLAH, Muhammad MAHAD, Ashar Ahmed SIDDIQUI, Mahin KHATTAK

**Task.** Each photo was partly edited by an AI image editor. Predict, for every pixel, whether it was edited.
Score per image: IoU and recall of the predicted mask; overall **Score = 0.7 · mean IoU + 0.3 · mean recall**.

**Result.** Our final model scores **0.99338** on the public Kaggle leaderboard. It is an ensemble of two
U-Net + ConvNeXt-Large networks that see the photo **and two JPEG-trace maps** computed from it, trained with **pseudo-labels** of the public test photos.

| Milestone | What changed | Kaggle public |
|---|---|---|
| E001 | SegFormer MiT-B3, native-resolution crops, BCE + Dice | 0.94034 |
| E007 | U-Net decoder, MiT-B5, Lovász loss, 50 epochs | 0.95435 |
| E010 | + pseudo-labels of the public test photos (2 rounds) | 0.96545 |
| E014 | ConvNeXt-Large encoder, 1024 crops | 0.97574 |
| E015 | **+ JPEG-trace input maps** | 0.98981 |
| **Final** | **ensemble E015 + E020** | **0.99338** |

### How to read this notebook

| § | Section | What you find there |
|---|---|---|
| 1 | Setup | paths, the `RUN_FULL` switch |
| 2 | Data and metric | what the photos and edits look like, the metric, our validation split |
| 3 | Method | the code of every component, each with the reason it is there |
| 4 | JPEG-trace maps | the idea behind our largest single gain, checked on the data |
| 5 | Reproduction pipeline | the exact chain of 6 trainings that produced the final model, runnable |
| 6 | Experiments | all 20 experiments, one question at a time, with numbers and conclusions |
| 7 | Failure analysis | where the models still go wrong, and why |
| 8 | Validation vs Kaggle | how we chose models, and how far to trust each score |
| 9 | Final model | the ensemble, checked against our submission |
| 10 | Conclusions | what worked, what did not, limitations |
| 11 | Extra: personal test | the model on our own photos, edited by four AI editors |

**Running it.** All outputs below are real. Training cells run in *smoke* mode by default (`RUN_FULL = False`):
2 epochs on 16 photos, so the full code path executes in minutes; the numbers we discuss come from the logs of
our full runs (`report_data/runs/`), which the notebook loads and plots. With `RUN_FULL = True` the same cells
run the full configurations (about 56 GPU-hours of training on one NVIDIA A40). The test notebook `test.ipynb` + `model.pth`
reproduce our submission exactly. Code history: https://github.com/muhammadmahad4/AIGC-Detection
""")

md("## 1. Setup")
code(L.SETUP)

# =====================================================================================================
md(r"""
## 2. Data and metric

**Data.** 5,000 training photos with masks (run-length encoded), 500 public test photos without masks (Kaggle),
and 500 hidden test photos kept by the TAs. Photos are lossless WebP at their original size. The test photos
were edited by two named editors, **Grok and Step1X (250 each, in both test sets)**, as listed in the organisers'
`manifest.json` (`counts.public_test_cells` and `counts.ta_hidden_test_cells`); the editors of the training photos
are not documented. That difference turned out to matter more than anything else (sections 6.5 and 8).
""")
md(r"""
**Metric.** For each photo, IoU = |P ∩ G| / |P ∪ G| and recall = |P ∩ G| / |G|; the score averages them over photos,
0.7 · IoU + 0.3 · recall. Three consequences shaped our design:
1. **Every photo counts the same**, whatever the size of its edit, so a 0.1% edit weighs as much as a 60% one,
   and small edits are where scores are lost (section 7).
2. **Recall rewards over- rather than under-segmentation**: missing half of an edit costs more than painting
   twice its area. Threshold choice reflects this (best thresholds 0.35-0.45, below 0.5).
3. **An empty prediction scores 0** and every photo contains an edit, so our masks are **never empty**.
""")
code(L.RLE_METRIC)
code(r'''
def load_image(path):
    """Photos are read at native resolution as (H, W, 3) uint8."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


train = pd.read_csv(DATA_DIR / "train.csv", dtype={"ID": str, "annotation": str})
test = pd.read_csv(DATA_DIR / "test.csv", dtype={"ID": str})
manifest = json.loads((DATA_DIR / "manifest.json").read_text())
train["mp"] = train.height * train.width / 1e6
train["area_frac"] = train.annotation.map(rle_area) / (train.height * train.width)
test["mp"] = test.height * test.width / 1e6
print("counts:", manifest["counts"]["train"], "train /", manifest["counts"]["public_test"], "public test /",
      manifest["counts"]["ta_hidden_test"], "hidden test")
print("public test editors:", manifest["counts"]["public_test_cells"], "| hidden test editors:", manifest["counts"]["ta_hidden_test_cells"])
print(f"training photos with an empty mask: {(train.area_frac == 0).sum()}")
display(pd.DataFrame({"train": train.mp.describe(percentiles=[.05, .5, .95]), "test": test.mp.describe(percentiles=[.05, .5, .95])})
        .T.round(2).rename(columns=lambda c: f"megapixels {c}"))
display(train.area_frac.describe(percentiles=[.1, .25, .5, .75, .9]).to_frame("edited share of the photo").T.round(4))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].hist(train.mp, bins=60, alpha=.7, label="train", density=True)
ax[0].hist(test.mp, bins=60, alpha=.7, label="public test", density=True)
ax[0].set(xlabel="megapixels", ylabel="density", title="Photo size: 0.3 to 17 MP, same in train and test"); ax[0].legend()
ax[1].hist(np.log10(train.area_frac.clip(1e-4)), bins=60, color="C2")
ax[1].set(xlabel="edited share of the photo (log10)", ylabel="photos", title="Edit size: median 5%, long tail of tiny edits")
ax[1].set_xticks([-4, -3, -2, -1, 0], ["0.01%", "0.1%", "1%", "10%", "100%"])
plt.tight_layout(); plt.show()
''')
code(r'''
def thumb(img, size=360):
    im = Image.fromarray(img); im.thumbnail((size, size)); return np.asarray(im)


def overlay(img, mask, color=(255, 40, 40), alpha=0.45, size=360):
    t = thumb(img, size).astype(np.float32)
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(t.shape[1::-1], Image.NEAREST)) > 127
    t[m] = (1 - alpha) * t[m] + alpha * np.array(color)
    return t.astype(np.uint8)


picks = train.sort_values("area_frac").iloc[[200, 1500, 3000, 4500, 4950]]
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for ax, r in zip(axes, picks.itertuples()):
    img = load_image(DATA_DIR / "train/images" / f"{r.ID}.webp")
    ax.imshow(overlay(img, rle_to_mask(r.annotation, r.height, r.width))); ax.axis("off")
    ax.set_title(f"{r.ID}: {r.width}x{r.height}\nedited {r.area_frac:.1%}", fontsize=9)
plt.suptitle("Training photos with their edited region in red (from small to large edits)", y=1.02); plt.show()
''')
md(r"""
**Validation split.** 5 folds, stratified by edit size (deciles of the edited share), fixed seed. All experiments
train on folds 1-4 (4,000 photos) and validate on fold 0 (1,000 photos), so every validation score in this report
is on the same 1,000 photos. We checked that near-duplicate photos do not leak across folds (perceptual hashes of
all 5,500 photos: only 2 near-duplicate pairs in the training set).
""")
code(L.FOLDS)

# =====================================================================================================
md(r"""
## 3. Method

The final recipe in one paragraph: **random 1024×1024 crops at native resolution** (never resized), mostly centred
on edited pixels; a **U-Net decoder on an ImageNet-22k ConvNeXt-Large encoder**, with **two extra input channels of
JPEG-trace maps**; loss **BCE + Dice + Lovász**; AdamW, cosine schedule, bf16, **EMA** of the weights; prediction on
**overlapping 1024 tiles with 8-way flip/rotation averaging**, threshold 0.4, never empty. Trained on the labelled
photos plus **pseudo-labelled public test photos**. Two such networks, trained on different data with different
teachers, are averaged.

Each block below is the code we used (from our repository, condensed), with the experiment that motivated it.

### 3.1 Data pipeline: native resolution, edit-centred crops

* **No resizing.** Photos are 0.3-17 MP; resizing a 12 MP photo to 1024 px would average away the pixel-level
  traces an editor leaves. We train on random crops and predict on tiles at full resolution.
* **70% of crops centred near an edited pixel.** The median edit covers 5% of the photo, so uniform crops would
  mostly show untouched pixels.
* **Only flips and 90° rotations.** E002 added random zoom (0.75-1.25×) and colour jitter for robustness to new
  editors: validation fell by 0.012 and Kaggle by 0.007. Blurring or recolouring destroys the evidence.
""")
code(L.DATA)
md(r"""
### 3.2 Model: U-Net decoder on a pretrained encoder

* **Decoder (E006):** SegFormer's own decoder predicts at 1/4 resolution and upsamples 4×; 73% of E001's lost points
  were on edits under 5% of the photo, where a blurry boundary is a large share of the area. A U-Net decoder
  rebuilds the mask stage by stage with skip connections up to full resolution: +0.0020 validation, +0.0024 Kaggle.
* **Encoder size mattered more on Kaggle than on validation:** MiT-B3 → B5 (E003) +0.0014 val but +0.0084 Kaggle;
  MiT-B5 → ConvNeXt-Large ImageNet-22k (E011) +0.0078 val, +0.0074 Kaggle. A larger pretrained encoder generalises
  better to the unseen test editors.
* **Extra input channels (E015)** enter through a zero-initialised extra weight on the first convolution, so the
  pretrained network is unchanged at the start of training.
""")
code(L.MODEL)
md(r"""
### 3.3 Loss: BCE + Dice + Lovász

Dice is computed per crop, like the per-photo metric. **Lovász hinge** (E004) optimises a convex surrogate of IoU
directly; it helped most on small edits: +0.0047 Kaggle on MiT-B3 (E004 vs E001).
""")
code(L.LOSS)
md(r"""
### 3.4 Inference: overlapping tiles, Gaussian blending, 8-way TTA

The photo is covered with 1024×1024 tiles overlapping by 25%; each tile's probabilities are weighted by a Gaussian
so tile borders do not show. Each tile is predicted in its 8 flip/rotation views and the logits averaged (E009:
+0.0005 Kaggle over a single horizontal flip, kept because it is never worse). The same function serves
validation (1 view, for speed), teacher maps for pseudo-labels, and the final submission.
""")
code(L.INFER)
md(r"""
### 3.5 Training loop

AdamW (weight decay 0.05), learning rate 3e-4 for the decoder and 0.2× for the pretrained encoder, 5% warm-up then
cosine decay, gradient clipping at 1, bf16 autocast. An **exponential moving average (EMA, decay 0.999)** of the
weights is what we validate and save: it is smoother than the raw weights. Validation (full resolution, fold 0)
sweeps thresholds 0.20-0.65 and keeps the best epoch and threshold. Runs trained on all 5,000 photos (E019, E020)
have no validation, so they keep the last epoch and threshold 0.4: in E014-E018 the last epoch was within 0.0004 of
the best and the best threshold was 0.35-0.45. Everything needed to resume is saved after every epoch: our HPC
jobs are limited to 2 hours, so each long run was 5-8 chained jobs.
""")
code(L.TRAIN)
md(r"""
### 3.6 Teacher maps and pseudo-labels

A trained model (the *teacher*) predicts the 500 public test photos with 8-way TTA; each probability map is turned
into a mask with the teacher's threshold and the never-empty rule. Not every map is trustworthy, so each photo gets
a **confidence** = (pixels with p ≥ 0.9) / (pixels with p > 0.1): 1.0 means every candidate pixel is confidently
edited, low values mean a soft, uncertain map. The most confident **80%** (400 photos) are kept and added to the
next model's training set, shown twice per epoch from E010 on (`pseudo_repeat: 2`) so the test editors weigh more.
""")
code(L.PSEUDO)

# =====================================================================================================
md(r"""
## 4. JPEG-trace maps: the idea behind our largest gain

The source photos were JPEGs before the AI editor touched them; the dataset stores them losslessly. So **untouched
pixels still carry JPEG traces, while pixels regenerated by the editor do not**. Two maps measure this, per pixel,
from the photo alone (no learning):

1. **Lattice map.** JPEG stores each 8×8 block's DCT coefficients rounded to multiples of a quantisation step q.
   After decoding, the coefficients of an untouched block still sit near multiples of q. We find the 8×8 grid
   offset, estimate q for each of the 63 AC frequencies from the photo itself, and score each block by the mean of
   cos(2πc/q) over its coefficients: 1 = on the lattice (untouched), low = regenerated, 0.5 = no evidence.
2. **Colour-table map.** A JPEG decoder converts integer YCbCr to RGB; only about a quarter of all RGB colours
   can come out of that conversion. A pixel whose exact colour cannot be produced by a decoder was not decoded
   from the JPEG: it was regenerated.
""")
code(L.JPEG)
code(r'''
val_ids = folds[folds.fold == 0].ID
ex = train[train.ID.isin(val_ids)].query("0.05 < area_frac < 0.3").iloc[3]
img = load_image(DATA_DIR / "train/images" / f"{ex.ID}.webp")
t0 = time.time(); maps = aux_maps(img); dt = time.time() - t0
gt = rle_to_mask(ex.annotation, ex.height, ex.width)
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
ax[0].imshow(thumb(img, 600)); ax[0].set_title(f"photo {ex.ID} ({ex.width}x{ex.height})")
ax[1].imshow(thumb(gt * 255, 600), cmap="gray"); ax[1].set_title(f"true edit ({ex.area_frac:.1%})")
ax[2].imshow(thumb(maps[..., 0], 600), cmap="RdYlGn", vmin=0, vmax=255); ax[2].set_title("lattice map (green = on JPEG lattice)")
ax[3].imshow(thumb(maps[..., 1], 600), cmap="RdYlGn", vmin=0, vmax=255); ax[3].set_title("colour table (red = impossible colour)")
for a in ax: a.axis("off")
plt.show(); print(f"maps computed in {dt:.1f}s for {ex.width * ex.height / 1e6:.1f} MP")
''')
md(r"""
**How informative are the maps on their own?** Below, over the 1,000 validation photos: the average map value
inside and outside the true edit, and the competition score of a trivial predictor that marks every pixel the map
calls "not JPEG" (colour impossible, or lattice score < 0.5). Cached maps are read when available (we computed
them once for all 5,500 photos); otherwise they are computed.
""")
code(r'''
def map_stats(ids, limit=None):
    rows = []
    aux_dir = AUX_CACHE if AUX_CACHE.exists() else WORK / "aux_jpeg"
    ids = list(ids)[:limit]
    ensure_aux([(i, DATA_DIR / "train/images") for i in ids], aux_dir, workers=8)
    for i in ids:
        r = train_idx.loc[i]
        a8 = load_aux(aux_dir, i)
        a = a8.astype(np.float32) / 255
        g = rle_to_mask(r.annotation, r.height, r.width).astype(bool)
        lat, tab = a[..., 0], a[..., 1]
        rows.append({"ID": i, "has_lattice": bool((a8[..., 0] != 128).any()),
                     "lat_in": lat[g].mean(), "lat_out": lat[~g].mean() if (~g).any() else np.nan,
                     "tab_in": tab[g].mean(), "tab_out": tab[~g].mean() if (~g).any() else np.nan,
                     **dict(zip(["iou_tab", "rec_tab"], image_score(tab < 0.5, g))),
                     **dict(zip(["iou_lat", "rec_lat"], image_score(lat < 0.5, g))),
                     **dict(zip(["iou_both", "rec_both"], image_score((tab < 0.5) | (lat < 0.5), g)))})
    return pd.DataFrame(rows)


train_idx = train.set_index("ID")
ms = map_stats(val_ids, limit=None if RUN_FULL or AUX_CACHE.exists() else 150)
print(f"{len(ms)} validation photos; JPEG lattice found in {ms.has_lattice.mean():.0%} of them")
display(pd.DataFrame({"inside edits": [ms.lat_in.mean(), ms.tab_in.mean()], "outside edits": [ms.lat_out.mean(), ms.tab_out.mean()]},
                     index=["lattice map (1 = on lattice)", "colour table (1 = JPEG colour)"]).round(3))
display(pd.DataFrame({"score": [competition_score(ms[f"iou_{k}"], ms[f"rec_{k}"]) for k in ("tab", "lat", "both")]},
                     index=["colour impossible", "lattice < 0.5", "either"]).round(4).rename_axis("map-only predictor"))
''')
md(r"""
**The colour table is the strong signal:** outside the edits essentially every pixel has a JPEG-reachable colour,
inside only about 3 in 10 do. Marking "impossible" colours alone already scores about 0.71, more than many trained
models would on a new editor. **The lattice is weaker**: a JPEG grid is detected in only about a quarter of the
photos (in the others no 8×8 grid survives, for example if a photo was resized after decoding), and where it is found, flat regions
carry no evidence. Neither rule is a good predictor on its own: about 30% of regenerated pixels happen to have
JPEG-reachable colours, so the map is speckled inside edits and boundaries are ragged. Fed to the network as **extra inputs next to the RGB
photo**, they gave our largest single gain: **+0.0086 validation and +0.0141 Kaggle** (E015 vs E014, the only change).
The network learns where to trust them; section 7 shows the one place where it trusts them too much.
""")

# =====================================================================================================
md(r"""
## 5. Reproduction pipeline: from scratch to the final ensemble

The final ensemble is the end of a **chain of teachers**: a model predicts the public test photos, its most
confident predictions become pseudo-labels, and the next model trains on them. Why pseudo-labels: the test photos
come from two editors (Grok, Step1X) that may not be in the training set, and validation cannot see them. Training on
confident predictions of the test photos themselves lets the next model learn those editors' traces. Pseudo-labels
are used for training only, never for validation.

```
 stage 0   folds + JPEG-trace maps for 5,500 photos                                       (~0.5 h)
 stage 1   E007  U-Net + MiT-B5, 4,000 photos, 50 ep              -> labels L7   (val 0.9702, Kaggle 0.95435)    7.9 h
 stage 2   E008  same + L7                                         -> labels L8   (val 0.9699, Kaggle 0.96052)    8.6 h
 stage 3   E011  U-Net + ConvNeXt-L, 768 crops, 30 ep, L8 x2       -> labels L11  (val 0.9788, Kaggle 0.97287)    3.6 h
 stage 4   E015  ConvNeXt-L, 1024 crops + JPEG maps, 45 ep, L11 x2 -> FINAL E015   (val 0.9902, Kaggle 0.98981)    9.5 h
 stage 5   E019  JPEG model, all 5,000 photos, map dropout, 60 ep  -> labels L19               (Kaggle 0.97927)   12.4 h
 stage 6   E020  E019 recipe + L19 x2                               -> FINAL E020               (Kaggle 0.98637)   14.4 h
 stage 7   ensemble: mean of the two probability maps, threshold 0.4                           (Kaggle 0.99338)
                                                            training time of stages 1-6 (one A40, from the logs): 56 h
```

E010 (the second pseudo-label round on MiT-B5) is not on the path: E011 used E008's labels directly with the
larger encoder. The configurations below are the exact ones of our runs.

**Modes.** `RUN_FULL = False` (default): each stage trains for 2 epochs on 16 photos, validates on 8, and the teacher
labels 12 test photos: the whole chain runs in about half an hour and exercises every line. After each stage we
plot the **logs of our full run**. `RUN_FULL = True`: full data and epochs. `USE_SHIPPED_LABELS = True` makes each
stage train on **our** labels from the previous stage (folder `pseudo_labels/`), so any single stage can be
reproduced alone.
""")
code(r'''
USE_SHIPPED_LABELS = False
BASE = {
    "data": {"crop_size": 768, "pos_crop_prob": 0.7, "num_workers": 8, "pseudo_csv": None, "pseudo_repeat": 1, "aux_dropout": 0.0},
    "model": {"encoder": "mit_b5"},
    "train": {"seed": 4487, "epochs": 50, "batch_size": 8, "grad_accum": 1, "lr": 3e-4, "encoder_lr_mult": 0.2,
              "weight_decay": 0.05, "warmup_frac": 0.05, "grad_clip": 1.0, "ema_decay": 0.999},
    "val": {"every": 5, "tile": 768, "batch_size": 8, "final_threshold": 0.4},
}


def cfg_with(**sections):
    c = copy.deepcopy(BASE)
    for s, kv in sections.items():
        c[s].update(kv)
    return c


CONVNEXT = {"encoder": "tu-convnext_large.fb_in22k_ft_in1k"}
JPEG_1024 = dict(data={"crop_size": 1024, "aux_dir": str(AUX_CACHE)},
                 model={**CONVNEXT, "extra_in": 2},
                 train={"batch_size": 2, "grad_accum": 4},
                 val={"every": 10, "tile": 1024, "batch_size": 4})
CONFIGS = {
    "e007": cfg_with(),
    "e008": cfg_with(),                                                      # + E007's labels
    "e011": cfg_with(data={"pseudo_repeat": 2}, model=CONVNEXT, train={"epochs": 30, "batch_size": 4, "grad_accum": 2},
                     val={"every": 10}),                                     # + E008's labels, shown twice
    "e015": cfg_with(data={**JPEG_1024["data"], "pseudo_repeat": 2}, model=JPEG_1024["model"],
                     train={**JPEG_1024["train"], "epochs": 45}, val=JPEG_1024["val"]),   # + E011's labels
    "e019": cfg_with(data={**JPEG_1024["data"], "aux_dropout": 0.3}, model=JPEG_1024["model"],
                     train={**JPEG_1024["train"], "epochs": 60}, val=JPEG_1024["val"]),
    "e020": cfg_with(data={**JPEG_1024["data"], "aux_dropout": 0.3, "pseudo_repeat": 2}, model=JPEG_1024["model"],
                     train={**JPEG_1024["train"], "epochs": 60}, val=JPEG_1024["val"]),  # + E019's labels
}
FOLD = {"e007": 0, "e008": 0, "e011": 0, "e015": 0, "e019": -1, "e020": -1}
REAL_RUN = {"e007": "e007_unet_lovasz_b5_long_f0", "e008": "e008_pseudo_unet_b5_f0", "e011": "e011_pseudo2_convnext_l_f0",
            "e015": "e015_convnext_l_1024_jpeg_f0", "e019": "e019_final_a_convnext_l_1024_jpeg_auxdrop_all",
            "e020": "e020_final_b_convnext_l_1024_jpeg_auxdrop_pseudo_all"}
TEST_IDS = list(test.ID) if RUN_FULL else list(test.ID[:12])
MODE = "full" if RUN_FULL else "smoke"


def smoke(cfg):
    c = copy.deepcopy(cfg)
    c["train"].update(epochs=2, train_limit=16); c["val"].update(every=1, limit=8)
    c["data"].update(num_workers=4, pseudo_limit=8)
    return c


# --- check: these dictionaries are exactly the configurations of our runs (config.yaml saved by each run)
import yaml
KEYS = [("data", "crop_size"), ("data", "pseudo_repeat"), ("data", "aux_dropout"), ("model", "encoder"), ("model", "extra_in"),
        ("train", "epochs"), ("train", "batch_size"), ("train", "grad_accum"), ("train", "lr"), ("train", "encoder_lr_mult"),
        ("train", "weight_decay"), ("train", "ema_decay"), ("val", "tile")]
for k, run in REAL_RUN.items():
    real = yaml.safe_load((RUNS / run / "config.yaml").read_text())
    default = {("data", "pseudo_repeat"): 1, ("data", "aux_dropout"): 0.0, ("model", "extra_in"): None}
    val = lambda d, s, f: d[s].get(f, default.get((s, f))) if d[s].get(f) is not None else default.get((s, f))  # noqa: E731
    diff = [f"{s}.{f}: ours {val(CONFIGS[k], s, f)} vs run {val(real, s, f)}" for s, f in KEYS if val(CONFIGS[k], s, f) != val(real, s, f)]
    print(f"{k}: {'matches the run config' if not diff else diff}   | run used pseudo-labels: {real['data'].get('pseudo_csv')}")
''')
code(r'''
def read_metrics(run):
    """Our metrics.csv: 4 columns on training epochs, 11 on validation epochs (header written once)."""
    cols = ["epoch", "train_loss", "lr", "train_sec", "score@0.5", "miou@0.5", "best_thr", "score@best", "miou@best", "mrecall@best", "val_sec"]
    rows = [r for r in csv.reader(open(RUNS / run / "metrics.csv")) if r and r[0] != "epoch"]
    return pd.DataFrame([dict(zip(cols, map(float, r))) for r in rows]).reindex(columns=cols)


def best_json(run):
    p = RUNS / run / "best.json"
    return json.loads(p.read_text()) if p.exists() else {}


def show_real(key, kaggle):
    """Training curve and result of our full run for this stage."""
    run = REAL_RUN[key]
    m, b = read_metrics(run), best_json(run)
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
    ax[0].plot(m.epoch, m.train_loss); ax[0].set(xlabel="epoch", ylabel="train loss", title=f"{key.upper()} (full run): training loss")
    v = m.dropna(subset=["score@best"])
    if len(v):
        ax[1].plot(v.epoch, v["score@best"], "o-"); ax[1].set(xlabel="epoch", ylabel="val score (fold 0)", title="validation")
    else:
        ax[1].text(0.5, 0.5, "trained on all photos:\nno validation", ha="center", va="center", transform=ax[1].transAxes); ax[1].set_axis_off()
    plt.tight_layout(); plt.show()
    hours = (m.train_sec.sum() + m.val_sec.fillna(0).sum()) / 3600
    val = f"val {b['score@best']:.4f} (epoch {b['epoch']}, thr {b['best_thr']})" if b.get("score@best") else f"last epoch, thr {b.get('best_thr')}"
    print(f"{key.upper()} full run: {val}, Kaggle {kaggle}, {len(m)} epochs, {hours:.1f} GPU-hours")


def stage(key, teacher_labels=None, shipped=None):
    cfg = copy.deepcopy(CONFIGS[key])
    if shipped and USE_SHIPPED_LABELS:
        teacher_labels = PSEUDO_DIR / shipped
    cfg["data"]["pseudo_csv"] = str(teacher_labels) if teacher_labels else None
    if not RUN_FULL:
        cfg = smoke(cfg)
    t0 = time.time()
    best = train_run(cfg, FOLD[key], WORK / MODE / key)
    print(f"[{MODE}] {key} done in {(time.time() - t0) / 60:.1f} min: {best}")
    return cfg, best


def teach(key, cfg, best):
    """The trained model labels the public test photos."""
    model = load_member(WORK / MODE / key, cfg["model"])
    probs = predict_test_maps(model, cfg, WORK / MODE / f"{key}_probs_test", TEST_IDS)
    del model; torch.cuda.empty_cache()
    return make_pseudo(probs, best["best_thr"], WORK / MODE / f"{key}_test_pseudo.csv")
''')
md("### Stage 0: folds and JPEG maps\nThe folds were recomputed and checked in section 2. JPEG maps are computed on demand by each JPEG stage (`ensure_aux`) and cached.")
md("### Stage 1: E007, the first teacher (U-Net + MiT-B5, no pseudo-labels)")
code(r'''
cfg7, best7 = stage("e007")
labels7 = teach("e007", cfg7, best7)
show_real("e007", 0.95435)
''')
md("### Stage 2: E008, trained with E007's labels")
code(r'''
cfg8, best8 = stage("e008", labels7, shipped="e007_test_pseudo.csv")
labels8 = teach("e008", cfg8, best8)
show_real("e008", 0.96052)
''')
md("### Stage 3: E011, ConvNeXt-Large with E008's labels (shown twice per epoch)")
code(r'''
cfg11, best11 = stage("e011", labels8, shipped="e008_test_pseudo.csv")
labels11 = teach("e011", cfg11, best11)
show_real("e011", 0.97287)
''')
md("### Stage 4: E015 (final ensemble member): JPEG maps, 1024 crops, E011's labels")
code(r'''
cfg15, best15 = stage("e015", labels11, shipped="e011_test_pseudo.csv")
show_real("e015", 0.98981)
''')
md("### Stage 5: E019, all 5,000 photos, JPEG-map dropout, no pseudo-labels: the teacher of E020")
code(r'''
cfg19, best19 = stage("e019")
labels19 = teach("e019", cfg19, best19)
show_real("e019", 0.97927)
''')
md("### Stage 6: E020 (final ensemble member): E019's recipe with E019's labels")
code(r'''
cfg20, best20 = stage("e020", labels19, shipped="e019_test_pseudo.csv")
show_real("e020", 0.98637)
''')
md("### Stage 7: the ensemble\nMean of the two members' probability maps, threshold 0.4, never empty; written in the Kaggle format.")
code(r'''
def ensemble_csv(member_dirs, cfgs, ids, out_csv, threshold=0.4):
    models = [load_member(d, c["model"]) for d, c in zip(member_dirs, cfgs)]
    aux = cfgs[0]["data"]["aux_dir"]
    ensure_aux([(i, DATA_DIR / "test/images") for i in ids], aux, workers=4)
    rows = []
    for i in ids:
        img = np.concatenate([load_image(DATA_DIR / "test/images" / f"{i}.webp"), load_aux(aux, i)], axis=-1)
        x = normalize(img)[None].to(DEVICE)
        prob = sum(predict_prob(m, x, tta=8) for m in models) / len(models)
        rows.append({"ID": i, "Predicted": mask_to_rle(binarize(prob, threshold).cpu().numpy().astype(np.uint8))})
    del models; torch.cuda.empty_cache()
    sub = pd.DataFrame(rows); sub.to_csv(out_csv, index=False)
    return sub


sub = ensemble_csv([WORK / MODE / "e015", WORK / MODE / "e020"], [cfg15, cfg20], TEST_IDS[:4], WORK / MODE / "ensemble_submission.csv")
display(sub.assign(Predicted=sub.Predicted.str.slice(0, 60)))
print("(smoke models: 2 epochs on 16 photos, so these masks are not meaningful; section 9 runs the real ensemble)" if not RUN_FULL else "")
''')

# =====================================================================================================
md(r"""
## 6. Experiments

Rule we followed: **each experiment changes one thing** relative to the best model so far (E014 changed two, on
purpose). Model selection: if two models differ on Kaggle by **≥ 0.003**, Kaggle decides (500 photos: smaller
differences are mostly noise, about ±1-2 photos); otherwise validation decides (1,000 photos, but the training
editors only). Validation and Kaggle columns below are read from our run logs and the Kaggle submission history.
""")
code(r'''
E = [  # id, run folder (None: no training run of its own), one change, Kaggle public, TTA used for Kaggle
    ("E001", "e001_segformer_b3_f0", "SegFormer MiT-B3 (45M), 768 crops, 30 ep, BCE+Dice", 0.94104, "flip"),
    ("E002", "e002_segformer_b3_robust_f0", "E001 + random zoom 0.75-1.25x + colour jitter", 0.93375, "flip"),
    ("E003", "e003_segformer_b5_f0", "E001 with MiT-B5 (82M)", 0.94948, "flip"),
    ("E004", "e004_lovasz_b3_f0", "E001 + Lovasz loss", 0.94576, "flip"),
    ("E005", "e005_lovasz_b5_f0", "MiT-B5 + Lovasz", 0.94741, "flip"),
    ("E006", "e006_unet_lovasz_b5_f0", "E005 with a U-Net decoder", 0.94979, "flip"),
    ("E007", "e007_unet_lovasz_b5_long_f0", "E006, 50 epochs instead of 30", 0.95435, "flip"),
    ("E008", "e008_pseudo_unet_b5_f0", "E007 + pseudo-labels from E007", 0.96052, "flip"),
    ("E009", None, "E008 weights, 8-way TTA instead of flip", 0.96100, "8-way"),
    ("E010", "e010_pseudo2_unet_b5_f0", "E007 + pseudo-labels from E008, shown twice", 0.96545, "8-way"),
    ("E011", "e011_pseudo2_convnext_l_f0", "E010 with ConvNeXt-L 22k (203M), 30 ep", 0.97287, "8-way"),
    ("E012", "e012_convnext_l_pseudo3_f0", "E011 + pseudo-labels from E011 (round 3)", 0.97239, "8-way"),
    ("E013", "e013_convnext_l_highpass_f0", "E012 + SRM high-pass residual stem", 0.97353, "8-way"),
    ("E014", "e014_convnext_l_1024_45ep_f0", "E012 with 1024 crops + 45 epochs", 0.97574, "8-way"),
    ("E015", "e015_convnext_l_1024_jpeg_f0", "E014 + JPEG-trace input maps", 0.98981, "8-way"),
    ("E016", "e016_convnext_l_1024_jpeg_nopseudo_f0", "E015 without pseudo-labels", 0.97479, "8-way"),
    ("E017", "e017_convnext_l_1024_jpeg_nopseudo_60ep_f0", "E016, 60 epochs", 0.97900, "8-way"),
    ("E018", "e018_convnext_l_1024_jpeg_nopseudo_60ep_auxdrop_f0", "E017 + JPEG-map dropout 0.3", 0.97982, "8-way"),
    ("E019", "e019_final_a_convnext_l_1024_jpeg_auxdrop_all", "E018 on all 5,000 photos (no val)", 0.97927, "8-way"),
    ("E020", "e020_final_b_convnext_l_1024_jpeg_auxdrop_pseudo_all", "E019 + pseudo-labels from E019", 0.98637, "8-way"),
    ("ENS-a", None, "mean of E015 + E014 (RGB)", 0.98939, "8-way"),
    ("ENS-b", None, "mean of E015 + E014 + E020", 0.99132, "8-way"),
    ("ENS-c", None, "mean of E015 + E020  (final)", 0.99338, "8-way"),
]
RUN_OF = {eid: run for eid, run, *_ in E}
rows = []
for eid, run, change, kag, tta in E:
    b = best_json(run) if run else {}
    meta = json.loads((RUNS / run / "meta.json").read_text()) if run and (RUNS / run / "meta.json").exists() else {}
    m = read_metrics(run) if run else None
    rows.append({"exp": eid, "change": change, "val": b.get("score@best"), "val mIoU": b.get("miou@best"),
                 "val mRecall": b.get("mrecall@best"), "thr": b.get("best_thr"), "Kaggle": kag, "TTA": tta,
                 "params (M)": round(meta["params_total"] / 1e6, 1) if meta else None,
                 "GPU h": round((m.train_sec.sum() + m.val_sec.fillna(0).sum()) / 3600, 1) if m is not None else None})
X = pd.DataFrame(rows).set_index("exp")
X["Δ Kaggle vs prev best"] = (X.Kaggle - X.Kaggle.cummax().shift()).round(4)
display(X.style.format({"params (M)": "{:.1f}", "GPU h": "{:.1f}", "val": "{:.4f}", "val mIoU": "{:.4f}", "val mRecall": "{:.4f}", "Kaggle": "{:.5f}", "thr": "{:.2f}",
                        "Δ Kaggle vs prev best": "{:+.4f}"}, na_rep="")
        .background_gradient(subset=["Kaggle"], cmap="Greens"))
print(f"total GPU time of these runs: {X['GPU h'].sum():.0f} hours on one A40")
''')
code(r'''
fig, ax = plt.subplots(figsize=(13, 4.5))
k = X.Kaggle
ax.plot(range(len(k)), k.values, "o-", color="C0", label="Kaggle public")
ax.plot(range(len(k)), X.val.values, "s--", color="C1", alpha=.7, label="validation (fold 0)")
ax.plot(range(len(k)), k.cummax().values, color="C2", lw=3, alpha=.3, label="best Kaggle so far")
ax.set_xticks(range(len(k)), k.index, rotation=45)
for name, x0, x1, col in [("SegFormer\n(MiT)", 0, 4.5, "C7"), ("U-Net + MiT-B5", 4.5, 9.5, "C4"), ("U-Net + ConvNeXt-L", 9.5, 13.5, "C5"),
                          ("+ JPEG maps", 13.5, 19.5, "C3"), ("ensembles", 19.5, 22.5, "C2")]:
    ax.axvspan(x0, x1, color=col, alpha=.07); ax.text((x0 + x1) / 2, 0.931, name, ha="center", fontsize=8)
for e, note in [("E008", "pseudo-labels"), ("E011", "ConvNeXt-L"), ("E015", "JPEG maps"), ("E016", "no pseudo"), ("ENS-c", "final")]:
    i = list(k.index).index(e); ax.annotate(note, (i, k[e]), xytext=(i - .3, k[e] + .006), fontsize=8, arrowprops={"arrowstyle": "-", "alpha": .4})
ax.set(ylim=(0.928, 0.997), ylabel="score", title="Score over our 20 experiments and 3 ensembles"); ax.legend(loc="lower right")
plt.show()
''')
md(r"""
### 6.1 Why validation and Kaggle disagree: the first question we had to answer

E001 scored 0.963 on validation but 0.940 on Kaggle. Before tuning anything we checked where the gap came from:

| Hypothesis | Check | Result |
|---|---|---|
| Bug in the submission path | predict fold 0 with the submission code | reproduces validation (0.96268 vs 0.96279): no bug |
| Leakage between folds inflates validation | perceptual hashes of all 5,500 photos | only 2 near-duplicate pairs: validation is honest |
| Test photos differ globally (size, compression, colour) | image statistics | same distributions |
| Model less sure on test photos | compare probability maps | same confidence (median 0.991 vs 0.993): the gap is **confident mistakes** |
| Mistakes are small stray regions | drop regions < 5% of the largest | val −0.003, Kaggle −0.0011: the small regions are real |
| Model uses editor-specific shortcuts | E002: zoom + colour augmentation | val −0.012, Kaggle −0.007: ruled out |
| Model lacks capacity to generalise to new editors | E003: MiT-B5 instead of B3 | val +0.0014 but **Kaggle +0.0084**: supported |

**Conclusion that guided the rest of the project:** the gap is about the *editors*, not the photos. Changes that
help generalisation (capacity, pseudo-labels of the test editors, editor-independent evidence like JPEG traces)
move Kaggle much more than validation, because validation uses the training editors.

### 6.2 Architecture: encoder and decoder
""")
code(r'''
def compare(pairs, title):
    """pairs: (label, base exp, new exp). Differences in validation and Kaggle."""
    d = pd.DataFrame([{"comparison": lab, "base": a, "new": b, "Δ val": X.val[b] - X.val[a] if pd.notna(X.val[b]) and pd.notna(X.val[a]) else np.nan,
                       "Δ Kaggle": X.Kaggle[b] - X.Kaggle[a]} for lab, a, b in pairs])
    d["verdict (rule)"] = np.where(d["Δ Kaggle"].abs() >= .003, np.where(d["Δ Kaggle"] > 0, "better (Kaggle)", "worse (Kaggle)"),
                                   np.where(d["Δ val"].fillna(0) > 0, "tie on Kaggle, better val", "tie on Kaggle, not better val"))
    display(Markdown(f"**{title}**")); display(d.style.format({"Δ val": "{:+.4f}", "Δ Kaggle": "{:+.4f}"}, na_rep="n/a").hide(axis="index"))


compare([("bigger MiT encoder B3 -> B5", "E001", "E003"),
         ("Lovasz on B5 (vs B5 without)", "E003", "E005"),
         ("U-Net decoder (vs SegFormer decoder)", "E005", "E006"),
         ("MiT-B5 -> ConvNeXt-L 22k (same labels)", "E010", "E011"),
         ("SRM high-pass stem", "E012", "E013")], "Architecture")
''')
md(r"""
* **Encoder capacity is the strongest architectural lever**, and shows up mostly on Kaggle: B3 → B5 moved Kaggle 6×
  more than validation; ConvNeXt-L (convolutional, ImageNet-22k pretraining, 203M parameters) added +0.0074 Kaggle
  and +0.0078 validation. ConvNeXt's local convolutions with large receptive fields suit a task where the evidence is
  texture-level.
* **U-Net decoder**: a consistent small gain on both (sharper boundaries on small edits, section 7.1).
* **High-pass (SRM) stem** (30 fixed noise-residual filters on RGB, zero-initialised, as used in steganalysis): Kaggle
  +0.0011 (noise) but validation −0.0017, and slower early training. **Rejected** by our rule. The JPEG maps
  (E015) later proved to be a much more direct way to give the network low-level evidence.
* E005 (B5 + Lovász) vs E003: −0.0021 Kaggle, +0.0010 val, both about one photo: a tie; we kept Lovász because it
  helped clearly on B3 (6.3).

### 6.3 Training recipe: loss, augmentation, crop size, length
""")
code(r'''
compare([("Lovasz loss (B3)", "E001", "E004"),
         ("zoom + colour augmentation (B3)", "E001", "E002"),
         ("30 -> 50 epochs (U-Net B5)", "E006", "E007"),
         ("768 -> 1024 crops, 30 -> 45 epochs", "E012", "E014"),
         ("45 -> 60 epochs (no pseudo-labels)", "E016", "E017"),
         ("JPEG-map dropout 0.3", "E017", "E018"),
         ("fold 0 -> all 5,000 photos", "E018", "E019"),
         ("flip TTA -> 8-way TTA (same weights)", "E008", "E009")], "Training recipe and inference")
curves = {e: read_metrics(RUN_OF[e]) for e in ["E006", "E007", "E011", "E014", "E016", "E017"]}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for e, m in curves.items():
    v = m.dropna(subset=["score@best"])
    ax[0].plot(v.epoch, v["score@best"], "o-", label=e, ms=3); ax[1].plot(m.epoch, m.train_loss, label=e)
ax[0].set(xlabel="epoch", ylabel="validation score", ylim=(0.955, 0.995), title="Validation during training"); ax[0].legend(ncol=2, fontsize=8)
ax[1].set(xlabel="epoch", ylabel="train loss", yscale="log", title="Training loss"); plt.tight_layout(); plt.show()
''')
md(r"""
* **Lovász** helped on both scores; it optimises IoU directly and its gain concentrates on small edits.
* **Augmentation that changes pixels hurts** (E002), on validation *and* Kaggle: native pixel statistics are the
  evidence. Only flips and 90° rotations are used.
* **Longer training** keeps helping on Kaggle even when validation is flat: E006 → E007 (+0.0046 Kaggle);
  E016 → E017 (+0.0042 Kaggle while validation *fell* 0.0012). Validation peaks early on the training editors;
  the extra epochs improve generalisation to the test editors, which validation cannot see.
* **Larger crops** (1024 instead of 768, with 45 epochs): +0.0034 Kaggle, +0.0027 val. More context per crop helps
  decide which side of a boundary is edited.
* **JPEG-map dropout** (30% of crops see "no trace" maps; meant to fix the blind spot of section 7.2): no measurable
  effect (+0.0008 Kaggle, +0.0012 val). **All 5,000 photos** instead of 4,000: −0.0006 Kaggle, noise. Neither more
  labelled photos of the *training* editors nor the dropout closes the gap to pseudo-labels (6.4).
* **8-way TTA**: +0.0005, within noise but never worse; used for all later predictions.

### 6.4 Pseudo-labels: the second-largest lever
""")
code(r'''
compare([("pseudo-labels, round 1 (teacher E007)", "E007", "E008"),
         ("round 2: better teacher (E008) shown twice", "E008", "E010"),
         ("round 3: teacher = the same model (E011)", "E011", "E012"),
         ("remove pseudo-labels from E015", "E015", "E016"),
         ("best no-pseudo model vs E015", "E015", "E018"),
         ("E019 + its own labels (JPEG teacher)", "E019", "E020"),
         ("E020 vs E015 (different teachers)", "E015", "E020")], "Pseudo-labels")
st = {t: pd.read_csv(ANALYSIS / f"pseudo_stats_{t}.csv", dtype={"ID": str}) for t in ["e007", "e008", "e011", "e019"]}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for j, (t, d) in enumerate(st.items()):
    ax[0].hist(d.confidence, bins=40, histtype="step", lw=1.5, color=f"C{j}", label=f"teacher {t.upper()}")
    ax[0].axvline(d[d.kept == 1].confidence.min(), color=f"C{j}", ls=":", alpha=.7)
ax[0].set(xlabel="teacher confidence per test photo", ylabel="photos", yscale="log", title="Confidence of each teacher (dotted: keep cut, top 80%)")
ax[0].legend(fontsize=8)
kept = pd.DataFrame({t: d.set_index("ID").kept for t, d in st.items()})
jac = pd.DataFrame([[((kept[a] == 1) & (kept[b] == 1)).sum() / ((kept[a] == 1) | (kept[b] == 1)).sum() for b in kept] for a in kept],
                   index=kept.columns, columns=kept.columns)
im = ax[1].imshow(jac.values, cmap="Greens", vmin=.6, vmax=1)
ax[1].set_xticks(range(4), [c.upper() for c in jac.columns]); ax[1].set_yticks(range(4), [c.upper() for c in jac.index])
for i in range(4):
    for j in range(4):
        ax[1].text(j, i, f"{jac.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax[1].set_title("Overlap of the kept photos between teachers"); ax[1].grid(False); plt.tight_layout(); plt.show()
display(pd.DataFrame({t: {"kept": int(d.kept.sum()), "confidence cut": d[d.kept == 1].confidence.min(),
                          "median edit area (kept)": d[d.kept == 1].area_frac.median(), "median edit area (dropped)": d[d.kept == 0].area_frac.median()}
                      for t, d in st.items()}).T.round(4))
''')
md(r"""
* **Pseudo-labels work, and the teacher matters.** Round 1 gave +0.0062 Kaggle with validation unchanged (the gain is
  on the test editors, as intended). Round 2 with a better teacher gave another +0.0045 at equal (8-way) TTA.
* **Round 3 from the same model gave nothing** (E012 vs E011: −0.0005): E011 had already learned the test photos
  from E008's labels, and re-training on its own predictions only re-learns what it already believes (its test
  masks matched E011's with median IoU 0.998). By contrast, **E019 → E020 (+0.0071)** also used the model's own
  labels, but E019 had *never* seen a test photo: the first exposure to the test editors helps even with
  self-made labels. Later rounds need a different or better teacher to add anything.
* **Removing pseudo-labels costs 0.015 on Kaggle** (E016 vs E015) while validation does not move: the pseudo-labels
  are worth more than every training-recipe change combined, and only on the test editors' photos.
* **The kind of teacher matters, not only its score.** E020 used a teacher (E019, 0.979) *better* than E015's
  (E011, 0.973) and still scored 0.0034 lower. Section 7.2 explains why: E019 shares E020's blind spot, so the photos
  where E020 most needed correct labels are exactly the ones E019 was unsure about and dropped.
* Dropped photos (lowest confidence) have larger edits than kept ones: confidence measures how crisp a map is, and
  large, irregular edits give softer boundaries.

### 6.5 JPEG-trace maps
""")
code(r'''
compare([("JPEG-trace maps as extra inputs", "E014", "E015")], "JPEG-trace maps (only change)")
''')
md(r"""
The largest single gain of the project: **+0.0141 Kaggle, +0.0086 validation**, and the validation score jumped from
0.982 to 0.990. Unlike every other change, it helped validation and Kaggle almost equally: the evidence (was this
pixel decoded from the original JPEG?) does not depend on which editor made the edit.

### 6.6 Ensembles
""")
code(r'''
compare([("E015 + E014 (RGB model)", "E015", "ENS-a"), ("E015 + E014 + E020", "E015", "ENS-b"), ("E015 + E020", "E015", "ENS-c")],
        "Ensembles (mean of probability maps, threshold = mean of the members' thresholds)")
tp = pd.read_csv(ANALYSIS / "test_proxy_e015.csv", dtype={"ID": str})
print(f"E020 vs E015 on the 500 public test photos: mean agreement score {tp.e020.mean():.4f}; "
      f"photos where they disagree (agreement < 0.95): {(tp.e020 < .95).sum()}; "
      f"share of all disagreement in those photos: {(1 - tp.e020)[tp.e020 < .95].sum() / (1 - tp.e020).sum():.0%}")
''')
md(r"""
* **E015 + E020: +0.0036**, the only ensemble above our 0.003 rule, and our final model.
* Adding the RGB-only E014 (0.976) **hurts**: averaging with a clearly weaker model pulls good masks towards its
  mistakes. Ensembling pays when members are *similarly strong but wrong in different places*.
* E015 and E020 share the architecture and the JPEG inputs, but differ in training photos (4,000 vs 5,000), teacher
  (RGB E011 vs JPEG E019), epochs and map dropout. They agree almost everywhere (mean agreement 0.984); 18 photos
  carry half of all disagreement, and that is where averaging helps (section 7.2 shows two of them).
""")
md(r"""
### 6.7 Why the ensemble works: two teacher lineages

The two members are the ends of two separate pseudo-label chains:

```
RGB lineage :  E007 -> E008 -> E011 (RGB, 768 crops)  --labels L11-->  E015 (JPEG maps, 4,000 photos, 45 ep)
JPEG lineage:  E019 (JPEG maps, 5,000 photos, map dropout)  --labels L19-->  E020 (same recipe, 60 ep)
```

Each teacher keeps the 80% of test photos it is most confident on (section 3.6), so each student learns the test
editors from a different subset with different label errors. Below, every public test photo is grouped by which
teacher kept it, and the three submitted masks (E015, E020, ensemble) are compared with each other. There are no test
labels, so this measures *where the members differ and whom the ensemble follows*, not who is right.
""")
code(r'''
def submitted(repo_name, zip_name):
    path = find(HERE.parent / "submissions" / repo_name, REPORT_DATA / zip_name)
    return pd.read_csv(path, dtype=str).fillna("").set_index("ID").Predicted

s15 = submitted("2026-11-28_omer_e015_convnext_l_1024_jpeg_f0_tta8.csv", "e015_tta8.csv")
s20 = submitted("2026-12-01_omer_e020_final_b_convnext_l_1024_jpeg_auxdrop_pseudo_all_tta8.csv", "e020_tta8.csv")
sen = submitted("2026-12-02_omer_ens_e015_e020_tta8.csv", "ens_e015_e020_tta8.csv")

def mask_iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u

rows = []
for r in test.itertuples():
    m15, m20, men = (rle_to_mask(s[r.ID], r.height, r.width).astype(bool) for s in (s15, s20, sen))
    rows.append({"ID": r.ID, "IoU E015-E020": mask_iou(m15, m20), "ens~E015": mask_iou(men, m15), "ens~E020": mask_iou(men, m20)})
lin = pd.DataFrame(rows).merge(tp[["ID", "in_e011", "in_e019"]], on="ID")
lin["kept by"] = np.select([lin.in_e011 & lin.in_e019, lin.in_e011, lin.in_e019],
                           ["both teachers", "E011 only (RGB)", "E019 only (JPEG)"], "neither")
lin["ensemble closer to"] = np.where(lin["ens~E015"] > lin["ens~E020"], "E015",
                                     np.where(lin["ens~E020"] > lin["ens~E015"], "E020", "tie"))
lin["large disagreement"] = lin["IoU E015-E020"] < 0.9

tab = lin.groupby("kept by").agg(photos=("ID", "size"), **{"mean IoU E015-E020": ("IoU E015-E020", "mean"),
                                 "large disagreements (IoU < 0.9)": ("large disagreement", "sum")})
display(tab.round(4))
display(pd.crosstab([lin["large disagreement"], lin["kept by"]], lin["ensemble closer to"], margins=True))
big, rest = lin[lin["large disagreement"]], lin[~lin["large disagreement"]]
print(f"large disagreements: {len(big)} photos; the ensemble follows E015 in {(big['ensemble closer to'] == 'E015').sum()}")
print(f"other {len(rest)} photos: members agree at IoU {rest['IoU E015-E020'].mean():.3f}; the ensemble is closer to "
      f"E020 in {(rest['ensemble closer to'] == 'E020').sum()} of them")
print(f"share of all ensemble-vs-E015 difference that lies in those {len(rest)} photos: "
      f"{(1 - rest['ens~E015']).sum() / (1 - lin['ens~E015']).sum():.0%}")
print("largest disagreements:")
display(big.sort_values("IoU E015-E020")[["ID", "IoU E015-E020", "ens~E015", "ens~E020", "kept by"]].round(3))
''')
md(r"""
The two lineages help in two different ways:

* **Large disagreements (12 photos) come from the RGB lineage's labels, and the ensemble keeps E015's answer.**
  9 of the 12 were kept only by the RGB teacher E011; none were kept only by E019. These are the blind-spot photos of
  section 7.2: E015 learned them from E011's labels and predicts them confidently, while E020 is unsure (probabilities
  near the threshold), so the mean stays above 0.4 and the ensemble follows E015 in 11 of the 12. An ensemble of two
  JPEG-lineage models would have had no member that knew these photos.
* **Everywhere else (488 photos) the members differ only along edit boundaries (IoU 0.990), and there the ensemble
  leans towards E020** (closer to E020 in 398 of them, and in 29 of the 34 photos kept only by E019). These photos hold
  91% of all the ensemble's changes to E015's masks. Since the ensemble copies E015 on the 12 large disagreements,
  its +0.0036 over E015 on Kaggle has to come mostly from these boundary corrections: E020 trained on 1,000 more
  labelled photos, for longer, with its own teacher's labels, and averaging it with E015 cancels part of each
  member's boundary noise.
* **The score alone shows the members are complementary:** E015 scores 0.98981, E020 0.98637 and their mean 0.99338.
  An average can only beat its better member if the weaker member is right in places where the better one is wrong.
* **Lesson for pseudo-labelling:** labels from different stages of the project (an older RGB teacher and a newer JPEG
  teacher) carry *different* errors. A single chain inherits its teacher's blind spots (E020 never trained on the
  blind-spot photos); two chains with different teachers give members that are strong in different places, which is
  what an ensemble needs. Adding a much weaker member (E014, section 6.6) did not help.

### 6.8 Compute
""")
code(r'''
c = X.dropna(subset=["GPU h"])[["change", "params (M)", "GPU h"]]
display(c.T if len(c) > 30 else c)
print(f"total {c['GPU h'].sum():.0f} GPU-hours; final pipeline (stages 1-6): "
      f"{c.loc[['E007', 'E008', 'E011', 'E015', 'E019', 'E020'], 'GPU h'].sum():.0f} GPU-hours")
''')

# =====================================================================================================
md(r"""
## 7. Failure analysis

### 7.1 On validation: which photos lose points

Per-photo scores of the validation photos (fold 0) are saved by every run. Below: the score by edit size and photo
size for a few milestones, and the distribution of the per-photo loss.
""")
code(r'''
pi = {}
for e in ["E001", "E004", "E006", "E007", "E011", "E014", "E015", "E016"]:
    d = pd.read_csv(RUNS / RUN_OF[e] / "best_val_per_image.csv", dtype={"ID": str})
    d["score"] = 0.7 * d.iou + 0.3 * d.recall
    pi[e] = d.merge(train[["ID", "area_frac", "mp"]], on="ID")
size_bins = [0, .01, .05, .2, .5, 1.01]; size_lab = ["<1%", "1-5%", "5-20%", "20-50%", ">50%"]
mp_bins = [0, 1, 2, 4, 8, 100]; mp_lab = ["<1 MP", "1-2", "2-4", "4-8", ">8 MP"]
by_size = pd.DataFrame({e: d.groupby(pd.cut(d.area_frac, size_bins, labels=size_lab), observed=False).score.mean() for e, d in pi.items()})
by_mp = pd.DataFrame({e: d.groupby(pd.cut(d.mp, mp_bins, labels=mp_lab), observed=False).score.mean() for e, d in pi.items()})
n_size = pi["E015"].groupby(pd.cut(pi["E015"].area_frac, size_bins, labels=size_lab), observed=False).size()
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
by_size.T.plot(ax=ax[0], marker="o"); ax[0].set(title="Validation score by edit size", ylabel="mean score", xlabel="")
ax[0].legend([f"{l} (n={n})" for l, n in n_size.items()], fontsize=7)
by_mp.T.plot(ax=ax[1], marker="o"); ax[1].set(title="Validation score by photo size", xlabel=""); ax[1].legend(fontsize=7)
for e in ["E001", "E011", "E015"]:
    s = np.sort(1 - pi[e].score)[::-1]; ax[2].plot(np.arange(1, len(s) + 1), np.cumsum(s) / s.sum(), label=e)
ax[2].set(xscale="log", xlabel="worst N photos", ylabel="share of total loss", title="Loss is concentrated in few photos"); ax[2].legend()
plt.tight_layout(); plt.show()
display(by_size.round(4).style.background_gradient(axis=1, cmap="RdYlGn").format("{:.4f}"))
for e in ["E001", "E015"]:
    l = np.sort(1 - pi[e].score)[::-1]
    print(f"{e}: the worst 20 photos (2%) carry {l[:20].sum() / l.sum():.0%} of the loss; photos below 0.9: {(pi[e].score < .9).sum()}")
''')
md(r"""
* **Small edits were the main source of error** at the start: E001 scored 0.915 on edits under 1% of the photo
  and 0.995 on edits over 50%. U-Net, Lovász, larger encoders and JPEG maps raised the small-edit row the most;
  with E015 the gap narrowed from 0.08 to 0.014.
* **Loss is concentrated**: for E015 the worst 2% of validation photos carry over a quarter of the loss, and only
  2 photos score below 0.9 (E001: 71).
* Photo size has little effect once tiling is at native resolution.

The worst validation photos of the final ensemble member E015, predicted live from `model.pth`:
""")
code(r'''
state = torch.load(MODEL_PTH, map_location="cpu", weights_only=True)
MCFG = {"encoder": "tu-convnext_large.fb_in22k_ft_in1k", "extra_in": 2}
m15 = load_member(state["e015"], MCFG)


def predict_photo(models, img_rgb, tta=8):
    x = normalize(np.concatenate([img_rgb, aux_maps(img_rgb)], -1))[None].to(DEVICE)
    return [predict_prob(m, x, tta=tta).cpu().numpy() for m in models]


worst = pi["E015"].sort_values("score").head(4)
fig, axes = plt.subplots(len(worst), 5, figsize=(18, 3.4 * len(worst)))
for row_ax, r in zip(axes, worst.itertuples()):
    t = train_idx.loc[r.ID]
    img = load_image(DATA_DIR / "train/images" / f"{r.ID}.webp")
    gt = rle_to_mask(t.annotation, t.height, t.width)
    (p,) = predict_photo([m15], img)
    pred = binarize(p, 0.4)
    a = aux_maps(img)
    s = 0.7 * image_score(pred, gt)[0] + 0.3 * image_score(pred, gt)[1]
    for ax, im, title in zip(row_ax, [thumb(img), thumb(gt * 255), thumb((p * 255).astype(np.uint8)), thumb(a[..., 1]), thumb(a[..., 0])],
                             [f"{r.ID} ({t.width}x{t.height})", f"true edit {t.area_frac:.2%}", f"E015 probability (score {s:.3f})",
                              "colour table", "lattice"]):
        ax.imshow(im, cmap=None if im.ndim == 3 else ("gray" if "edit" in title or "prob" in title else "RdYlGn"), vmin=0, vmax=255)
        ax.set_title(title, fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
''')
md(r"""
**Two kinds of failure.** The two worst photos are **complete misses** (score ≈ 0) on small photos (under 0.6 MP,
no JPEG lattice), even though the colour table marks the edit clearly: the network does not simply copy the map,
and here it overruled it. The other rows are **near-misses on tiny edits** (0.01% and 0.8% of the photo), where a
few boundary pixels cost several points of IoU. Note also how the colour table is *speckled* inside the edits:
about 30% of regenerated pixels have JPEG-reachable colours.

### 7.2 On the test editors: the JPEG blind spot, and why E020 alone lost

There are no test labels, but E015 (0.9898 on Kaggle) is accurate enough to serve as a **proxy ground truth** to
locate *where* other models differ from it. (We checked the proxy: E017 scored 0.9796 against E015's masks and
0.97900 on Kaggle.) Per-photo agreement with E015 on the 500 public test photos:
""")
code(r'''
cols = {"e011": ("E011", "RGB"), "e014": ("E014", "RGB"), "e018": ("E018", "JPEG"), "e019": ("E019", "JPEG"), "e020": ("E020", "JPEG")}
kag = {"e011": 0.97287, "e014": 0.97574, "e018": 0.97982, "e019": 0.97927, "e020": 0.98637}
display(pd.DataFrame({"inputs": [cols[c][1] for c in cols], "proxy score vs E015 masks": [tp[c].mean() for c in cols],
                      "Kaggle": [kag[c] for c in cols]}, index=[cols[c][0] for c in cols]).round(4))
bad = tp[tp.e020 < 0.9].sort_values("e020")
print(f"E020 loses {(1 - tp.e020)[tp.e020 < .9].sum() / (1 - tp.e020).sum():.0%} of its proxy loss on {len(bad)} photos; "
      f"{(bad.e020_frac < bad.gt_frac * .9).sum()} of them are under-segmented")
display(pd.DataFrame({"E020 (student, JPEG)": bad.e020.mean(), "E019 (its teacher, JPEG)": bad.e019.mean(), "E018 (JPEG)": bad.e018.mean(),
                      "E011 (E015's teacher, RGB)": bad.e011.mean(), "E014 (RGB)": bad.e014.mean(),
                      "kept by E019 as pseudo-label": bad.in_e019.mean(), "kept by E011 as pseudo-label": bad.in_e011.mean()},
                     index=[f"mean over E020's {len(bad)} worst photos"]).T.round(3))
''')
md(r"""
**Reading the table.** On the photos where E020 fails, *every* JPEG model fails (E018, E019, E020 ≈ 0.6-0.7), and
both RGB-only models are right (E011, E014 ≈ 0.85). Almost all failures are **under-segmentation**: the part of the
edit that is missed looks untouched in the colour-table map, so the JPEG models confidently call it original.

**Why E015 does not have this problem:** its teacher was the RGB model E011, which was confident on these photos,
so they entered E015's training set **with correct labels** and E015 learned them. E020's teacher (E019) was a JPEG
model with the same blind spot: it was unsure on exactly these photos, so they were **dropped** by the confidence
filter (0% kept) and E020 never saw them. A teacher's *errors being different from the student's* mattered more
than the teacher's overall score.

Two of these photos, predicted live by both members and the ensemble. The colour table is red **only along the
outline** of the edit: the regenerated interior happens to have JPEG-reachable colours. E020 predicts exactly that
outline ring; E015, which learned these photos from its RGB teacher's labels, fills the whole object, and the
ensemble follows it:
""")
code(r'''
m20 = load_member(state["e020"], MCFG)
show = bad.ID.head(2).tolist()
fig, axes = plt.subplots(len(show), 5, figsize=(18, 3.6 * len(show)))
for row_ax, i in zip(axes, show):
    img = load_image(DATA_DIR / "test/images" / f"{i}.webp")
    p15, p20 = predict_photo([m15, m20], img)
    a = aux_maps(img)
    for ax, im, title in zip(row_ax, [thumb(img), thumb(a[..., 1]), thumb((p15 * 255).astype(np.uint8)), thumb((p20 * 255).astype(np.uint8)),
                                      thumb((binarize((p15 + p20) / 2, 0.4) * 255).astype(np.uint8))],
                             [f"test {i}", "colour table (red = impossible)", f"E015 ({binarize(p15, .4).mean():.1%} edited)",
                              f"E020 ({binarize(p20, .4).mean():.1%} edited)", "ensemble mask"]):
        ax.imshow(im, cmap=None if im.ndim == 3 else ("RdYlGn" if "colour" in title else "gray"), vmin=0, vmax=255)
        ax.set_title(title, fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
''')

# =====================================================================================================
md(r"""
## 8. Validation vs Kaggle: how we chose models

The fold-0 validation set has 1,000 photos but only the training editors; Kaggle has 500 photos of the two test
editors (the hidden test set has 500 *other* photos of the same two editors, 250 each). Neither is sufficient alone:
""")
code(r'''
v = X.dropna(subset=["val"]).copy()
v["pseudo"] = v.index.isin(["E008", "E010", "E011", "E012", "E013", "E014", "E015"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for flag, col, lab in [(False, "C0", "no pseudo-labels"), (True, "C3", "with pseudo-labels")]:
    d = v[v.pseudo == flag]; ax[0].scatter(d.val, d.Kaggle, c=col, label=lab)
    for e, r in d.iterrows():
        ax[0].annotate(e, (r.val, r.Kaggle), fontsize=7, xytext=(3, 2), textcoords="offset points")
lim = [0.945, 0.995]; ax[0].plot(lim, lim, "k:", alpha=.4, label="Kaggle = validation")
ax[0].set(xlabel="validation (fold 0)", ylabel="Kaggle public", title="Each experiment"); ax[0].legend(fontsize=8)
ax[1].bar(v.index, v.val - v.Kaggle, color=np.where(v.pseudo, "C3", "C0"))
ax[1].set(ylabel="validation - Kaggle", title="Gap to the test editors"); ax[1].tick_params(axis="x", rotation=60)
plt.tight_layout(); plt.show()
r = np.corrcoef(v.val, v.Kaggle)[0, 1]
print(f"correlation over {len(v)} runs: {r:.2f}. Mean gap without pseudo-labels {(v.val - v.Kaggle)[~v.pseudo].mean():.4f}, "
      f"with {(v.val - v.Kaggle)[v.pseudo].mean():.4f}")
''')
md(r"""
* Validation and Kaggle move in the same direction for architecture changes, but **validation underestimates every
  generalisation gain** (capacity, longer training, pseudo-labels): those help on the test editors, which validation
  does not contain.
* **Pseudo-labels shrink the gap** (from 0.016 for E016 to 0.0004 for E015). Part of that is real (the model learned
  the test editors) and part is optimism: the model trained on those same 500 photos. **The hidden-test score will
  likely be somewhat lower than 0.99338.** The hidden photos come from the same two editors, so the gains carry over,
  but the members have not seen those exact photos.
* Hence our rule: Kaggle decides when the difference is ≥ 0.003 (larger than the noise of 500 photos); otherwise
  validation decides. Ensembles were judged on Kaggle only (E020 has no validation fold).

## 9. Final model

`model.pth` holds the two members' weights as a plain dictionary of tensors (`{"e015": …, "e020": …}`, fp16 except
values beyond the fp16 range), loadable with `weights_only=True`. `test.ipynb` builds the networks without any
download and runs exactly the inference of section 3.4 on each, averages the probability maps and thresholds at 0.4.
Below: the same computation here on 10 public test photos, compared with the CSV we submitted (0.99338).
""")
code(r'''
print({k: f"{len(v)} tensors, {sum(t.numel() for t in v.values()) / 1e6:.1f}M values" for k, v in state.items()})
sub_csv = find(HERE.parent / "submissions/2026-12-02_omer_ens_e015_e020_tta8.csv", HERE / "report_data/ens_e015_e020_tta8.csv")
ids = test.ID[:10].tolist()
rows = []
for i in ids:
    img = load_image(DATA_DIR / "test/images" / f"{i}.webp")
    p15, p20 = predict_photo([m15, m20], img)
    rows.append((i, binarize((p15 + p20) / 2, 0.4), img.shape[:2]))
if sub_csv.exists():
    ours = pd.read_csv(sub_csv, dtype=str).fillna("").set_index("ID").Predicted
    agree = [0.7 * image_score(m, rle_to_mask(ours[i], *hw))[0] + 0.3 * image_score(m, rle_to_mask(ours[i], *hw))[1] for i, m, hw in rows]
    print(f"agreement with our submitted CSV on {len(ids)} photos: mean {np.mean(agree):.5f}, min {np.min(agree):.5f}")
    print("(the submitted CSV was built from 8-bit saved probability maps, so a few boundary pixels can differ)")
else:
    print("submitted CSV not found next to the notebook; skipped the comparison")
''')

# =====================================================================================================
md(r"""
## 10. Conclusions

**What worked, in order of impact on Kaggle:**
1. **JPEG-trace input maps** (+0.014): editor-independent evidence of whether a pixel was decoded from the original
   JPEG. Simple to compute, given to the network as two extra channels.
2. **Pseudo-labels of the test photos** (+0.006, +0.005 per round; removing them costs 0.015): the only way we found to
   learn the test editors without their labels. The teacher must be good *and* make different mistakes from the student.
3. **Encoder capacity** (MiT-B3 → B5 → ConvNeXt-L: +0.008, +0.007): larger pretrained encoders generalise to new editors.
4. **Ensembling two strong members from different teacher lineages** (+0.0036; why it works: section 6.7).
5. Smaller, consistent gains: U-Net decoder, Lovász loss, longer training, 1024 crops, 8-way TTA.

**What did not work:** pixel-changing augmentation (zoom, colour jitter), removing small regions, an SRM high-pass stem,
re-labelling with the same model, JPEG-map dropout, adding the 1,000 validation photos to training, and ensembling with
a weaker RGB model.

**Lessons.** (1) Diagnose before tuning: the first week's analysis (6.1) showed the gap was about editors, which pointed
to capacity, pseudo-labels and editor-independent evidence. (2) Validation on the training editors underestimates
generalisation gains, so a public test score was necessary, but with a noise rule. (3) Look at *which* photos fail:
the blind spot of section 7.2 explained a result (E020) that the aggregate scores could not.

**Limitations.** Our public score is optimistic, since the members trained on pseudo-labels of those photos; the hidden
score should be lower but follow the same ranking. The JPEG maps assume the source photos were JPEGs: on photos never
JPEG-compressed, or recompressed after editing, they carry no information and the model falls back on RGB (E016-E018
show what that costs). Retraining reproduces the method but not bit-identical weights (GPU non-determinism, and each
teacher's small differences propagate down the chain); `model.pth` is the exact submitted model.
""")

# =====================================================================================================
md(r"""
## 11. Extra: a personal test on our own photos

Does the model work outside the competition data? Each of us took one of our own phone photos (a camera JPEG) and
asked an AI editor for **one small local edit**. Two editors are the competition's (Grok, Step1X); two are editors
the model has never seen (Seedream, Nano Banana).

| Photo | Editor | Requested edit |
|---|---|---|
| Ashar | Seedream 5.0 | remove the tree trunk and branches |
| Mahad | Grok Imagine 2.0 | remove the beanie |
| Mahin | Step1X-Edit | remove the glasses |
| Omer | Nano Banana 2.1 | remove the plant on the left |

All four editors **regenerate the whole photo** at a lower resolution, and Grok and Step1X only download as JPEG. That
is not the competition format, where only the edited region is new and every other pixel is the original. So we
tested three versions of each edit:

1. **As downloaded**: the editor's file, unchanged.
2. **Composite, lossless** (the competition format): the download is aligned to the original (SIFT features and a
   RANSAC homography), the two are compared after a colour match, and the region that differs is pasted from the
   download into the original, saved as PNG. The differing region is the **true edit mask** we score against.
   It contains every change the editor made, including ones we did not ask for (Grok also redrew the horizon and the
   bush, Nano Banana the grass around the plant). Script: `report_data/personal_test/prepare_composites.py`.
3. **Composite, JPEG q90**: the same composite re-saved as a JPEG, as any phone, chat app or website would do.

The unedited originals are also predicted, to check for false alarms. Everything below is predicted live from
`model.pth` (both members, 8-way TTA, threshold 0.4), exactly as in `test.ipynb`.
""")
code(r'''
PT = REPORT_DATA / "personal_test"
photos = json.load(open(PT / "photos.json"))
AUX_FILES = {"original.jpeg", "composite.png", "composite_q90.jpg", "gt_mask.png", "gt_mask_editframe.png"}
edited_file = {p: next(f for f in (PT / p).iterdir() if f.name not in AUX_FILES) for p in photos}

def outline(ax, mask, shape, color="yellow"):
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(shape[1::-1], Image.NEAREST)) > 127
    ax.contour(m, levels=[0.5], colors=color, linewidths=1.2)

fig, axes = plt.subplots(len(photos), 3, figsize=(12, 4.6 * len(photos)))
for row, p in zip(axes, photos):
    gt = load_image(PT / p / "gt_mask.png")[..., 0] > 127
    comp = thumb(load_image(PT / p / "composite.png"), 420)
    row[0].imshow(thumb(load_image(PT / p / "original.jpeg"), 420)); row[0].set_title(f"{p.capitalize()}: original")
    row[1].imshow(thumb(load_image(edited_file[p]), 420)); row[1].set_title(f"{photos[p]['editor']}: \"{photos[p]['edit']}\"", fontsize=9)
    row[2].imshow(comp); outline(row[2], gt, comp.shape); row[2].set_title(f"composite; yellow = true edit ({gt.mean():.1%})")
    for a in row: a.axis("off")
plt.tight_layout(); plt.show()
''')
code(r'''
VARIANTS = [("original (unedited)", "original.jpeg", None), ("as downloaded", None, "gt_mask_editframe.png"),
            ("composite, lossless PNG", "composite.png", "gt_mask.png"), ("composite, JPEG q90", "composite_q90.jpg", "gt_mask.png")]
pt_rows, pt_pred = [], {}
for p in photos:
    for name, fname, gt_name in VARIANTS:
        img = load_image(edited_file[p] if fname is None else PT / p / fname)
        p15, p20 = predict_photo([m15, m20], img)
        prob = (p15 + p20) / 2
        pred = binarize(prob, 0.4)
        pt_pred[p, name] = (img, pred)
        r = {"photo": p, "editor": photos[p]["editor"], "version": name, "marked": pred.mean(), "max prob": prob.max()}
        if gt_name:
            gt = load_image(PT / p / gt_name)[..., 0] > 127
            iou, rec = image_score(pred, gt)
            r.update({"IoU": iou, "recall": rec, "score": 0.7 * iou + 0.3 * rec})
        pt_rows.append(r)
pt = pd.DataFrame(pt_rows)
display(pt.pivot(index=["photo", "editor"], columns="version", values="score")[[v for v, _, g in VARIANTS if g]].round(3))
display(pt.pivot(index=["photo", "editor"], columns="version", values="marked")[[v for v, _, _ in VARIANTS]]
          .map(lambda v: f"{v:.2%}").rename_axis(columns="share of the photo marked as edited"))

fig, axes = plt.subplots(len(photos), 4, figsize=(16, 4.6 * len(photos)))
for row, p in zip(axes, photos):
    for a, (name, _, gt_name) in zip(row, [VARIANTS[2], VARIANTS[3], VARIANTS[1], VARIANTS[0]]):
        img, pred = pt_pred[p, name]
        t = overlay(img, pred, size=420); a.imshow(t)
        if gt_name:
            outline(a, load_image(PT / p / gt_name)[..., 0] > 127, t.shape)
        r = pt[(pt.photo == p) & (pt.version == name)].iloc[0]
        a.set_title(f"{p.capitalize()}: {name}\n" + (f"score {r.score:.3f}" if gt_name else f"{r.marked:.2%} marked"), fontsize=10)
        a.axis("off")
plt.suptitle("Red: predicted edit; yellow: true edit", y=1.0); plt.tight_layout(); plt.show()
''')
md(r"""
**What the personal test shows:**

* **In the competition format the model works on our own photos and on unseen editors.** On the lossless composites
  it scores 0.85-0.94 and finds the whole edited region (recall about 1.0) for all four editors, including the two it
  never saw and the extra regions Grok and Nano Banana changed without being asked. Mahin's score is the lowest only
  because glasses are thin, so the slightly wider predicted outline costs IoU.
* **No false alarms**: on the four unedited originals the highest probability anywhere is below 0.0001 (the few marked
  pixels come from the never-empty rule).
* **Re-saving as JPEG removes most of what the model sees** (scores 0.00-0.18 at quality 90). After a JPEG save every
  pixel is a colour a JPEG decoder can produce, so the colour-table map reports the whole photo as untouched, and the
  edit has to be found from the RGB content alone, which our model does poorly on these editors. This is the
  limitation stated in section 10, measured.
* **The downloads as they are fall outside the task.** Grok's and Step1X's JPEG downloads are marked as unedited for
  the same reason. Seedream's PNG, where every pixel is regenerated, is marked as edited **everywhere**, which is
  correct, since none of its pixels come from the original photo. Nano Banana's PNG only contains JPEG-reachable
  colours (the editor most likely JPEG-compresses internally), and the model is unsure (probabilities near 0.5).
* **In short:** the model localises AI edits pasted into an otherwise original photo, the task it was built for, very
  well, even from editors outside the competition. It is not a general detector for photos that were regenerated
  completely or re-compressed after editing: those need evidence that survives JPEG compression, which our
  JPEG-trace maps by design do not provide.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path("report/report.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {out}: {len(cells)} cells ({sum(c['cell_type'] == 'code' for c in cells)} code)")
