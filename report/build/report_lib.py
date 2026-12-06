"""Code cells of report.ipynb that define the method (the library). Imported by make_report_nb.py."""

SETUP = r'''
# ---------------------------------------------------------------- setup
import copy, csv, json, math, os, random, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from IPython.display import display, Markdown

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="IProgress not found")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 120)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})

# RUN_FULL = False: every training stage runs a real but tiny "smoke" version (2 epochs, 16 photos) so the code
# is executed end to end in minutes; results come from the logs of our full runs (folder runs/).
# RUN_FULL = True: the full configurations (about 56 GPU-hours on one NVIDIA A40; rerun a cell to resume).
RUN_FULL = False


def find(*candidates):
    """First existing path: the notebook works both from the ZIP layout and from our git repository."""
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return Path(candidates[0])


HERE = Path.cwd()
DATA_DIR = find(HERE / "data/student_package_webp", HERE.parent / "data/student_package_webp")
REPORT_DATA = find(HERE / "report_data")           # our logs: runs/ and analysis/
RUNS, ANALYSIS = REPORT_DATA / "runs", REPORT_DATA / "analysis"
FOLDS_CSV = find(REPORT_DATA / "folds_v1.csv", HERE.parent / "evaluation/folds_v1.csv")
PSEUDO_DIR = find(HERE / "pseudo_labels", HERE.parent / "final/pseudo_labels")   # our shipped labels
MODEL_PTH = find(HERE / "model.pth", HERE.parent / "final/model.pth")            # the final ensemble
AUX_CACHE = find(HERE.parent / "attempts/segformer-unet/outputs/aux_jpeg", HERE / "work/aux_jpeg")
WORK = HERE / "work"                                                    # smoke/full training outputs
WORK.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.bfloat16 if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported() else None
for name, p in [("data", DATA_DIR), ("our logs", RUNS), ("folds", FOLDS_CSV), ("pseudo-labels", PSEUDO_DIR),
                ("model.pth", MODEL_PTH)]:
    print(f"{name:14s} {'ok ' if p.exists() else 'MISSING'} {p}")
print(f"device {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'}), "
      f"torch {torch.__version__}, RUN_FULL={RUN_FULL}")
'''

RLE_METRIC = r'''
# ---------------------------------------------------------------- RLE and the competition metric
def mask_to_rle(mask):
    """Competition encoding (TA template, verbatim): column-major, 1-based, 'start length' pairs."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Predicted mask must be 2D and contain only 0/1")
    pixels = mask.astype(np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(v) for pair in zip(starts, lengths) for v in pair)


def rle_to_mask(rle, height, width):
    n = int(height) * int(width)
    if not isinstance(rle, str) or not rle.strip():
        return np.zeros((int(height), int(width)), dtype=np.uint8)
    v = np.asarray(rle.split(), dtype=np.int64)
    starts, ends = v[0::2] - 1, v[0::2] - 1 + v[1::2]
    delta = np.zeros(n + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, ends, -1)
    return (np.cumsum(delta[:-1]) > 0).astype(np.uint8).reshape((int(height), int(width)), order="F")


def rle_area(rle):
    return int(np.asarray(rle.split(), dtype=np.int64)[1::2].sum()) if isinstance(rle, str) and rle.strip() else 0


def image_score(pred, gt):
    """(IoU, recall) of one image. Both empty -> (1, 1); exactly one empty -> (0, 0)."""
    p, g = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    if not p.any() and not g.any():
        return 1.0, 1.0
    if not p.any() or not g.any():
        return 0.0, 0.0
    tp = (p & g).sum()
    return float(tp / (p | g).sum()), float(tp / g.sum())


def competition_score(ious, recalls):
    return 0.7 * float(np.mean(ious)) + 0.3 * float(np.mean(recalls))


def binarize(prob, threshold):
    """Threshold, never empty: every image in this competition contains an edit and an empty mask scores 0,
    so if nothing passes the threshold the pixels above half the image's maximum probability are kept."""
    mask = prob >= threshold
    if not mask.any():
        mask = prob >= prob.max() * 0.5
    return mask


assert mask_to_rle(np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.uint8)) == "5 1 7 1 9 2"
m = (np.random.default_rng(0).random((37, 53)) > 0.6).astype(np.uint8)
assert (rle_to_mask(mask_to_rle(m), 37, 53) == m).all()
print("RLE round trip ok; example: a mask covering the right half of a 4x4 image ->", mask_to_rle(np.tile([0, 0, 1, 1], (4, 1))))
print("score of a prediction that finds half of the edit and nothing else:",
      round(0.7 * 0.5 + 0.3 * 0.5, 3), "| twice the edit's area (all of it):", round(0.7 * 0.5 + 0.3 * 1.0, 3))
'''

FOLDS = r'''
# ---------------------------------------------------------------- folds
from sklearn.model_selection import StratifiedKFold


def make_folds(train_df, n_splits=5, seed=4487, n_bins=10):
    """Stratify by edited-area fraction so every fold has the same mix of small and large edits."""
    df = train_df[["ID", "annotation", "height", "width"]].copy()
    frac = df["annotation"].map(rle_area) / (df["height"].astype(int) * df["width"].astype(int))
    bins = pd.qcut(frac, q=n_bins, labels=False, duplicates="drop")
    df["fold"] = -1
    for k, (_, idx) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, bins)):
        df.loc[df.index[idx], "fold"] = k
    df["area_frac"] = frac.round(6)
    return df[["ID", "fold", "area_frac"]]


folds = make_folds(train)
shipped = pd.read_csv(FOLDS_CSV, dtype={"ID": str})
same = folds.merge(shipped, on="ID", suffixes=("", "_shipped"))
print(f"recomputed folds identical to the file all our runs used: {(same.fold == same.fold_shipped).all()}")
display(folds.groupby("fold").area_frac.agg(images="count", mean_edit_area="mean", median_edit_area="median").round(4))
'''

DATA = r'''
# ---------------------------------------------------------------- data pipeline
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
AUX_NEUTRAL = (128, 255)   # uint8 values of the JPEG maps meaning "no trace found": lattice 0.5, colour table 1.0


def load_aux(aux_dir, image_id):
    """Cached JPEG-trace maps (section 4): (H, W, 2) uint8."""
    with Image.open(Path(aux_dir) / f"{image_id}.png") as im:
        return np.asarray(im.convert("LA"))


def normalize(img):
    """(H, W, 3[+k]) uint8 -> (3[+k], H, W) float32: RGB ImageNet-normalised, extra maps scaled to [-1, 1]."""
    x = img.astype(np.float32) / 255.0
    x[..., :3] = (x[..., :3] - MEAN) / STD
    if x.shape[-1] > 3:
        x[..., 3:] = x[..., 3:] * 2 - 1
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def _pad_to(img, mask, size):
    h, w = mask.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
    return img, mask


class TrainCrops(Dataset):
    """One random native-resolution crop per image per epoch (images are never resized: resizing blurs the
    pixel-level traces an edit leaves). 70% of crops are centred, with jitter, on a random edited pixel.
    Augmentation: flips and 90-degree rotations only. aux_dropout (E018): with probability p the JPEG maps
    of the crop are replaced by their 'nothing found' values, label unchanged."""

    def __init__(self, df, image_dir, crop_size=768, pos_crop_prob=0.7, augment=True, aux_dir=None, aux_dropout=0.0):
        self.df, self.image_dir = df.reset_index(drop=True), Path(image_dir)
        self.crop, self.pos_p, self.augment = crop_size, pos_crop_prob, augment
        self.aux_dir, self.aux_dropout = aux_dir, aux_dropout

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        rng = np.random.default_rng()
        image_dir = Path(row["image_dir"]) if isinstance(row.get("image_dir"), str) else self.image_dir
        img = load_image(image_dir / f"{row.ID}.webp")
        if self.aux_dir:   # the maps ride along with the image through every crop, flip and rotation
            img = np.concatenate([img, load_aux(self.aux_dir, row.ID)], axis=-1)
        mask = rle_to_mask(row.annotation, row.height, row.width)
        c = self.crop
        img, mask = _pad_to(img, mask, c)
        h, w = mask.shape
        if rng.random() < self.pos_p and mask.any():
            ys, xs = np.nonzero(mask)
            k = rng.integers(len(ys))
            y0 = int(np.clip(ys[k] + rng.integers(-c // 4, c // 4 + 1) - c // 2, 0, h - c))
            x0 = int(np.clip(xs[k] + rng.integers(-c // 4, c // 4 + 1) - c // 2, 0, w - c))
        else:
            y0, x0 = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
        img, mask = img[y0:y0 + c, x0:x0 + c], mask[y0:y0 + c, x0:x0 + c]
        if self.augment and self.aux_dir and self.aux_dropout and rng.random() < self.aux_dropout:
            img = img.copy()
            img[..., 3], img[..., 4] = AUX_NEUTRAL
        if self.augment:
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = int(rng.integers(4))
            if k:
                img, mask = np.rot90(img, k), np.rot90(mask, k)
        return normalize(img), torch.from_numpy(np.ascontiguousarray(mask)).float()[None]


class FullImages(Dataset):
    """Full-resolution images for validation and prediction (batch size 1)."""

    def __init__(self, df, image_dir, aux_dir=None, with_masks=True):
        self.df, self.image_dir, self.aux_dir, self.with_masks = df.reset_index(drop=True), Path(image_dir), aux_dir, with_masks

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(self.image_dir / f"{row.ID}.webp")
        if self.aux_dir:
            img = np.concatenate([img, load_aux(self.aux_dir, row.ID)], axis=-1)
        m = torch.from_numpy(rle_to_mask(row.annotation, row.height, row.width)) if self.with_masks else torch.zeros(0)
        return normalize(img), m, row.ID


ds = TrainCrops(train[train.ID.isin(folds[folds.fold != 0].ID)].head(4), DATA_DIR / "train/images", crop_size=768)
x, y = ds[0]
print("one training crop:", tuple(x.shape), x.dtype, "| mask", tuple(y.shape), f"| edited pixels {y.mean():.1%}")
'''

MODEL = r'''
# ---------------------------------------------------------------- model
import segmentation_models_pytorch as smp


class ExtraInputStem(nn.Module):
    """The encoder's first convolution for 3 + n_extra input channels: conv(rgb) + conv_extra(extra maps).
    conv_extra starts at zero, so at step 0 the network is exactly the ImageNet-pretrained RGB one and
    learns how much to use the extra maps (E015)."""

    def __init__(self, conv, n_extra):
        super().__init__()
        self.conv = conv
        self.extra_weight = nn.Parameter(torch.zeros(conv.out_channels, n_extra, *conv.kernel_size))

    def forward(self, x):
        return self.conv(x[:, :3]) + F.conv2d(x[:, 3:], self.extra_weight, stride=self.conv.stride,
                                              padding=self.conv.padding, dilation=self.conv.dilation)


def build_model(mcfg, pretrained=True):
    """U-Net decoder (skip connections, full-resolution output) on a pretrained encoder:
    'mit_b5' (SegFormer's Mix Transformer, E006-E010) or 'tu-convnext_large.fb_in22k_ft_in1k' (E011-E020)."""
    net = smp.Unet(encoder_name=mcfg["encoder"], encoder_weights="imagenet" if pretrained else None, classes=1)
    if mcfg.get("extra_in"):
        for name, mod in net.encoder.named_modules():
            if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
                parent = net.encoder
                *path, last = name.split(".")
                for p in path:
                    parent = getattr(parent, p)
                setattr(parent, last, ExtraInputStem(mod, int(mcfg["extra_in"])))
                break
    return net


for enc in ["mit_b5", "tu-convnext_large.fb_in22k_ft_in1k"]:
    n = sum(p.numel() for p in build_model({"encoder": enc, "extra_in": 2}, pretrained=False).parameters())
    print(f"U-Net + {enc:38s} {n / 1e6:6.1f} M parameters")
'''

LOSS = r'''
# ---------------------------------------------------------------- loss: BCE + Dice + Lovasz hinge
def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_hinge(logits, target):
    """Lovasz hinge (Berman et al. 2018): a convex surrogate of 1 - IoU, computed per image."""
    losses = []
    for lg, t in zip(logits.float().flatten(1), target.float().flatten(1)):
        errors = 1.0 - lg * (2.0 * t - 1.0)
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(F.relu(errors_sorted), _lovasz_grad(t[perm])))
    return torch.stack(losses).mean()


def seg_loss(logits, target, eps=1.0):
    """BCE (pixel-wise) + Dice (per image, like the metric) + Lovasz (IoU surrogate, E004)."""
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p, t = torch.sigmoid(logits).flatten(1), target.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)
    return bce + dice.mean() + lovasz_hinge(logits, target)


t = torch.zeros(1, 1, 8, 8); t[..., 2:6, 2:6] = 1
print(f"loss of a perfect confident prediction {seg_loss((t * 2 - 1) * 8, t):.4f}, of an all-zero logit map {seg_loss(torch.zeros_like(t), t):.4f}")
'''

INFER = r'''
# ---------------------------------------------------------------- full-resolution inference
def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    return list(range(0, length - tile, stride)) + [length - tile]


def _gaussian_window(tile, device, sigma_frac=0.25):
    ax = torch.arange(tile, device=device, dtype=torch.float32) - (tile - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * (sigma_frac * tile) ** 2))
    return ((g[:, None] * g[None, :]) / g.max() ** 2).clamp_min(1e-3)


@torch.no_grad()
def predict_prob(model, x, tile=1024, overlap=0.25, batch_size=4, tta=8, amp_dtype=AMP):
    """x: (1, C, H, W) on the device -> (H, W) probabilities. Overlapping tiles blended with a Gaussian weight,
    each tile averaged over tta in {1, 2, 8} flip/rotation views (8 = the dihedral group, E009)."""
    _, _, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if ph < h and pw < w else "replicate")
    H, W = x.shape[-2:]
    stride = max(1, int(tile * (1 - overlap)))
    coords = [(y, xx) for y in _starts(H, tile, stride) for xx in _starts(W, tile, stride)]
    weight = _gaussian_window(tile, x.device)
    acc, norm = torch.zeros((H, W), device=x.device), torch.zeros((H, W), device=x.device)
    views = [(k, f) for k in range(4) for f in (False, True)] if tta == 8 else [(0, False), (0, True)][:tta]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        tiles = torch.cat([x[:, :, y:y + tile, xx:xx + tile] for y, xx in chunk])
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = 0
            for k, f in views:
                out = torch.rot90(model(torch.rot90(tiles.flip(-1) if f else tiles, k, dims=(-2, -1))).float(), -k, dims=(-2, -1))
                logits = logits + (out.flip(-1) if f else out)
        for p, (y, xx) in zip(torch.sigmoid(logits[:, 0] / len(views)), chunk):
            acc[y:y + tile, xx:xx + tile] += p * weight
            norm[y:y + tile, xx:xx + tile] += weight
    return (acc / norm)[:h, :w]


print("tiles for a 4000x3000 photo at 1024 px, 25% overlap:",
      len(_starts(3000, 1024, 768)) * len(_starts(4000, 1024, 768)), "tiles x 8 views")
'''

JPEG = r'''
# ---------------------------------------------------------------- JPEG-trace maps (E015)
from scipy.fft import dctn
from multiprocessing import Pool

_YCBCR = None


def build_ycbcr_table():
    """True where RGB = (r<<16)|(g<<8)|b is producible by libjpeg-turbo's integer YCbCr->RGB conversion."""
    fix = lambda v: int(v * 65536 + 0.5)  # noqa: E731
    half, x = 1 << 15, np.arange(256, dtype=np.int64) - 128
    cr_r, cb_b = (fix(1.40200) * x + half) >> 16, (fix(1.77200) * x + half) >> 16
    cr_g, cb_g = -fix(0.71414) * x, -fix(0.34414) * x + half
    table = np.zeros(1 << 24, dtype=bool)
    cb, cr = (a.ravel() for a in np.meshgrid(np.arange(256), np.arange(256), indexing="ij"))
    g_off = (cb_g[cb] + cr_g[cr]) >> 16
    for yy in range(256):
        r, g, b = (np.clip(yy + cr_r[cr], 0, 255), np.clip(yy + g_off, 0, 255), np.clip(yy + cb_b[cb], 0, 255))
        table[(r << 16) | (g << 8) | b] = True
    return table


def colour_table_map(img):
    """1 where the pixel's exact RGB value can come out of a JPEG decoder, 0 where it cannot."""
    global _YCBCR
    if _YCBCR is None:
        _YCBCR = build_ycbcr_table()
    i = img.astype(np.int32)
    return _YCBCR[(i[..., 0] << 16) | (i[..., 1] << 8) | i[..., 2]].astype(np.float32)


_LOW_AC = [1, 8, 16, 9, 2, 3, 10, 17, 24, 32]   # zig-zag positions of the 10 lowest AC frequencies


def _blocks_dct(y, oy, ox, max_blocks=None):
    nby, nbx = (y.shape[0] - oy) // 8, (y.shape[1] - ox) // 8
    if max_blocks:
        by0, bx0 = max(0, (nby - max_blocks) // 2), max(0, (nbx - max_blocks) // 2)
        nby, nbx = min(nby, max_blocks), min(nbx, max_blocks)
        oy, ox = oy + 8 * by0, ox + 8 * bx0
    blocks = y[oy:oy + nby * 8, ox:ox + nbx * 8].reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3) - 128.0
    return dctn(blocks, axes=(2, 3), norm="ortho").reshape(nby * nbx, 64), nby, nbx


def _fit(c, q):
    sel = c[np.abs(c) > q / 2]
    return (float(np.cos(2 * np.pi * sel / q).mean()) if sel.size else 0.0), sel.size


def _grid_offset(y, max_blocks=64, min_samples=30):
    """8x8 grid offset whose low frequencies fit a quantisation lattice best; None = no JPEG trace."""
    best, best_score = None, 0.0
    for oy in range(8):
        for ox in range(8):
            coef, _, _ = _blocks_dct(y, oy, ox, max_blocks)
            score = sum(max([f_ for f_, n in (_fit(coef[:, f], q) for q in range(3, 17)) if n >= min_samples], default=0.0)
                        for f in _LOW_AC)
            if score > best_score:
                best, best_score = (oy, ox), score
    return best if best_score / len(_LOW_AC) > 0.4 else None


def _estimate_q(c, min_samples=50, strength=0.6, qmax=64):
    """Largest quantisation step q whose lattice explains the coefficients (every divisor fits too)."""
    c = c[np.abs(c) > 1.0]
    if c.size > 20000:
        c = c[np.random.default_rng(0).choice(c.size, 20000, replace=False)]
    for q in range(qmax, 2, -1):
        fit, n = _fit(c, q)
        if n >= min_samples and fit > strength:
            return q
    return 0


def lattice_map(img, min_freqs=3, min_coeffs=3):
    """Per 8x8 block: mean cos(2*pi*c/q) of its DCT coefficients mapped to [0, 1]. 1 = on the JPEG lattice
    (decoded, untouched), low = regenerated, 0.5 = no evidence (flat block or no trace in the image)."""
    h, w = img.shape[:2]
    out = np.full((h, w), 0.5, np.float32)
    rgb = img.astype(np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if h < 64 or w < 64:
        return out
    grid = _grid_offset(y)
    if grid is None:
        return out
    oy, ox = grid
    coef, nby, nbx = _blocks_dct(y, oy, ox)
    q = np.array([0] + [_estimate_q(coef[:, f]) for f in range(1, 64)])
    freqs = np.nonzero(q >= 3)[0]
    if freqs.size < min_freqs:
        return out
    c, qf = coef[:, freqs], q[freqs].astype(np.float32)
    informative = np.abs(c) > qf / 2
    n = informative.sum(1)
    s = (np.cos(2 * np.pi * c / qf) * informative).sum(1) / np.maximum(n, 1)
    score = np.where(n >= min_coeffs, (s + 1) / 2, 0.5).astype(np.float32).reshape(nby, nbx)
    out[oy:oy + nby * 8, ox:ox + nbx * 8] = np.repeat(np.repeat(score, 8, 0), 8, 1)
    return out


def aux_maps(img):
    """(H, W, 3) uint8 -> (H, W, 2) uint8: [lattice, colour table] scaled to 0..255."""
    return np.stack([np.round(lattice_map(img) * 255), colour_table_map(img) * 255], axis=-1).astype(np.uint8)


def _make_aux(args):
    image_id, image_dir, aux_dir = args
    out = Path(aux_dir) / f"{image_id}.png"
    Image.fromarray(aux_maps(load_image(Path(image_dir) / f"{image_id}.webp")), mode="LA").save(out.with_suffix(".tmp.png"))
    out.with_suffix(".tmp.png").replace(out)


def ensure_aux(rows, aux_dir, workers=8):
    """Compute and cache the maps for every (image_id, image_dir) that has no PNG yet."""
    aux_dir = Path(aux_dir); aux_dir.mkdir(parents=True, exist_ok=True)
    todo = sorted({(i, str(d)) for i, d in rows if not (aux_dir / f"{i}.png").exists()})
    if todo:
        colour_table_map(np.zeros((1, 1, 3), np.uint8))   # build the table once before forking
        t0 = time.time()
        with Pool(workers) as pool:
            list(pool.imap_unordered(_make_aux, [(i, d, str(aux_dir)) for i, d in todo]))
        print(f"JPEG maps: computed {len(todo)} images in {time.time() - t0:.0f}s")


t0 = time.time(); tab = build_ycbcr_table()
print(f"colour table: {tab.mean():.2%} of all 16.7M RGB colours can come out of a JPEG decoder (built in {time.time() - t0:.1f}s)")
'''

TRAIN = r'''
# ---------------------------------------------------------------- training loop (AMP, EMA, resume)
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.20, 0.651, 0.05)]


def compact_state(state):
    """fp16 copy for saving, fp32 where a value exceeds the fp16 range. Needed after a real bug: in E011
    ConvNeXt-L's decoder BatchNorm running_var overflowed in fp16 (inf), zeroing 210 channels at inference
    and dropping the Kaggle score from 0.979 to 0.519."""
    return {k: (v.half() if v.is_floating_point() and torch.isfinite(v).all() and v.abs().max() < 6e4
                else v.float() if v.is_floating_point() else v) for k, v in state.items()}


@torch.no_grad()
def validate(model, val_df, image_dir, cfg):
    """Full-resolution tiled validation; scores at every threshold in THRESHOLDS."""
    model.eval()
    dl = DataLoader(FullImages(val_df, image_dir, aux_dir=cfg["data"].get("aux_dir")), batch_size=1,
                    num_workers=cfg["data"]["num_workers"], collate_fn=lambda b: b[0])
    ious, recalls, ids = [], [], []
    for x, m, image_id in dl:
        prob = predict_prob(model, x[None].to(DEVICE), tile=cfg["val"]["tile"], batch_size=cfg["val"]["batch_size"], tta=1)
        g = m.to(DEVICE).bool()
        row_i, row_r = [], []
        for t in THRESHOLDS:
            p = binarize(prob, t)
            tp = (p & g).sum()
            row_i.append(float(tp / (p | g).sum())); row_r.append(float(tp / g.sum()))
        ious.append(row_i); recalls.append(row_r); ids.append(image_id)
    ious, recalls = np.array(ious), np.array(recalls)
    scores = 0.7 * ious.mean(0) + 0.3 * recalls.mean(0)
    b = int(scores.argmax())
    return ({"best_thr": THRESHOLDS[b], "score@best": float(scores[b]), "miou@best": float(ious[:, b].mean()),
             "mrecall@best": float(recalls[:, b].mean())},
            pd.DataFrame({"ID": ids, "iou": ious[:, b], "recall": recalls[:, b]}))


def train_run(cfg, fold, run_dir):
    """Train one model. fold 0: validate on fold 0 and keep the best epoch; fold -1: all labelled photos,
    no validation, keep the last epoch with cfg['val']['final_threshold']. Rerunning resumes from last.pt."""
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    tcfg, dcfg = cfg["train"], cfg["data"]
    seed = tcfg["seed"] + max(fold, 0)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    image_dir = DATA_DIR / "train/images"
    df = train.merge(folds[["ID", "fold"]], on="ID")
    tr_df, va_df = df[df.fold != fold], df[df.fold == fold]
    if tcfg.get("train_limit"):
        tr_df = tr_df.iloc[:tcfg["train_limit"]]
    if cfg["val"].get("limit"):
        va_df = va_df.iloc[:cfg["val"]["limit"]]
    tr_df = tr_df.assign(image_dir=str(image_dir))
    n_pseudo = 0
    if dcfg.get("pseudo_csv"):   # pseudo-labelled public-test photos: training only, never validation
        ps = pd.read_csv(dcfg["pseudo_csv"], dtype={"ID": str, "annotation": str})[["ID", "annotation", "height", "width"]]
        if dcfg.get("pseudo_limit"):
            ps = ps.iloc[:dcfg["pseudo_limit"]]
        ps = pd.concat([ps.assign(image_dir=str(DATA_DIR / "test/images"))] * int(dcfg.get("pseudo_repeat", 1)), ignore_index=True)
        n_pseudo, tr_df = len(ps), pd.concat([tr_df, ps], ignore_index=True)
    if dcfg.get("aux_dir"):
        ensure_aux([(r.ID, r.image_dir) for r in tr_df.itertuples()] + [(i, image_dir) for i in va_df.ID], dcfg["aux_dir"],
                   workers=dcfg["num_workers"])
    dl = DataLoader(TrainCrops(tr_df, image_dir, dcfg["crop_size"], dcfg["pos_crop_prob"], aux_dir=dcfg.get("aux_dir"),
                               aux_dropout=dcfg.get("aux_dropout", 0.0)),
                    batch_size=tcfg["batch_size"], shuffle=True, drop_last=True, num_workers=dcfg["num_workers"],
                    pin_memory=True, persistent_workers=dcfg["num_workers"] > 0)
    model = build_model(cfg["model"]).to(DEVICE)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    is_enc = lambda n: n.startswith("encoder.") and "extra_weight" not in n  # noqa: E731  (new stem: full LR)
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if is_enc(n)], "lr": tcfg["lr"] * tcfg["encoder_lr_mult"]},
                             {"params": [p for n, p in model.named_parameters() if not is_enc(n)], "lr": tcfg["lr"]}],
                            weight_decay=tcfg["weight_decay"])
    accum = tcfg.get("grad_accum", 1)
    total = max(1, tcfg["epochs"] * (len(dl) // accum))
    warmup = max(1, int(total * tcfg["warmup_frac"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    start, best, step = 0, -1.0, 0
    ckpt = run_dir / "last.pt"
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); start, best, step = ck["epoch"] + 1, ck["best_score"], ck["global_step"]
        print(f"resumed after epoch {ck['epoch']}")
    print(f"{run_dir.name}: train {len(tr_df)} crops/epoch (pseudo {n_pseudo}), val {len(va_df)}, "
          f"{len(dl) // accum} steps/epoch, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    all_data, log = va_df.empty, []
    for epoch in range(start, tcfg["epochs"]):
        model.train(); t0 = time.time(); run_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(dl):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP, enabled=AMP is not None):
                logits = model(x)
            loss = seg_loss(logits, y) / accum
            loss.backward()
            if (it + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                opt.step(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                d = min(tcfg["ema_decay"], (1 + step) / (10 + step))      # EMA of the weights: what we evaluate
                with torch.no_grad():
                    for e, p in zip(ema.parameters(), model.parameters()):
                        e.lerp_(p.detach(), 1 - d)
                    for e, b in zip(ema.buffers(), model.buffers()):
                        e.copy_(b)
            run_loss += loss.item() * accum
        row = {"epoch": epoch, "train_loss": round(run_loss / len(dl), 4), "train_sec": round(time.time() - t0, 1)}
        last = epoch == tcfg["epochs"] - 1
        if not all_data and ((epoch + 1) % cfg["val"]["every"] == 0 or last):
            summary, per_image = validate(ema, va_df, image_dir, cfg)
            row.update({k: round(v, 5) if isinstance(v, float) else v for k, v in summary.items()})
            if summary["score@best"] > best:
                best = summary["score@best"]
                torch.save(compact_state(ema.state_dict()), run_dir / "best.pth")
                (run_dir / "best.json").write_text(json.dumps({"epoch": epoch, **summary}, indent=2))
        if all_data and last:
            torch.save(compact_state(ema.state_dict()), run_dir / "best.pth")
            (run_dir / "best.json").write_text(json.dumps({"epoch": epoch, "best_thr": cfg["val"]["final_threshold"]}, indent=2))
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_score": best, "global_step": step}, ckpt)
        log.append(row); print(row)
    del model, ema, opt; torch.cuda.empty_cache()
    return json.loads((run_dir / "best.json").read_text())
'''

PSEUDO = r'''
# ---------------------------------------------------------------- teacher maps and pseudo-labels
def load_member(run_dir_or_state, mcfg):
    model = build_model(mcfg, pretrained=False)
    state = run_dir_or_state if isinstance(run_dir_or_state, dict) else \
        torch.load(Path(run_dir_or_state) / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict_test_maps(model, cfg, out_dir, ids, tta=8):
    """Probability maps of public-test photos as 8-bit PNGs (the teacher's output)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    test_dir, aux = DATA_DIR / "test/images", cfg["data"].get("aux_dir")
    if aux:
        ensure_aux([(i, test_dir) for i in ids], aux, workers=cfg["data"]["num_workers"])
    for i in ids:
        img = load_image(test_dir / f"{i}.webp")
        if aux:
            img = np.concatenate([img, load_aux(aux, i)], axis=-1)
        prob = predict_prob(model, normalize(img)[None].to(DEVICE), tile=cfg["val"]["tile"], batch_size=cfg["val"]["batch_size"], tta=tta)
        Image.fromarray((prob * 255).round().byte().cpu().numpy()).save(out_dir / f"{i}.png")
    return out_dir


def make_pseudo(probs_dir, threshold, out_csv, keep_frac=0.8):
    """Teacher maps -> pseudo-labels. Same threshold and never-empty rule as a submission. Confidence of an
    image = pixels with p >= 0.9 / pixels with p > 0.1 (1.0: every candidate pixel is confidently edited);
    the most confident keep_frac of images are kept, the least crisp predictions are dropped."""
    rows = []
    for f in sorted(Path(probs_dir).glob("*.png")):
        p = np.asarray(Image.open(f), dtype=np.float32) / 255
        m = binarize(p, threshold)
        cand = int((p > 0.1).sum())
        rows.append({"ID": f.stem, "annotation": mask_to_rle(m.astype(np.uint8)), "height": p.shape[0], "width": p.shape[1],
                     "area_frac": round(float(m.mean()), 5), "confidence": round(int((p >= 0.9).sum()) / cand if cand else 0.0, 4)})
    df = pd.DataFrame(rows).sort_values("confidence", ascending=False)
    kept = df.iloc[:int(round(len(df) * keep_frac))]
    kept.to_csv(out_csv, index=False)
    print(f"pseudo-labels: kept {len(kept)}/{len(df)} test photos (confidence >= {kept.confidence.min():.3f}) -> {Path(out_csv).name}")
    return Path(out_csv)
'''
