"""Datasets. Images are read at native resolution: no resizing, so pixel-level editing traces survive."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .rle import rle_to_mask

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_train_csv(data_dir):
    return pd.read_csv(Path(data_dir) / "train.csv", dtype={"ID": str, "annotation": str})


def load_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def normalize(img_uint8):
    """(H, W, 3) uint8 -> (3, H, W) float32 tensor, ImageNet-normalized.
    (H, W, 3 + k) uint8 (image + k aux maps, E015): aux channels are scaled to [-1, 1]."""
    x = img_uint8.astype(np.float32) / 255.0
    x[..., :3] = (x[..., :3] - MEAN) / STD
    if x.shape[-1] > 3:
        x[..., 3:] = x[..., 3:] * 2 - 1
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


# uint8 values of the aux maps when no JPEG trace is found: lattice 0.5 -> 128, colour table 1.0 -> 255
AUX_NEUTRAL = (128, 255)


def load_aux(aux_dir, image_id):
    """Cached JPEG-trace maps (aigc.jpegtrace.ensure_aux): (H, W, 2) uint8."""
    with Image.open(Path(aux_dir) / f"{image_id}.png") as im:
        return np.asarray(im.convert("LA"))


def _pad_to(img, mask, size):
    h, w = mask.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
    return img, mask


def _color_jitter(img, strength, rng):
    """Random brightness, contrast and saturation, each scaled by a factor in [1-s, 1+s]."""
    x = img.astype(np.float32)
    b, c, s = rng.uniform(1 - strength, 1 + strength, 3)
    x = x * b
    x = (x - x.mean()) * c + x.mean()
    gray = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    x = (x - gray[..., None]) * s + gray[..., None]
    return np.clip(x, 0, 255).astype(np.uint8)


class TrainCrops(Dataset):
    """One random native-resolution crop per image per epoch.

    With probability pos_crop_prob the crop is centred (with jitter) on a random edited pixel,
    otherwise it is uniformly random. Default augmentation: flips and 90-degree rotations only.

    Optional robustness augmentation (E002), aimed at editors not seen in training:
      scale_range=(lo, hi): take a crop of crop_size/s pixels and resize it to crop_size, with s
        drawn from [lo, hi]. s > 1 zooms in, s < 1 zooms out.
      color_jitter=s: brightness, contrast and saturation each scaled by a factor in [1-s, 1+s].
      aux_dropout=p (E018): with probability p, the JPEG-trace maps of the crop are replaced by their
        "nothing found" values (lattice 0.5, colour table 1.0 = every pixel looks untouched), label
        unchanged. Forces the model to find edits from the image when the maps say "intact".
    """

    def __init__(self, df, image_dir, crop_size=768, pos_crop_prob=0.7, augment=True,
                 scale_range=None, color_jitter=0.0, aux_dir=None, aux_dropout=0.0):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.crop = crop_size
        self.pos_p = pos_crop_prob
        self.augment = augment
        self.scale_range = scale_range
        self.color_jitter = color_jitter
        self.aux_dir = aux_dir   # E015: cached JPEG-trace maps appended as extra channels
        self.aux_dropout = aux_dropout

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        rng = np.random.default_rng()
        # Optional per-row image folder: pseudo-labelled test images live outside train/images (E008)
        image_dir = Path(row["image_dir"]) if "image_dir" in row.index and isinstance(row["image_dir"], str) \
            else self.image_dir
        img = load_image(image_dir / f"{row.ID}.webp")
        if self.aux_dir:   # aux maps ride along with the image through every crop, flip and rotation
            img = np.concatenate([img, load_aux(self.aux_dir, row.ID)], axis=-1)
        mask = rle_to_mask(row.annotation, row.height, row.width)
        out = self.crop
        c = out
        if self.augment and self.scale_range:
            c = max(32, int(round(out / rng.uniform(*self.scale_range))))
        img, mask = _pad_to(img, mask, c)
        h, w = mask.shape

        if rng.random() < self.pos_p and mask.any():
            ys, xs = np.nonzero(mask)
            k = rng.integers(len(ys))
            cy = ys[k] + rng.integers(-c // 4, c // 4 + 1)
            cx = xs[k] + rng.integers(-c // 4, c // 4 + 1)
            y0 = int(np.clip(cy - c // 2, 0, h - c))
            x0 = int(np.clip(cx - c // 2, 0, w - c))
        else:
            y0 = int(rng.integers(0, h - c + 1))
            x0 = int(rng.integers(0, w - c + 1))
        img = img[y0:y0 + c, x0:x0 + c]
        mask = mask[y0:y0 + c, x0:x0 + c]
        if c != out:
            img = np.array(Image.fromarray(np.ascontiguousarray(img)).resize((out, out), Image.BILINEAR))
            mask = np.array(Image.fromarray(np.ascontiguousarray(mask)).resize((out, out), Image.NEAREST))

        if self.augment and self.aux_dir and self.aux_dropout and rng.random() < self.aux_dropout:
            img = img.copy()
            img[..., 3] = AUX_NEUTRAL[0]
            img[..., 4] = AUX_NEUTRAL[1]

        if self.augment:
            if self.color_jitter:
                img = np.concatenate([_color_jitter(img[..., :3], self.color_jitter, rng), img[..., 3:]], -1)
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = int(rng.integers(4))
            if k:
                img, mask = np.rot90(img, k), np.rot90(mask, k)

        return normalize(img), torch.from_numpy(np.ascontiguousarray(mask)).float()[None]


class FullImages(Dataset):
    """Full-resolution images for validation and inference. Use batch_size=1."""

    def __init__(self, df, image_dir, with_masks=True, aux_dir=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.with_masks = with_masks
        self.aux_dir = aux_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(self.image_dir / f"{row.ID}.webp")
        if self.aux_dir:
            img = np.concatenate([img, load_aux(self.aux_dir, row.ID)], axis=-1)
        x = normalize(img)
        if self.with_masks:
            m = torch.from_numpy(rle_to_mask(row.annotation, row.height, row.width))
        else:
            m = torch.zeros(0)
        return x, m, row.ID
