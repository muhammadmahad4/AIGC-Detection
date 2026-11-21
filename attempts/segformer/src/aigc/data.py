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
    """(H, W, 3) uint8 -> (3, H, W) float32 tensor, ImageNet-normalized."""
    x = (img_uint8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def _pad_to(img, mask, size):
    h, w = mask.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
    return img, mask


class TrainCrops(Dataset):
    """One random native-resolution crop per image per epoch.

    With probability pos_crop_prob the crop is centred (with jitter) on a random edited pixel,
    otherwise it is uniformly random. Augmentation: flips and 90-degree rotations only;
    no resizing, blur or JPEG, which would erase the low-level traces we want the model to see.
    """

    def __init__(self, df, image_dir, crop_size=768, pos_crop_prob=0.7, augment=True):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.crop = crop_size
        self.pos_p = pos_crop_prob
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(self.image_dir / f"{row.ID}.webp")
        mask = rle_to_mask(row.annotation, row.height, row.width)
        img, mask = _pad_to(img, mask, self.crop)
        h, w = mask.shape
        c = self.crop
        rng = np.random.default_rng()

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
    """Full-resolution images for validation and inference. Use batch_size=1."""

    def __init__(self, df, image_dir, with_masks=True):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.with_masks = with_masks

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = normalize(load_image(self.image_dir / f"{row.ID}.webp"))
        if self.with_masks:
            m = torch.from_numpy(rle_to_mask(row.annotation, row.height, row.width))
        else:
            m = torch.zeros(0)
        return x, m, row.ID
