"""Shared cross-validation folds. Everyone must use the same folds file."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .rle import rle_area


def make_folds(train_df, n_splits=5, seed=4487, n_bins=10):
    """Stratify by edited-area fraction so every fold has the same mix of small and large edits."""
    df = train_df[["ID", "annotation", "height", "width"]].copy()
    area = df["annotation"].map(rle_area)
    frac = area / (df["height"].astype(int) * df["width"].astype(int))
    bins = pd.qcut(frac, q=n_bins, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for k, (_, idx) in enumerate(skf.split(df, bins)):
        df.loc[df.index[idx], "fold"] = k
    df["area_frac"] = frac.round(6)
    return df[["ID", "fold", "area_frac"]]
