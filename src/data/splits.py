"""Stratified splits and the fixed 10 %-labels subset. All index arrays are
saved once and never redrawn."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def make_train_val_split(y_trainval: np.ndarray, val_frac: float = 0.10, seed: int = 0):
    """Return (train_idx, val_idx) as sorted int64 index arrays into the train+val pool."""
    idx = np.arange(len(y_trainval))
    train_idx, val_idx = train_test_split(
        idx, test_size=val_frac, stratify=y_trainval, random_state=seed
    )
    return np.sort(train_idx).astype(np.int64), np.sort(val_idx).astype(np.int64)


def make_label_subset(y_trainval: np.ndarray, train_idx: np.ndarray, frac: float = 0.10, seed: int = 0):
    """Class-stratified subset of TRAIN that keeps its labels (indices into the pool).

    Draw ONCE with a fixed seed and save it; seeds elsewhere change training, not this subset.
    """
    keep, _ = train_test_split(
        train_idx, train_size=frac, stratify=y_trainval[train_idx], random_state=seed
    )
    return np.sort(keep).astype(np.int64)


def check_splits(y_trainval, train_idx, val_idx, y_test, n_classes: int, test_per_class: int = 50):
    """Raise AssertionError if any protocol rule is broken. Used by tests and the builder."""
    assert len(set(train_idx) & set(val_idx)) == 0, "TRAIN and VAL overlap"
    assert len(train_idx) + len(val_idx) == len(y_trainval), "splits do not cover the pool"
    ct = np.bincount(y_test, minlength=n_classes)
    assert (ct == test_per_class).all(), f"TEST must have {test_per_class} per class, got {ct}"
