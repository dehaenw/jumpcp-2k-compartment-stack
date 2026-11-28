"""Transductive label-space restriction from plate identity.

All 293 TARGET compounds live on dedicated JUMP-Target plates: ~320 images and
~301 distinct compounds (the 293 TARGET plus the 8 positive controls) per plate,
while every other plate holds at most ~202 images. The gap is wide in every
public source, and in the private test the target plates are larger still
(409 images/plate vs 45 for POSCON and 23 for REST plates).

The challenge explicitly permits grouping test images by the supplied
source/batch/plate identifiers at inference, and image counts per plate are
readable straight off `test_metadata`. So a submission can tell which test
plates are JUMP-Target plates and restrict the label space from 2,000 to 301
for the 55% of the test set that sits on them -- and to the 1,934 non-TARGET
compounds everywhere else.
"""
from __future__ import annotations
import numpy as np

# Target plates never fall below ~314 images, other plates never exceed ~202.
# Anything in between separates them; 240 sits in the middle of the gap.
TARGET_PLATE_MIN_IMAGES = 240


def infer_target_plates(plate_ids: np.ndarray,
                        min_images: int = TARGET_PLATE_MIN_IMAGES) -> np.ndarray:
    """Per-image bool: is this image on a JUMP-Target plate?"""
    plate_ids = np.asarray(plate_ids)
    uniq, counts = np.unique(plate_ids, return_counts=True)
    big = set(uniq[counts >= min_images].tolist())
    return np.array([p in big for p in plate_ids], dtype=bool)


def build_label_masks(labels: np.ndarray, is_target_plate: np.ndarray,
                      n_classes: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Which labels can occur on each plate type, learned from the training split.

    `group` in the released metadata is a function of plate type, not of
    compound: 227 of the 293 JUMP-Target compounds also appear on ordinary
    plates and are labelled `rest` there. So the two candidate sets must be the
    label sets actually observed on each plate type, not a per-compound group.
    """
    labels = np.asarray(labels)
    is_target_plate = np.asarray(is_target_plate)
    on_target = np.zeros(n_classes, dtype=bool)
    elsewhere = np.zeros(n_classes, dtype=bool)
    on_target[np.unique(labels[is_target_plate])] = True
    elsewhere[np.unique(labels[~is_target_plate])] = True
    return on_target, elsewhere


def restrict(scores: np.ndarray, is_target_plate: np.ndarray,
             on_target: np.ndarray, elsewhere: np.ndarray,
             fill: float = -1e9) -> np.ndarray:
    """Mask out classes that cannot occur on each image's plate type."""
    out = scores.astype(np.float32, copy=True)
    out[np.ix_(is_target_plate, ~on_target)] = fill
    out[np.ix_(~is_target_plate, ~elsewhere)] = fill
    return out
