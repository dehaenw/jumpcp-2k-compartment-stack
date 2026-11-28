"""BatchBench submission: handcrafted 438-feature profiles, routed, blended.

CPU only, no GPU. The 35 MLPs are exported as numpy arrays and run through
`stack.mlp_forward`; the one torch model is a 250px ResNet18 on the control route,
which is why torch and torchvision are in the requirements. It needs only the
unlabelled test images and their (source, batch, plate) ids. Negative controls, if
passed, are ignored.

What it does, all of it label-free:

  1. 438 features per image, from four 250x250 tiles of the 500x500 field,
     averaged (src/features.py).
  2. Two per-plate matrices: median-centred, and regularised robust z followed by
     per-(source, layout) shrunk whitening (src/loso.py).
  3. Routing: plates with fewer than 250 images predict only the 8 positive
     controls, larger plates predict the 301 compounds of the JUMP-Target
     layout. A large plate the 301-class model reads as mostly controls is moved
     to the 8-class model (src/router.py).
  4. On the control route, a 250px ResNet18 over the four native quadrants of each
     field, with BatchNorm re-estimated per plate on the test images themselves
     (src/cnn_predict.py).
  5. Equal-weight blend of each route's members (src/infer.py).

Trained on JUMPCP-2k-500 only. Nothing from sources 4, 6, 9 or 13.

Leave-one-source-out over the nine public sources: test mix 0.3317, POSCON 0.708,
TARGET 0.138, measured with the four-quadrant inference this file runs. See NOTES.md for what in that number was chosen on those same folds,
and PREREGISTRATION.md for what it is expected to be worth here.
"""
from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np

from infer import extract, predict

NUM_CLASSES = 2000
MODEL_PATH = Path(__file__).resolve().parent / "models" / "final_bundle.joblib"


def _ids(metadata):
    """Source and plate per row. Rows are (source, batch, plate) tuples or dicts."""
    rows = [((r["Metadata_Source"], r["Metadata_Plate"])
             if isinstance(r, Mapping) else (r[0], r[2])) for r in metadata]
    ids = np.array(rows, dtype=str).reshape(-1, 2)
    return ids[:, 0], ids[:, 1]


def _fingerprint(images):
    return (len(images), int(np.asarray(images[0]).sum()),
            int(np.asarray(images[-1]).sum()))


class Submission:
    def __init__(self) -> None:
        self.bundle = joblib.load(MODEL_PATH)
        self._features = None          # (fingerprint of the stack, its features)

    def _measure(self, images) -> np.ndarray:
        key = _fingerprint(images)
        if self._features is None or self._features[0] != key:
            self._features = key, extract(images)
        return self._features[1]

    def adapt(self, test_images, test_metadata, *args, **kwargs) -> None:
        """Measure the features once. Everything plate-level happens in predict."""
        if len(test_images):
            self._measure(test_images)

    def predict(self, test_images, test_metadata, *args, **kwargs) -> np.ndarray:
        """(N, 2000) float32 probabilities, rows in the order of test_images."""
        if len(test_images) != len(test_metadata):
            raise ValueError("test_images and test_metadata must have equal length.")
        if not len(test_images):
            return np.zeros((0, NUM_CLASSES), np.float32)
        source, plate = _ids(test_metadata)
        return predict(self.bundle, self._measure(test_images), source, plate,
                       images=test_images)
