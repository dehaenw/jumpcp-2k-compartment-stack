"""Memmap-backed dataset with per-plate pixel normalisation."""
from __future__ import annotations
import os
import numpy as np, torch
from torch.utils.data import Dataset

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATS = {"train": f"{ROOT}/data/plate_pixel_stats_train.npz",
         "negcons": f"{ROOT}/data/plate_pixel_stats_negcons.npz"}
# after (x - p50) / (p99 - p1) the bulk of the signal sits in [0, 1]; this puts
# it on roughly unit scale for the first conv
GAIN = 4.0


class PlateStats:
    """Per-plate per-channel centre/scale with a batch -> source -> global fallback."""

    def __init__(self, which: str = "train", path: str | None = None) -> None:
        z = np.load(path or STATS[which], allow_pickle=True)
        keys = [str(k) for k in z["keys"]]
        self.centre = {k: c for k, c in zip(keys, z["centre"])}
        self.scale = {k: s for k, s in zip(keys, z["scale"])}
        self._agg = {}
        for level in (2, 1):
            acc: dict[str, list] = {}
            for k in keys:
                acc.setdefault("\x00".join(k.split("\x00")[:level]), []).append(k)
            self._agg[level] = {
                kk: (np.mean([self.centre[k] for k in ks], 0),
                     np.mean([self.scale[k] for k in ks], 0)) for kk, ks in acc.items()}
        self.global_ = (np.mean(list(self.centre.values()), 0),
                        np.mean(list(self.scale.values()), 0))

    def get(self, source: str, batch: str, plate: str):
        k = f"{source}\x00{batch}\x00{plate}"
        if k in self.centre:
            return self.centre[k], self.scale[k]
        for level, kk in ((2, f"{source}\x00{batch}"), (1, f"{source}")):
            st = self._agg[level].get(kk)
            if st is not None:
                return st
        return self.global_


def row_stats(stats, source, batch, plate, pixel_norm: str = "center+scale"):
    """Per-row (centre, scale) arrays, both (n, 5) float32.

    Normalisation happens on the GPU in the training loop, so the loader only
    ever moves uint8 pixels; these are the per-image constants it needs.
    """
    n = len(source)
    if pixel_norm == "none" or stats is None:
        return (np.zeros((n, 5), np.float32), np.full((n, 5), 255.0 / GAIN, np.float32))
    cs = [stats.get(s, b, p) for s, b, p in zip(source, batch, plate)]
    centre = np.stack([c for c, _ in cs]).astype(np.float32)
    scale = np.stack([s for _, s in cs]).astype(np.float32)
    if pixel_norm == "center":        # plate-wise centre, one shared scale
        scale = np.full_like(scale, float(np.median(scale)))
    return centre, scale


class CellPaintingDataset(Dataset):
    """`pixel_norm`: none | center | center+scale  (per plate, per channel)."""

    def __init__(self, img_path: str, indices: np.ndarray, labels: np.ndarray,
                 source: np.ndarray, batch: np.ndarray, plate: np.ndarray,
                 stats: PlateStats | None, train: bool = False,
                 pixel_norm: str = "center+scale", crop: int | None = None) -> None:
        self.img_path = img_path
        self.arr = None
        self.indices = np.asarray(indices)
        self.labels = np.asarray(labels)
        self.train = train
        self.crop = crop
        self.pixel_norm = pixel_norm
        n = len(self.indices)
        if pixel_norm == "none" or stats is None:
            self.centre = np.zeros((n, 5), np.float32)
            self.scale = np.full((n, 5), 255.0 / GAIN, np.float32)
        else:
            cs = [stats.get(s, b, p) for s, b, p in zip(source, batch, plate)]
            self.centre = np.stack([c for c, _ in cs]).astype(np.float32)
            sc = np.stack([s for _, s in cs]).astype(np.float32)
            if pixel_norm == "center":            # one global scale, plate-wise centre only
                sc = np.full_like(sc, float(np.median(sc)))
            self.scale = sc

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        if self.arr is None:                       # memmap opened per worker
            self.arr = np.load(self.img_path, mmap_mode="r")
        x = np.asarray(self.arr[self.indices[i]]).astype(np.float32)
        x = (x - self.centre[i]) / self.scale[i] * GAIN
        if self.crop:
            H, W, c = x.shape[0], x.shape[1], self.crop
            if self.train:
                y0 = np.random.randint(0, max(H - c, 1)); x0 = np.random.randint(0, max(W - c, 1))
            else:
                y0, x0 = (H - c) // 2, (W - c) // 2
            x = x[y0:y0 + c, x0:x0 + c]
        if self.train:                             # the dihedral group is label-preserving
            if np.random.rand() < 0.5: x = x[::-1]
            if np.random.rand() < 0.5: x = x[:, ::-1]
            k = np.random.randint(4)
            if k: x = np.rot90(x, k)
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        return torch.from_numpy(x), int(self.labels[i]), i
