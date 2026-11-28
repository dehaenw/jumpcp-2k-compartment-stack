"""The CNN's inference half: pixel statistics, per-plate AdaBN, tile averaging.

Self-contained on purpose. src/train_cnn.py carries the training loop and pulls in
the molecular head, rdkit-adjacent feature code and a torch Dataset, none of which
belongs in a submission container; this module needs only torch, torchvision and
numpy. The cost of that is a second implementation of the prediction path, which is
the bug class that has already cost this project twice (a tanh GELU where torch uses
erf, and a router threshold calibrated against the wrong model), so
`src/verify_cnn.py` checks this module against `train_cnn.adabn_predict` on the same
model and rows and requires agreement to 1e-4 before anything downstream is trusted.

Two deliberate differences from the leave-one-source-out measurement, both of which
only exist because the private test cannot be served from a precomputed cache:

  * **Tiles.** The LOSO run read one deterministic native 250px quadrant per field
    from src/make_tiles250.py, chosen by a seeded RNG over the training array's row
    order. No such row order exists at test time, so inference averages the logits
    over all four quadrants instead of guessing one. That is test-time augmentation
    over a variable the model was never told about, so it should not hurt; it is
    measured in src/verify_cnn.py rather than assumed.
  * **Pixel statistics.** The LOSO run read per-plate percentiles from
    data/plate_pixel_stats_tiles250.npz. `tile_stats` recomputes them with the same
    recipe from whatever images it is handed, which is what the private plates need
    and is label-free either way.

`bn_reset` here must set `momentum = None` as train_cnn's does. The first version of
this module left it out, on a misreading of train_cnn (a truncated `grep -A 8` hid
the line), and the only test that caught it was the whole-wrapper comparison in
src/verify_cnn.py: a narrower check that reused this module's own `bn_reset` on both
sides agreed perfectly, because both sides were wrong. Compare implementations end to
end, not through shared helpers.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

GAIN = 4.0                 # matches src/cnn_data.GAIN
TILE = 250
PER_PLATE = 32             # matches src/tile_pixel_stats.PER_PLATE
STRIDE = 3                 # matches src/tile_pixel_stats.STRIDE
QUADRANTS = ((0, 0), (0, TILE), (TILE, 0), (TILE, TILE))


class Net(nn.Module):
    """Identical to src/stack_cnn.Net; repeated here so the container needs no GPU code."""

    def __init__(self, n_classes: int, d_emb: int = 256) -> None:
        super().__init__()
        from model_cnn import create_resnet18
        self.trunk = create_resnet18(5, d_emb)
        self.head = nn.Linear(d_emb, n_classes)

    def forward(self, x):
        return self.head(Fn.gelu(self.trunk(x)))


# ----------------------------------------------------------------- tile sources
class CachedTiles:
    """One precomputed 250px quadrant per field, as the LOSO run read them."""

    n_tiles = 1

    def __init__(self, arr) -> None:
        self.arr = arr

    def fetch(self, rows: np.ndarray, q: int) -> np.ndarray:
        return np.asarray(self.arr[rows])

    def preload(self, rows: np.ndarray) -> "CachedTiles":
        return CachedTiles(np.ascontiguousarray(self.arr[rows]))


class FieldQuadrants:
    """The four native 250px quadrants of each 500px field, cropped on demand.

    The evaluation server hands over a *memory-mapped* uint8 array, so every read
    is disk I/O. One pass of this module over the test set costs one adaptation
    pass plus four prediction passes, which would be five reads of a ~58 GB file
    on top of the one feature extraction already does. `preload` copies a plate's
    fields into RAM once -- a few hundred MB -- and the five passes then run off
    that copy. `adabn_logits` does this per plate by default.
    """

    n_tiles = 4

    def __init__(self, images) -> None:
        self.images = images

    def fetch(self, rows: np.ndarray, q: int) -> np.ndarray:
        r, c = QUADRANTS[q]
        out = np.empty((len(rows), TILE, TILE, 5), np.uint8)
        for i, row in enumerate(rows):
            out[i] = np.asarray(self.images[row])[r:r + TILE, c:c + TILE]
        return out

    def preload(self, rows: np.ndarray) -> "FieldQuadrants":
        return FieldQuadrants(np.ascontiguousarray(self.images[rows]))


# ------------------------------------------------------------- pixel statistics
def tile_stats(tsrc, key: np.ndarray, per_plate: int = PER_PLATE,
               stride: int = STRIDE, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per-row (centre, scale), both (n, 5) float32, from the images themselves.

    Same recipe as src/tile_pixel_stats.py: per (source, batch, plate), the median
    and the 1st-to-99th percentile range of strided pixels from `per_plate` sampled
    fields. All of a sampled field's tiles are used, where that script had only the
    one cached quadrant, which estimates the same quantity from four times the
    pixels. Plates smaller than `per_plate` use every field they have.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    n = len(key)
    centre = np.zeros((n, 5), np.float32)
    scale = np.zeros((n, 5), np.float32)
    for _, idx in pd.Series(np.arange(n)).groupby(key).indices.items():
        take = np.sort(rng.choice(idx, min(per_plate, len(idx)), replace=False))
        sub = tsrc.preload(take)
        loc = np.arange(len(take))
        px = np.concatenate([sub.fetch(loc, q)[:, ::stride, ::stride, :].reshape(-1, 5)
                             for q in range(sub.n_tiles)]).astype(np.float32)
        q3 = np.percentile(px, [1, 50, 99], axis=0)
        centre[idx] = q3[1]
        scale[idx] = np.maximum(q3[2] - q3[0], 1.0)
    return centre, scale


# --------------------------------------------------------------- BatchNorm state
def bn_layers(module: nn.Module) -> list:
    return [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_snapshot(model) -> list:
    return [(m.running_mean.clone(), m.running_var.clone(),
             m.num_batches_tracked.clone(), m.momentum) for m in bn_layers(model.trunk)]


@torch.no_grad()
def bn_restore(model, snap) -> None:
    for m, (mu, var, nb, mom) in zip(bn_layers(model.trunk), snap):
        m.running_mean.copy_(mu); m.running_var.copy_(var)
        m.num_batches_tracked.copy_(nb); m.momentum = mom


@torch.no_grad()
def bn_reset(model) -> None:
    """Forget the training sources' statistics in the image trunk.

    `momentum = None` is the whole point and is easy to drop: it makes BatchNorm
    accumulate a cumulative average over the adaptation passes instead of an
    exponential one, so the adapted statistics are the plate's actual moments and
    the batch order does not matter. Left at the default 0.1, a single adaptation
    batch leaves running_mean at a tenth of the plate's mean and running_var near 1,
    which under-normalises every layer: logits went from 7 to 906 and the CNN's
    accuracy to chance. src/verify_cnn.py catches exactly this.
    """
    for m in bn_layers(model.trunk):
        m.reset_running_stats()
        m.momentum = None


# -------------------------------------------------------------------- prediction
@torch.no_grad()
def _pass(model, tsrc, rows: np.ndarray, q: int, centre: torch.Tensor,
         scale: torch.Tensor, dev, bs: int, adapt: bool,
         n_classes: int) -> np.ndarray | None:
    """One pass over `rows` on quadrant `q`. adapt=True re-estimates trunk BN."""
    model.eval()
    if adapt:
        for m in bn_layers(model.trunk):
            m.train()
    out = None if adapt else np.zeros((len(rows), n_classes), np.float32)
    for i in range(0, len(rows), bs):
        br = rows[i:i + bs]
        x = torch.from_numpy(tsrc.fetch(br, q)).to(dev)
        x = x.permute(0, 3, 1, 2).float()
        r = torch.from_numpy(br).to(dev)
        x = (x - centre[r][:, :, None, None]) / scale[r][:, :, None, None] * GAIN
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(x).float().cpu().numpy()
        if not adapt:
            out[i:i + len(br)] = lg
    return out


def adabn_logits(model, tsrc, rows: np.ndarray, plate_of: np.ndarray,
                 centre: np.ndarray, scale: np.ndarray, n_classes: int,
                 dev=None, bs: int = 256, tiles: int | None = None,
                 adapt_tiles: int = 1, preload: bool = True,
                 progress=None) -> np.ndarray:
    """Per-plate BatchNorm re-estimation, then logits averaged over `tiles` quadrants.

    `rows` index into the tile source and into `centre`/`scale`; `plate_of` is the
    plate of each row, in the same order. BatchNorm is re-estimated on `adapt_tiles`
    quadrants, which is cheaper than all of them and estimates the same per-channel
    moments.
    """
    dev = dev or next(model.parameters()).device
    tiles = tsrc.n_tiles if tiles is None else min(tiles, tsrc.n_tiles)
    cen = torch.from_numpy(np.ascontiguousarray(centre)).to(dev)
    sca = torch.from_numpy(np.ascontiguousarray(scale)).to(dev)
    snap = bn_snapshot(model)
    out = np.zeros((len(rows), n_classes), np.float32)
    pos = {int(r): i for i, r in enumerate(rows)}
    plates = np.unique(plate_of)
    for j, p in enumerate(plates):
        g = rows[plate_of == p]
        if not len(g):
            continue
        # one read of this plate's fields, then five passes over the copy
        if preload and hasattr(tsrc, "preload"):
            sub, gg = tsrc.preload(g), np.arange(len(g))
            take = torch.from_numpy(g).to(dev)
            cg, sg = cen[take], sca[take]
        else:
            sub, gg, cg, sg = tsrc, g, cen, sca
        bn_reset(model)
        for q in range(min(adapt_tiles, tiles)):
            _pass(model, sub, gg, q, cg, sg, dev, bs, True, n_classes)
        acc = None
        for q in range(tiles):
            lg = _pass(model, sub, gg, q, cg, sg, dev, bs, False, n_classes)
            acc = lg if acc is None else acc + lg
        out[[pos[int(r)] for r in g]] = acc / tiles
        if progress:
            progress(j + 1, len(plates))
    bn_restore(model, snap)
    return out


def probs(model, tsrc, rows, plate_of, centre, scale, n_classes, **kw) -> np.ndarray:
    lg = adabn_logits(model, tsrc, rows, plate_of, centre, scale, n_classes, **kw)
    return torch.softmax(torch.from_numpy(lg).float(), 1).numpy().astype(np.float32)
