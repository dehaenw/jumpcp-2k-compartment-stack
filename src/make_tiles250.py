"""Cache one native-resolution 250x250 tile per 500px image.

The 500px image array is 119 GB on a spinning disk, so a CNN cannot read it in
random order: the drive does ~215 MB/s sequentially and a few hundred seeks per
second. One deterministic quadrant per image is 29.8 GB, which fits in the 94 GB
of RAM, so after a single sequential pass every epoch is served from page cache.

Native pixels, not a 2x2 pooling of the full field of view: the 500px feature
result came from resolving nuclei at native resolution, and the rank-1 entry
tiles rather than downsamples for the same reason. A quadrant still holds tens
of cells. The quadrant index is stored so inference can average over all four
later.
"""
from __future__ import annotations
import os
import sys, time
import numpy as np

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = f"{ROOT}/data/raw/2k/500x500/train_data_images.npy"
OUT = f"{ROOT}/data/img250_tiles.npy"
IDX = f"{ROOT}/data/img250_tiles_quadrant.npy"
TILE = 250
CHUNK = 512


def main() -> None:
    a = np.load(SRC, mmap_mode="r")
    n, H, W, C = a.shape
    assert H == W == 2 * TILE, (H, W)
    quad = np.random.default_rng(0).integers(0, 4, size=n).astype(np.uint8)
    np.save(IDX, quad)
    out = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.uint8,
                                    shape=(n, TILE, TILE, C))
    t0 = time.time()
    for i0 in range(0, n, CHUNK):
        i1 = min(i0 + CHUNK, n)
        blk = np.asarray(a[i0:i1])            # one sequential read
        q = quad[i0:i1]
        for j in range(i1 - i0):
            r, c = divmod(int(q[j]), 2)
            out[i0 + j] = blk[j, r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
        if (i0 // CHUNK) % 20 == 0:
            el = time.time() - t0
            rate = i1 / max(el, 1e-9)
            print(f"{i1}/{n}  {rate:.0f} img/s  eta {(n - i1) / max(rate, 1e-9) / 60:.1f} min",
                  flush=True)
    out.flush()
    del out
    print(f"wrote {OUT}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("TILES_DONE", flush=True)


if __name__ == "__main__":
    main()
