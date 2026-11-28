"""Per-plate, per-channel pixel centre and scale for the 250px tile cache.

Same recipe as src/plate_pixel_stats.py but read off the tiles, because
averaging 500px pixels down to 200px shifted the percentiles enough that the old
file is the wrong normaliser for native-resolution tiles. centre is the median
and scale the 1st-to-99th percentile range, both label-free.
"""
from __future__ import annotations
import os
import time
import numpy as np, pandas as pd

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f"{ROOT}/data/img250_tiles.npy"
OUT = f"{ROOT}/data/plate_pixel_stats_tiles250.npz"
PER_PLATE = 32
STRIDE = 3          # every 3rd pixel in each direction is plenty for a percentile


def main() -> None:
    arr = np.load(IMG, mmap_mode="r")
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    key = (meta.Metadata_Source.astype(str) + "\x00" + meta.Metadata_Batch.astype(str)
           + "\x00" + meta.Metadata_Plate.astype(str)).values
    rng = np.random.default_rng(0)
    keys, centre, scale = [], [], []
    t0 = time.time()
    for k, idx in pd.Series(np.arange(len(key))).groupby(key).indices.items():
        take = np.sort(rng.choice(idx, min(PER_PLATE, len(idx)), replace=False))
        px = np.asarray(arr[take])[:, ::STRIDE, ::STRIDE, :].reshape(-1, 5).astype(np.float32)
        q = np.percentile(px, [1, 50, 99], axis=0)
        keys.append(k)
        centre.append(q[1])
        scale.append(np.maximum(q[2] - q[0], 1.0))
        if len(keys) % 100 == 0:
            print(f"{len(keys)} plates  ({time.time()-t0:.0f}s)", flush=True)
    np.savez(OUT, keys=np.array(keys), centre=np.stack(centre).astype(np.float32),
             scale=np.stack(scale).astype(np.float32))
    print(f"wrote {OUT}: {len(keys)} plates  ({(time.time()-t0)/60:.1f} min)")
    print("STATS_DONE", flush=True)


if __name__ == "__main__":
    main()
