"""Per-plate, per-channel pixel statistics -- the pixel-level analogue of
control normalisation for the CNN path.

Each image is standardised by the intensity distribution of its own plate, so
plate-to-plate differences in staining, exposure and illumination are removed
before the network sees anything. Reproducible at test time: the challenge
supplies the test plates' source/batch/plate identifiers *and* their negative
controls, and `adapt()` sees the unlabelled test images themselves, so either
statistic can be recomputed on the test plates.

Two sources of statistics:
  --source negcons   DMSO wells only (the textbook control normalisation)
  --source train     every well on the plate (what the feature-level ablation
                     in src/norm_ablation.py measured to be slightly better,
                     probably because control wells sit in column 02 while
                     POSCON wells sit at columns 01/24, so control statistics
                     are well-position mismatched)

The statistic is percentile-based: centre = plate median, scale = p99 - p1.
Unlike the per-plate MAD at the *feature* level -- estimated from ~32 wells and
measured to be actively harmful -- this is estimated from millions of pixels
per plate, so the scale term is not noise-dominated.
"""
from __future__ import annotations
import os
import argparse, time
import numpy as np, pandas as pd

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATHS = {
    "negcons": (f"{ROOT}/data/raw/negcons/200x200/negcons_train_data_images.npy",
                f"{ROOT}/data/raw/negcons/200x200/negcons_train_data_metadata.npz"),
    "train": (f"{ROOT}/data/raw/2k/200x200/final/train_data_images.npy",
              f"{ROOT}/data/raw/2k/200x200/final/train_data_metadata.npz"),
}
PCTS = (1, 50, 99)
MAX_IMG_PER_PLATE = 24
PIX_STRIDE = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=tuple(PATHS), default="train")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    img_path, meta_path = PATHS[args.source]
    out = args.out or f"{ROOT}/data/plate_pixel_stats_{args.source}.npz"

    m = np.load(meta_path, allow_pickle=True)
    meta = pd.DataFrame({"source": m["source_id"], "batch": m["batch_id"],
                         "plate": m["plate_id"]})
    arr = np.load(img_path, mmap_mode="r")
    key = (meta.source + "\x00" + meta.batch + "\x00" + meta.plate).values
    order = np.argsort(key, kind="stable")       # read roughly in file order per plate
    uniq, starts = np.unique(key[order], return_index=True)
    bounds = np.append(starts, len(order))
    print(f"{len(arr)} {args.source} images over {len(uniq)} plates", flush=True)

    keys, cent, scale, nimg = [], [], [], []
    t0 = time.time()
    for i, k in enumerate(uniq):
        idx = np.sort(order[bounds[i]:bounds[i + 1]])
        sel = idx if len(idx) <= MAX_IMG_PER_PLATE else idx[
            np.linspace(0, len(idx) - 1, MAX_IMG_PER_PLATE).astype(int)]
        block = np.asarray(arr[sel])[:, ::PIX_STRIDE, ::PIX_STRIDE, :].astype(np.float32)
        q = np.percentile(block.reshape(-1, block.shape[-1]), PCTS, axis=0)
        keys.append(k); nimg.append(len(idx))
        cent.append(q[1])
        scale.append(np.maximum(q[2] - q[0], 1.0))
        if (i + 1) % 300 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(uniq)}  {el/60:.1f}min  "
                  f"ETA {el/(i+1)*(len(uniq)-i-1)/60:.1f}min", flush=True)
    np.savez(out, keys=np.array(keys), centre=np.array(cent, dtype=np.float32),
             scale=np.array(scale, dtype=np.float32), n_controls=np.array(nimg))
    c, s = np.array(cent), np.array(scale)
    print(f"saved {out}  ({(time.time()-t0)/60:.1f} min)")
    print(f"centre per channel: median {np.median(c,0).round(1)}  "
          f"p10-p90 spread across plates {(np.percentile(c,90,0)-np.percentile(c,10,0)).round(1)}")
    print(f"scale  per channel: median {np.median(s,0).round(1)}  "
          f"p10-p90 spread across plates {(np.percentile(s,90,0)-np.percentile(s,10,0)).round(1)}")


if __name__ == "__main__":
    main()
