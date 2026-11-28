"""323 features per image from the 500x500 set, via four 250x250 tiles.

Every leaderboard entry trains on JUMPCP-2k-500; this project had been using the
200x200 set, which is 6x fewer pixels. Tiling and then averaging the per-tile
feature vectors is what the top entry does: it roughly halves the variance of
each feature at no cost in dimensionality, and each tile is still 1.6x the area
of a whole 200x200 image.

Row order in the 500x500 arrays is identical to the 200x200 ones, so every label,
plate id and mask built earlier carries over unchanged.
"""
from __future__ import annotations
import argparse, multiprocessing as mp, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import compute_features, feature_names

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f"{ROOT}/data/raw/2k/500x500/train_data_images.npy"
OUT = f"{ROOT}/data/features_train_500.npz"
OUT_TILES = f"{ROOT}/data/features_train_500_tiles.npz"
TILE = 250
OTSU_MIN_SEP = 5.0          # a tile whose Otsu split is weaker has no objects

_arr = None
_nf = None
_comp = False


def _init(path: str, nf: int, comp: bool = False) -> None:
    global _arr, _nf, _comp
    _arr = np.load(path, mmap_mode="r")
    _nf = nf
    _comp = comp


def _tiles(i: int) -> np.ndarray:
    """(4, nf) -- one feature vector per quadrant, kept separate."""
    img = np.asarray(_arr[i])
    out = np.zeros((4, _nf), dtype=np.float32)
    for k, (r, c) in enumerate(((0, 0), (0, TILE), (TILE, 0), (TILE, TILE))):
        out[k] = np.asarray(
            compute_features(img[r:r + TILE, c:c + TILE], otsu_min_sep=OTSU_MIN_SEP,
                             compartments=_comp),
            dtype=np.float32)
    return out


def _one(i: int) -> np.ndarray:
    return _tiles(i).astype(np.float64).mean(0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=19)
    ap.add_argument("--compartments", type=int, default=1,
                    help="append the compartment-resolved block (115 extra "
                         "features); the first 323 columns are unchanged")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N images only, for a trial")
    ap.add_argument("--out", default="")
    ap.add_argument("--per-tile", action="store_true",
                    help="keep the four tiles separate, shape (n, 4, nf). The "
                         "rank-1 entry normalises each tile within its plate and "
                         "only then averages, so the plate median and MAD are "
                         "estimated on 4x the rows and a tile with an artefact is "
                         "clipped before it can pull the image's average. Averaging "
                         "first, as the default does, cannot do either.")
    args = ap.parse_args()
    args.out = args.out or (OUT_TILES if args.per_tile else OUT)

    names = feature_names(compartments=bool(args.compartments))
    arr = np.load(IMG, mmap_mode="r")
    n = args.limit or len(arr)
    print(f"{len(arr)} images {arr.shape[1:]} -> {len(names)} features from "
          f"4x{TILE}px tiles; doing {n}", flush=True)
    del arr

    F = np.zeros((n, 4, len(names)) if args.per_tile else (n, len(names)),
                 dtype=np.float32)
    t0 = time.time()
    work = _tiles if args.per_tile else _one
    with mp.Pool(args.workers, initializer=_init, initargs=(IMG, len(names), bool(args.compartments))) as pool:
        for k, (i, f) in enumerate(zip(range(n),
                                       pool.imap(work, range(n), chunksize=args.chunk))):
            F[i] = f
            if (k + 1) % 2000 == 0:
                el = time.time() - t0
                print(f"  {k+1:,}/{n:,}  {el/60:.1f}min  "
                      f"ETA {el/(k+1)*(n-k-1)/60:.1f}min  "
                      f"({(k+1)/el:.1f} img/s)", flush=True)
    np.savez_compressed(args.out, features=F, feature_names=np.array(names),
                        tile=TILE, otsu_min_sep=OTSU_MIN_SEP)
    print(f"saved {args.out}  ({(time.time()-t0)/60:.1f} min)")
    G = F.reshape(-1, F.shape[-1])
    print(f"  finite {np.isfinite(G).all(1).mean():.4f}  "
          f"zero-variance cols {(G.std(0) < 1e-9).sum()}")


if __name__ == "__main__":
    main()
