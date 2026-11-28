"""Extract handcrafted features for the train and negative-control arrays."""
from __future__ import annotations
import os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import compute_features, feature_names

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JOBS = {
    "train":   f"{ROOT}/data/raw/2k/200x200/final/train_data_images.npy",
    "negcons": f"{ROOT}/data/raw/negcons/200x200/negcons_train_data_images.npy",
}
CHUNK = 256
_arr = None
_path = None


def _init(path: str) -> None:
    global _arr, _path
    _path = path
    _arr = np.load(path, mmap_mode="r")


def _work(rng: tuple[int, int]) -> tuple[int, np.ndarray]:
    lo, hi = rng
    block = np.asarray(_arr[lo:hi])
    return lo, np.stack([compute_features(block[i]) for i in range(len(block))])


def run(name: str, path: str, nproc: int) -> None:
    arr = np.load(path, mmap_mode="r")
    n = len(arr)
    names = feature_names()
    out = np.zeros((n, len(names)), dtype=np.float32)
    ranges = [(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]
    t0 = time.time()
    done = 0
    with Pool(nproc, initializer=_init, initargs=(path,)) as pool:
        for lo, F in pool.imap_unordered(_work, ranges, chunksize=1):
            out[lo:lo + len(F)] = F
            done += len(F)
            if done % (CHUNK * 20) < CHUNK:
                el = time.time() - t0
                print(f"[{name}] {done}/{n} ({100*done/n:.1f}%) "
                      f"{el/60:.1f}min elapsed, ETA {el/done*(n-done)/60:.1f}min", flush=True)
    np.savez(f"{ROOT}/data/features_{name}.npz", features=out, feature_names=np.array(names))
    print(f"[{name}] saved -> data/features_{name}.npz  {out.shape}  "
          f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    nproc = int(os.environ.get("NPROC", "19"))
    for name, path in JOBS.items():
        run(name, path, nproc)
    print("ALL FEATURES DONE", flush=True)
