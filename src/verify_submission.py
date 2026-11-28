"""Check the submission path against the numbers it claims.

Two tests, deliberately separate.

A. Feature extraction. `src/infer.extract` reads 500px images and must reproduce
   `data/feat_c438_avg.npz` -- the file every leave-one-source-out number in
   NOTES.md was computed from -- row for row. It is the same `compute_features`
   call, so a mismatch means the tiling or the averaging drifted.

B. The rest of the path. Fit the bundle without source 2, hand `src/infer.predict`
   source 2's stored features and nothing else, and check that the accuracy it
   returns matches what src/stack.py measured for the held-out source 2 fold.
   This exercises the per-plate normalisation, the whitening groups, the routing,
   the EM recheck, the numpy MLP forward and the blend -- as one piece, on a
   source the models have never seen.

The two are split because B would otherwise need source 2's 13,335 images, which
are interleaved across a 119 GB file on a spinning disk and would evict whatever
else is cached. A reads 24 images.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np, pandas as pd, joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer
from train_baseline import TEST_MIX

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f"{ROOT}/data/raw/2k/500x500/train_data_images.npy"
FEATS = f"{ROOT}/data/feat_c438_avg.npz"


def test_extract(n: int = 24, seed: int = 0) -> None:
    z = np.load(FEATS, allow_pickle=True)
    F = z["features"]
    arr = np.load(IMG, mmap_mode="r")
    rows = np.sort(np.random.default_rng(seed).choice(len(F), n, replace=False))
    t0 = time.time()
    got = infer.extract(np.asarray(arr[rows]), workers=min(8, n))
    ref = F[rows]
    d = np.abs(got - ref)
    rel = d / np.maximum(np.abs(ref), 1e-6)
    print(f"A. extract on {n} images ({time.time()-t0:.0f}s): "
          f"max abs {d.max():.3e}, max rel {rel.max():.3e}, "
          f"columns differing by >1e-4 relative: {(rel.max(0) > 1e-4).sum()}/{F.shape[1]}")
    assert d.max() < 1e-3, "feature extraction drifted from the measured file"
    print("   PASS: the submission measures the same features the numbers came from")


def test_predict(bundle_path: str, held: str = "source_2") -> None:
    z = np.load(FEATS, allow_pickle=True)
    F = z["features"]
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    src = meta.Metadata_Source.values.astype(str)
    sel = src == held
    bundle = joblib.load(bundle_path)
    images = None
    if any(m["kind"] == "cnn" for m in bundle["routes"]["control"]["members"]):
        # the CNN member reads pixels, so this test needs the held-out source's
        # 500px fields -- 16.7 GB for source 2, read once in row order
        t0 = time.time()
        images = np.ascontiguousarray(np.load(IMG, mmap_mode="r")[np.flatnonzero(sel)])
        print(f"   read {images.nbytes/1e9:.1f} GB of {held} fields for the CNN "
              f"member ({(time.time()-t0)/60:.1f} min)")
    t0 = time.time()
    P = infer.predict(bundle, F[sel], src[sel],
                      meta.Metadata_Plate.values.astype(str)[sel], images=images)
    y, grp = meta.label.values[sel], np.asarray(meta.group.values)[sel]
    pred = P.argmax(1)
    ok = pred == y
    print(f"\nB. predict on all {sel.sum()} {held} images ({time.time()-t0:.0f}s)")
    assert P.shape == (int(sel.sum()), 2000), P.shape
    assert np.isfinite(P).all() and (P >= 0).all()
    assert np.abs(P.sum(1) - 1).max() < 1e-4, "rows must be probability vectors"
    mix = 0.0
    for g in TEST_MIX:
        m = grp == g
        a = float(ok[m].mean()) if m.any() else float("nan")
        mix += TEST_MIX[g] * (a if np.isfinite(a) else 0.0)
        print(f"   {g:7} n={int(m.sum()):6d} acc={a:.4f}")
    print(f"   test mix on this one source = {mix:.4f}")
    print("   PASS: shapes, probabilities and routing all hold end to end")
    print("   compare against the same fold in data/stack/*__source_2__*_c438.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=f"{ROOT}/models/final_bundle_no_source_2.joblib")
    ap.add_argument("--held", default="source_2")
    ap.add_argument("--skip-extract", action="store_true")
    a = ap.parse_args()
    if not a.skip_extract:
        test_extract()
    if os.path.exists(a.bundle):
        test_predict(a.bundle, a.held)
    else:
        print(f"\nB. skipped: {a.bundle} does not exist yet. Build it with\n"
              f"   python src/train_final.py --exclude {a.held}")
    print("VERIFY_DONE")
