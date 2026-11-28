"""Per-compound consensus phenotypes from the 115k-compound JUMP profile table.

Pipeline, in the order the feature-path ablations said it should be:

  1. drop the sources that may not be trained on -- the challenge's held-out
     test sources and our own validation source;
  2. per-plate median centring, no scaling (src/norm_ablation.py measured that
     per-plate scaling is actively harmful and whitening worse);
  3. average a compound's wells into one consensus profile, which also averages
     away source-specific noise;
  4. PCA to a compact target for the molecule encoder to predict.

The output is the phenotype side of the molecule/phenotype alignment: one vector
per compound, for ~115k compounds instead of the challenge's 2,000.
"""
from __future__ import annotations
import os
import argparse, time
import numpy as np, pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROFILES = f"{ROOT}/data/raw/cpg0016/profiles.parquet"
OUT = f"{ROOT}/data/pheno_consensus.npz"
META_COLS = ["Metadata_Source", "Metadata_Plate", "Metadata_Well", "Metadata_JCP2022"]

# source_2 is our held-out validation source; 4, 6, 9 and 13 are the challenge's
# private test sources. Training the molecule encoder on any of them would leak.
FORBIDDEN = ("source_2", "source_4", "source_6", "source_9", "source_13")
COL_CHUNK = 400


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-comp", type=int, default=256)
    ap.add_argument("--min-wells", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()

    pf = pq.ParquetFile(PROFILES)
    names = list(pf.schema_arrow.names)
    feat = [c for c in names if c not in META_COLS]
    print(f"{pf.metadata.num_rows:,} wells x {len(feat):,} features", flush=True)

    meta = pf.read(columns=META_COLS).to_pandas()
    keep = ~meta.Metadata_Source.isin(FORBIDDEN).values
    print(f"allowed sources keep {keep.sum():,} of {len(meta):,} wells "
          f"({meta[keep].Metadata_JCP2022.nunique():,} compounds); "
          f"excluded {sorted(set(meta.Metadata_Source[~keep]))}", flush=True)
    meta = meta[keep].reset_index(drop=True)

    # ---- load features for the kept wells, in column blocks, as float32 ------
    X = np.empty((keep.sum(), len(feat)), dtype=np.float32)
    for i in range(0, len(feat), COL_CHUNK):
        block = feat[i:i + COL_CHUNK]
        arr = pf.read(columns=block).to_pandas().to_numpy(dtype=np.float32)
        X[:, i:i + len(block)] = arr[keep]
        del arr
        print(f"  loaded {min(i+COL_CHUNK, len(feat)):,}/{len(feat):,} columns "
              f"({(time.time()-t0)/60:.1f}min)", flush=True)

    # ---- drop unusable features, fill the rest ------------------------------
    # mark every non-finite cell as NaN in place, so nothing is copied: X is
    # ~7 GB and a np.where() over it would double that
    n_bad = 0
    for i in range(0, X.shape[1], COL_CHUNK):
        sl = X[:, i:i + COL_CHUNK]
        m = ~np.isfinite(sl)
        n_bad += int(m.sum())
        sl[m] = np.nan
    frac = 1.0 - np.isnan(X).mean(0)
    good = frac > 0.98
    print(f"features with >98% finite values: {good.sum():,}/{len(feat):,}")
    X = X[:, good]
    feat = [c for c, g in zip(feat, good) if g]
    med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0.0
    fill = np.isnan(X)
    X[fill] = np.take(med, np.where(fill)[1])
    print(f"filled {int(fill.sum()):,} missing cells of {n_bad:,} non-finite "
          f"({100*fill.mean():.3f}% of the kept block)")
    del fill

    # ---- per-plate median centring -----------------------------------------
    key = (meta.Metadata_Source + "\x00" + meta.Metadata_Plate).values
    order = np.argsort(key, kind="stable")
    uniq, starts = np.unique(key[order], return_index=True)
    bounds = np.append(starts, len(order))
    for i in range(len(uniq)):
        idx = order[bounds[i]:bounds[i + 1]]
        X[idx] -= np.median(X[idx], axis=0)
    print(f"centred {len(uniq):,} plates  ({(time.time()-t0)/60:.1f}min)", flush=True)

    sd = X.std(0)
    live = sd > 1e-6
    X = X[:, live] / sd[live]
    feat = [c for c, g in zip(feat, live) if g]
    print(f"{X.shape[1]:,} live features after centring")

    # ---- consensus per compound --------------------------------------------
    jcp = meta.Metadata_JCP2022.values
    uj, inv, cnt = np.unique(jcp, return_inverse=True, return_counts=True)
    C = np.zeros((len(uj), X.shape[1]), dtype=np.float32)
    np.add.at(C, inv, X)
    C /= cnt[:, None]
    sel = cnt >= args.min_wells
    C, uj, cnt = C[sel], uj[sel], cnt[sel]
    print(f"consensus profiles: {C.shape}  wells/compound median {int(np.median(cnt))}")
    del X

    # ---- PCA ----------------------------------------------------------------
    # PCA through the d x d Gram matrix rather than an SVD of the 115k x ~3.5k
    # matrix: the economy SVD is ~1e15 flops, the eigendecomposition is seconds
    mu = C.mean(0)
    Cc = C - mu
    G = (Cc.T @ Cc) / max(len(Cc) - 1, 1)
    w, V = np.linalg.eigh(G)
    k = int(min(args.n_comp, (w > 1e-9).sum()))
    top = np.argsort(w)[::-1][:k]
    comp = np.ascontiguousarray(V[:, top].T)         # k x d
    Z = (Cc @ comp.T).astype(np.float32)
    zsd = Z.std(0, keepdims=True)
    Z /= np.where(zsd > 1e-9, zsd, 1.0)
    var = float(w[top].sum() / w[w > 0].sum())
    print(f"PCA to {k} dims keeps {100*var:.1f}% of the variance")
    np.savez_compressed(args.out, jcp=uj, Z=Z, n_wells=cnt,
                        components=comp.astype(np.float32), mean=mu,
                        feature_names=np.array(feat), var_explained=var,
                        excluded_sources=np.array(FORBIDDEN))
    print(f"saved {args.out}  ({(time.time()-t0)/60:.1f} min total)")


if __name__ == "__main__":
    main()
