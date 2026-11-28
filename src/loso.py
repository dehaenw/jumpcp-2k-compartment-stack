"""Leave-one-source-out evaluation -- the internal metric that tracks the leaderboard.

Measured from the rank-1 entry's published numbers, a single source-2 holdout
overstates the leaderboard by 0.07-0.12 while the mean over all nine public
sources overstates it by 0.04, because source 2 is the easiest public source.
Every number this project quoted before was a source-2 number.

This also re-tests two normalisation choices that were rejected earlier on
unregularised evidence:

  --norm rz       per-plate median/MAD, no regulariser (measured catastrophic)
  --norm rz-reg   mad + 1e-3*|med| + 1e-6, as the rank-1 entry uses
  --whiten ...    per-group covariance whitening with shrinkage, which that
                  entry's own ablation puts at +0.035 test mix

Nothing here uses labels for normalisation, so test plates go through exactly
the same steps a submission would apply inside adapt().
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import prep, TEST_MIX

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TGT_MIN_IMAGES = 250
CLIP = 20.0


def _groups(keys: np.ndarray):
    return pd.Series(np.arange(len(keys))).groupby(keys).indices.values()


def normalise(F: np.ndarray, plate_key: np.ndarray, mode: str) -> np.ndarray:
    """Per-plate centring or robust z-score. Label-free."""
    Z = np.zeros_like(F)
    for idx in _groups(plate_key):
        med = np.median(F[idx], 0)
        if mode == "center":
            Z[idx] = F[idx] - med
            continue
        mad = 1.4826 * np.median(np.abs(F[idx] - med), 0)
        den = mad if mode == "rz" else mad + 1e-3 * np.abs(med) + 1e-6
        Z[idx] = (F[idx] - med) / np.where(den > 1e-12, den, 1.0)
    return np.clip(Z, -CLIP, CLIP)


def whiten(Z: np.ndarray, group_key: np.ndarray, shrink: float,
           floor: float = 0.0) -> np.ndarray:
    """Whiten each group with its own shrunk covariance. Label-free.

    `floor` clamps every eigenvalue at that fraction of the group's mean
    eigenvalue before the inverse square root. It is a no-op at the shrinkages
    worth using and is kept only so that is on the record: measured at 0.01,
    0.03 and 0.1 the LOSO test mix moves 0.2679 -> 0.2679 -> 0.2677, because
    `shrink` already floors every eigenvalue at shrink * mean.

    It was added to explain two collapses -- source 8 scores 0.004 on target
    plates whitened and 0.093 unwhitened, source 3 scores 0.082 on whitened
    control images and 0.431 unwhitened -- on the theory that a singular group
    covariance was amplifying noise. That theory is wrong. Every group does have
    3 to 66 exactly constant features (66 in source 15, which has no RNA
    channel), but after shrinkage the whitened features are well behaved in
    every group: rms 0.56-0.67 and 99.9th percentile 4.6-5.9 throughout. What
    actually happens is that whitening divides by the *total* within-group
    covariance, which contains the between-compound variance that is the
    signal, so a group whose classes separate well has that separation scaled
    away. No label-free covariance estimate avoids this.
    """
    W = np.zeros_like(Z)
    for idx in _groups(group_key):
        if len(idx) < 2:
            continue
        X = Z[idx] - Z[idx].mean(0)
        C = np.cov(X.T)
        C = (1 - shrink) * C + shrink * np.eye(len(C)) * np.trace(C) / len(C)
        w, V = np.linalg.eigh(C)
        w = np.maximum(w, max(1e-8, floor * float(np.mean(w))) if floor > 0 else 1e-8)
        W[idx] = X @ (V / np.sqrt(w)) @ V.T
    return W


def tile_normalise(F: np.ndarray, plate_key: np.ndarray, mode: str) -> np.ndarray:
    """Normalise then average, for features kept per tile: (n, tiles, nf) -> (n, nf).

    The plate's median and MAD are estimated over every tile of every image on
    the plate rather than over the image averages, and the clip at +-20 lands on
    each tile, so one quadrant full of debris is bounded before it can move the
    image's profile. A 2-D input is passed straight through, so nothing changes
    for the averaged feature file.
    """
    if F.ndim == 2:
        return normalise(F, plate_key, mode)
    n, t, nf = F.shape
    Z = normalise(F.reshape(-1, nf), np.repeat(plate_key, t), mode)
    return Z.reshape(n, t, nf).mean(1)


def lda():
    return LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=f"{ROOT}/data/features_train_500.npz")
    ap.add_argument("--norm", choices=("center", "rz", "rz-reg"), default="rz-reg")
    ap.add_argument("--whiten", choices=("none", "source", "source-layout"),
                    default="source-layout")
    ap.add_argument("--shrink", type=float, default=0.2)
    ap.add_argument("--eig-floor", type=float, default=0.0,
                    help="clamp whitening eigenvalues at this fraction of the "
                         "group mean; guards small groups (see whiten)")
    ap.add_argument("--split-prep", action="store_true",
                    help="use centred features for the 8-class control model and "
                         "whitened features for the 301-class target model. The 500px "
                         "ablation shows whitening lifts TARGET (0.067 -> 0.081) while "
                         "costing POSCON (0.610 -> 0.573), and routing already sends the "
                         "two to different models, so each can take the preprocessing "
                         "that suits it.")
    ap.add_argument("--route", choices=("poscon8", "none"), default="poscon8",
                    help="poscon8: off target plates predict only the 8 controls; "
                         "none: one 301-class model everywhere")
    ap.add_argument("--log1p", type=int, default=1, help="variance-stabilise first")
    ap.add_argument("--sources", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()

    z = np.load(args.feats, allow_pickle=True)
    F = z["features"].astype(np.float32)
    names = [str(x) for x in z["feature_names"]]
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    assert len(F) == len(meta), "features and metadata must be row-aligned"
    if args.log1p:
        shp = F.shape
        F = prep(F.reshape(-1, shp[-1]), names).reshape(shp)
    F[~np.isfinite(F)] = 0.0

    src = meta.Metadata_Source.values.astype(str)
    plate_key = np.char.add(np.char.add(src, "/"), meta.Metadata_Plate.values.astype(str))
    y = meta.label.values
    grp = meta.group.values
    uniq, inv, cnt = np.unique(plate_key, return_inverse=True, return_counts=True)
    tgt = cnt[inv] >= TGT_MIN_IMAGES
    print(f"{len(F)} images, {len(uniq)} plates, {tgt.sum()} on target plates "
          f"(>= {TGT_MIN_IMAGES} images)")

    gk_layout = np.char.add(src, tgt.astype(str))
    if args.split_prep:
        # each route takes what the 500px ablation measured best for it: plain
        # per-plate centring for the controls (POSCON 0.613, against 0.573-0.577 with
        # whitening) and regularised robust z plus shrunk whitening for the target
        # plates (TARGET 0.081, against 0.067-0.071 without)
        Z = tile_normalise(F, plate_key, "center")
        W = whiten(tile_normalise(F, plate_key, "rz-reg"), gk_layout, args.shrink,
                   args.eig_floor)
        print("split-prep: controls <- centre, target plates <- rz-reg + whitening")
    else:
        Z = tile_normalise(F, plate_key, args.norm)
        if args.whiten == "none":
            W = Z
        else:
            gk = src if args.whiten == "source" else gk_layout
            W = whiten(Z, gk, args.shrink, args.eig_floor)
    # X_for[True] feeds the target-plate model, X_for[False] the control model
    X_for = {True: W, False: Z if args.split_prep else W}
    print(f"norm={args.norm} whiten={args.whiten}(shrink={args.shrink}) "
          f"route={args.route}  ({time.time()-t0:.0f}s)", flush=True)

    poscon = (grp == "poscon").values if hasattr(grp, "values") else (grp == "poscon")
    rows = {}
    todo = args.sources.split(",") if args.sources else sorted(set(src))
    for s in todo:
        te = src == s
        tr = ~te
        pred = np.full(len(F), -1)
        if args.route == "none":
            a = tr & (grp != "rest")
            m = lda().fit(W[a], y[a])
            pred[te] = m.classes_[m.predict_proba(W[te]).argmax(1)]
        else:
            jobs = [(True, tgt, tr & tgt), (False, ~tgt, tr & ~tgt & poscon)]
            for on_tgt, layout, a in jobs:
                b = te & layout
                if not b.any() or not a.any():
                    continue
                X = X_for[on_tgt]
                m = lda().fit(X[a], y[a])
                pred[b] = m.classes_[m.predict_proba(X[b]).argmax(1)]
        ok = pred == y
        r = {g: (float(ok[te & (grp == g)].mean()) if (te & (grp == g)).any() else np.nan)
             for g in TEST_MIX}
        r["test_mix"] = sum(TEST_MIX[g] * r[g] for g in TEST_MIX if np.isfinite(r[g]))
        r["n"] = int(te.sum())
        rows[s] = r
        print(f"  {s:11} poscon={r['poscon']:.3f} target={r['target']:.3f} "
              f"rest={r['rest']:.3f}  test_mix={r['test_mix']:.3f}", flush=True)

    d = pd.DataFrame(rows).T
    mean = {g: float(np.nanmean(d[g].values)) for g in TEST_MIX}
    # the test mix needs a value for every subset; sources without target plates
    # get the mean over the sources that have them, as the rank-1 entry does
    mix = sum(TEST_MIX[g] * mean[g] for g in TEST_MIX)
    print(f"\nMEAN over {len(d)} sources: poscon={mean['poscon']:.3f} "
          f"target={mean['target']:.3f} rest={mean['rest']:.3f}")
    print(f"LOSO test-mix = {mix:.4f}   (rank-1 entry: 0.316 lda / 0.323 ens, "
          f"leaderboard 0.282)")
    print(f"range {d.test_mix.min():.3f} ({d.test_mix.idxmin()}) to "
          f"{d.test_mix.max():.3f} ({d.test_mix.idxmax()})")
    fl = f"-fl{args.eig_floor}" if args.eig_floor else ""
    stem = (f"split-sh{args.shrink}{fl}" if args.split_prep
            else f"{args.norm}_{args.whiten}" + (f"-sh{args.shrink}{fl}"
                                                 if args.whiten != "none" else ""))
    out = f"{ROOT}/data/loso_{stem}_{args.route}{args.tag}.json"
    json.dump({"mean": mean, "loso_test_mix": mix,
               "per_source": {k: {kk: (None if not np.isfinite(vv) else vv)
                                  for kk, vv in v.items()} for k, v in rows.items()},
               "args": vars(args)}, open(out, "w"), indent=1)
    print(f"saved {os.path.relpath(out, ROOT)}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
