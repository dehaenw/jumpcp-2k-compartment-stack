"""Which normalisation actually helps transfer to an unseen source?

Two fast proxy tasks, both trained on the 8 training sources and tested on
source 2:
  POSCON  8-way   (36% of the private test set)
  TARGET  293-way, restricted to target-plate images (55% of the test set)
Classifier is shrinkage LDA throughout, so only the representation varies.
"""
from __future__ import annotations
import sys, os, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import ControlNormalizer, SourceSphering
from plate_prior import infer_target_plates
from train_baseline import prep, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def robust_z(X, keys, ref_X=None, ref_keys=None, center=True, scale=True):
    """Robust z-score per group in `keys`, statistics from ref_* if given."""
    out = X.astype(np.float32).copy()
    rX = X if ref_X is None else ref_X
    rK = keys if ref_keys is None else ref_keys
    gl = {}
    med_g = np.median(rX, 0); mad_g = np.median(np.abs(rX - med_g), 0) * 1.4826
    for k in np.unique(rK):
        s = rK == k
        if s.sum() >= 8:
            m = np.median(rX[s], 0)
            gl[k] = (m, np.median(np.abs(rX[s] - m), 0) * 1.4826)
    for k in np.unique(keys):
        s = keys == k
        m, d = gl.get(k, (med_g, mad_g))
        if center: out[s] = out[s] - m
        if scale:  out[s] = out[s] / np.where(d > 1e-6, d, 1.0)
    out[~np.isfinite(out)] = 0.0
    return np.clip(out, -50, 50)


def main() -> None:
    ft = np.load(f"{ROOT}/data/features_train.npz", allow_pickle=True)
    fn = np.load(f"{ROOT}/data/features_negcons.npz", allow_pickle=True)
    names = [str(x) for x in ft["feature_names"]]
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    ncz = np.load(f"{ROOT}/data/raw/negcons/200x200/negcons_train_data_metadata.npz",
                  allow_pickle=True)
    ncm = pd.DataFrame({"s": ncz["source_id"], "b": ncz["batch_id"], "p": ncz["plate_id"]})
    X = prep(ft["features"], names); XN = prep(fn["features"], names)

    src = meta.Metadata_Source.values
    pkey = np.array([f"{a}|{b}|{c}" for a, b, c in
                     zip(src, meta.Metadata_Batch.values, meta.Metadata_Plate.values)])
    nkey = np.array([f"{a}|{b}|{c}" for a, b, c in zip(ncm.s, ncm.b, ncm.p)])
    nsrc = ncm.s.values
    y, grp = meta.label.values, meta.group.values
    itp = np.zeros(len(meta), bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)

    schemes = {
        "raw (global z)":            lambda: X.copy(),
        "per-source z (controls)":   lambda: robust_z(X, src, XN, nsrc),
        "per-plate center (ctrl)":   lambda: robust_z(X, pkey, XN, nkey, scale=False),
        "per-plate z (controls)":    lambda: robust_z(X, pkey, XN, nkey),
        "per-plate center (allwell)": lambda: robust_z(X, pkey, scale=False),
        "per-plate z (allwells)":    lambda: robust_z(X, pkey),
        "per-source z (allwells)":   lambda: robust_z(X, src),
    }

    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    tasks = {
        "POSCON 8-way": (grp == "poscon"),
        "TARGET 293-way (target plates)": itp & (grp == "target"),
    }
    print(f"{'scheme':<28}" + "".join(f"{t:>34}" for t in tasks))
    for sname, fn_ in schemes.items():
        Z = fn_()
        row = f"{sname:<28}"
        for tname, tmask in tasks.items():
            tr = tmask & (src != VAL_SOURCE); va = tmask & (src == VAL_SOURCE)
            mu, sd = Z[tr].mean(0), Z[tr].std(0); sd = np.where(sd > 1e-6, sd, 1.0)
            A, B = (Z[tr] - mu) / sd, (Z[va] - mu) / sd
            m = LDA(solver="eigen", shrinkage="auto").fit(A, y[tr])
            acc = float((m.predict(B) == y[va]).mean())
            nc = len(np.unique(y[tr]))
            row += f"{acc:>20.4f} (1/{nc}={1/nc:.4f})"
        print(row, flush=True)


if __name__ == "__main__":
    main()
