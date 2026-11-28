"""One molecular feature layout shared by pretraining and the challenge heads.

Transferring a pretrained molecule encoder only works if the input vector means
the same thing in both places, so the column selection and the standardisation
statistics are fitted once during pretraining, saved, and replayed here.
"""
from __future__ import annotations
import os
import numpy as np

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIGSET = f"{ROOT}/data/mol_bigset.npz"


def raw_blocks(jcp_wanted=None):
    """(jcp, X) with X = [log1p(ECFP6 counts) | signed log1p(RDKit descriptors)]."""
    z = np.load(BIGSET, allow_pickle=True)
    jcp = np.array([str(x) for x in z["jcp"]])
    e = np.log1p(z["ecfp"].astype(np.float32))
    d = z["descriptors"].astype(np.float32)
    d = np.sign(d) * np.log1p(np.abs(d))
    col_med = np.nanmedian(np.where(np.isfinite(d), d, np.nan), axis=0)
    bad = ~np.isfinite(d)
    d[bad] = np.take(col_med, np.where(bad)[1])
    X = np.hstack([e, d])
    if jcp_wanted is not None:
        pos = {j: i for i, j in enumerate(jcp)}
        missing = [j for j in jcp_wanted if j not in pos]
        if missing:
            raise KeyError(f"{len(missing)} compounds absent from the big set, "
                           f"e.g. {missing[:5]}")
        idx = np.array([pos[j] for j in jcp_wanted])
        jcp, X = jcp[idx], X[idx]
    return jcp, X


def fit_spec(X: np.ndarray, rows: np.ndarray) -> dict:
    """Column selection and standardisation, fitted on `rows` only."""
    sd = X[rows].std(0)
    keep = sd > 1e-6
    mu = X[rows][:, keep].mean(0)
    sdk = X[rows][:, keep].std(0)
    return {"keep": keep, "mu": mu, "sd": np.where(sdk > 1e-6, sdk, 1.0)}


def apply_spec(X: np.ndarray, spec) -> np.ndarray:
    return ((X[:, spec["keep"]] - spec["mu"]) / spec["sd"]).astype(np.float32)


def features_for(jcp_wanted, spec) -> np.ndarray:
    _, X = raw_blocks(jcp_wanted)
    return apply_spec(X, spec)
