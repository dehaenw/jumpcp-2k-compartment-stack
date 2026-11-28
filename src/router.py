"""Decide which model each plate goes to, when plate layouts are unknown.

The feature path's whole gain over a single 301-class model comes from routing:
images on plates with fewer than 250 images predict only the 8 positive controls,
images on larger plates predict the 301 compounds that appear on JUMP-Target
plates. At 500px that routing is worth +0.039 LOSO test mix.

The threshold is read off the public data, where compound plates hold at most 202
images and target plates at least 314, so anything in between never occurs and the
rule looks safe. It is not safe on the private sources, whose plate sizes nobody
has seen: a large compound plate sent to the 301-class model loses nearly all of
its accuracy, because that model's label space barely contains the controls it
should be predicting.

This module adds the second, content-based check the rank-1 entry uses. Run the
301-class model on a large plate, ask it what share of the plate is positive
controls, and if that share is implausibly high, send the plate to the 8-class
model after all. The share is estimated by EM on the model's own class
probabilities, which needs no labels:

    for each image, a = P(controls) / prior,  b = P(not controls) / (1 - prior)
    share <- mean over images of  share*a / (share*a + (1-share)*b)

and the fixed point is the maximum-likelihood mixing weight of the two class
groups under the model's posterior. On a target plate the true share is about
8/301 = 0.027; on a compound plate it is about 0.8. A threshold of 0.2 separates
them with room on both sides.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

TGT_MIN_IMAGES = 250
# 0.15, not the 0.2 the rank-1 entry uses. Measured on 141 simulated large control
# plates (ten public compound plates pooled) and the 76 real public target plates:
# real target plates estimate at most 0.077, so 0.15 keeps about a factor of two of
# margin against the error that matters -- sending a real target plate to the
# 8-class model takes its label space from 301 to 8 -- while catching 79% of the
# simulated plates against 73% at 0.2. See src/router_test.py.
# This value is calibrated for a single shrinkage LDA, which is what
# src/router_test.py measures. The submitted stack uses a better-calibrated blend
# and therefore a different threshold; see MAX_CONTROL_SHARE in src/infer.py.
MAX_CONTROL_SHARE = 0.15
# plate sizes between the largest public compound plate and the smallest public
# target plate: never seen, so the count rule is a guess there
UNSEEN_COUNTS = range(203, 314)


def control_share(P: np.ndarray, is_ctrl: np.ndarray, prior: float,
                  iters: int = 200) -> float:
    """EM estimate of the share of one plate's images that are positive controls."""
    a = P[:, is_ctrl].sum(1) / max(prior, 1e-12)
    b = P[:, ~is_ctrl].sum(1) / max(1 - prior, 1e-12)
    share = 0.5
    for _ in range(iters):
        share = float(np.mean(share * a / (share * a + (1 - share) * b + 1e-300)))
    return share


def route(plate_key: np.ndarray, min_images: int = TGT_MIN_IMAGES):
    """Boolean mask: True where the image sits on a presumed target plate."""
    _, inv, cnt = np.unique(plate_key, return_inverse=True, return_counts=True)
    n = cnt[inv]
    odd = int(np.isin(cnt, list(UNSEEN_COUNTS)).sum())
    return n >= min_images, odd


def recheck(tgt: np.ndarray, plate_key: np.ndarray, probs_fn, classes: np.ndarray,
            control_classes: np.ndarray, prior: float,
            max_share: float = MAX_CONTROL_SHARE, verbose: bool = True):
    """Move large plates that look like control plates onto the 8-class model.

    `probs_fn(mask) -> (n, len(classes))` is the target model's posterior for the
    images selected by `mask`; it is a callback because whitening is estimated per
    (source, layout) group and so has to be recomputed every time the layout
    assignment changes. Iterates until no plate moves.
    """
    is_ctrl = np.isin(classes, control_classes)
    tgt = tgt.copy()
    moved_total = 0
    while tgt.any():
        P = probs_fn(tgt)
        rows = np.flatnonzero(tgt)
        groups = pd.Series(np.arange(len(rows))).groupby(plate_key[rows]).indices
        out = [rows[i] for i in groups.values()
               if control_share(P[i], is_ctrl, prior) > max_share]
        if not out:
            break
        idx = np.concatenate(out)
        tgt[idx] = False
        moved_total += len(out)
        if verbose:
            print(f"router: {len(out)} large plates look like control plates "
                  f"({len(idx)} images), sent to the 8-class model")
    return tgt, moved_total


def _selfcheck() -> None:
    """A plate that is 30% confidently controls must be estimated at 30%."""
    P = np.full((400, 4), 0.005)
    P[:120, 0] = 0.985
    P[120:, 2] = 0.985
    s = control_share(P, np.array([True, True, False, False]), 0.5)
    assert abs(s - 0.3) < 0.01, s
    # and a pure target plate must come out near zero
    Q = np.full((300, 4), 0.005)
    Q[:, 2] = 0.985
    assert control_share(Q, np.array([True, True, False, False]), 0.5) < 0.02
    print("router self-check passed")


if __name__ == "__main__":
    _selfcheck()
