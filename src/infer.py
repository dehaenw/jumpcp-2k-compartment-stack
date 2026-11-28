"""The inference half of the submission: features, profiles, routing, blending.

Everything here is label-free, so it runs on the private test images exactly as it
ran on the public ones inside src/stack.py. It deliberately re-implements nothing:
the normalisation and whitening come from src/loso.py and the control-share check
from src/router.py, the same functions the leave-one-source-out numbers were
measured with.

The MLPs arrive as numpy arrays in the bundle written by src/train_final.py and run
through `stack.mlp_forward`, so the feature path needs no torch. The control route
also carries a 250px ResNet18, worth +0.0060 of leave-one-source-out test mix, and
that one member does need torch -- `src/cnn_predict.py` is imported lazily, only when
a bundle actually contains it, so a bundle without one still runs torch-free.
"""
from __future__ import annotations
import multiprocessing as mp
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import compute_features, feature_names
from loso import normalise, whiten
from router import control_share, UNSEEN_COUNTS
from stack import mlp_forward
from train_baseline import prep

N_CLASSES = 2000
TILE = 250
OTSU_MIN_SEP = 5.0
# 0.45. The threshold depends on the model whose posteriors the EM reads, and the
# blend is far better calibrated than the single LDA that src/router_test.py was
# measured with: under the blend, all 76 public target plates estimate at most
# 0.205 (99th percentile 0.132) while pooled compound plates estimate 0.736 to
# 0.920, so 0.45 sits in the middle of a wide gap. At 0.15, carried over from the
# LDA calibration, the recheck moved one real source-2 target plate and cost that
# source 0.011 test mix -- a guard doing net harm. See NOTES.md.
MAX_CONTROL_SHARE = 0.45

_arr = None


def _init(arr) -> None:
    global _arr
    _arr = arr


def _one(i: int) -> np.ndarray:
    img = np.asarray(_arr[i])
    acc = None
    for r, c in ((0, 0), (0, TILE), (TILE, 0), (TILE, TILE)):
        f = np.asarray(compute_features(img[r:r + TILE, c:c + TILE],
                                        otsu_min_sep=OTSU_MIN_SEP,
                                        compartments=True), dtype=np.float64)
        acc = f if acc is None else acc + f
    return (acc / 4.0).astype(np.float32)


def extract(images, workers: int | None = None, chunk: int = 16) -> np.ndarray:
    """(n, 438) features: four 250px tiles per 500px image, averaged."""
    n = len(images)
    nf = len(feature_names(compartments=True))
    out = np.zeros((n, nf), np.float32)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        _init(images)
        for i in range(n):
            out[i] = _one(i)
        return out
    with mp.Pool(workers, initializer=_init, initargs=(images,)) as pool:
        for i, f in zip(range(n), pool.imap(_one, range(n), chunksize=chunk)):
            out[i] = f
    return out


def plate_key(source: np.ndarray, plate: np.ndarray) -> np.ndarray:
    return np.char.add(np.char.add(source.astype(str), "/"), plate.astype(str))


def route_by_count(pk: np.ndarray, min_images: int):
    _, inv, cnt = np.unique(pk, return_inverse=True, return_counts=True)
    odd = int(np.isin(cnt, list(UNSEEN_COUNTS)).sum())
    return cnt[inv] >= min_images, odd


def base_matrices(F: np.ndarray, names, pk: np.ndarray):
    """The two plate-level matrices. Only the whitening depends on the routing."""
    X = prep(F.astype(np.float32), list(names))
    X[~np.isfinite(X)] = 0.0
    return normalise(X, pk, "center"), normalise(X, pk, "rz-reg")


def member_probs(members, mats: dict, rows: np.ndarray, classes: np.ndarray,
                 extra: tuple | None = None):
    """Equal-weight average of one route's members, in that route's class space.

    `extra` is (probabilities, classes) for a member that does not read a feature
    matrix -- the CNN, which reads pixels. It counts as one member, so passing it is
    what makes the blend the seven-member one the 0.3317 was measured with rather
    than the six-member one at 0.3244.
    """
    feats = [m for m in members if m["kind"] in ("sk", "mlp")]
    acc = np.zeros((int(rows.sum()), len(classes)), np.float32)
    pos = {c: i for i, c in enumerate(classes)}
    n = len(feats) + (extra is not None)
    for m in feats:
        X = mats[m["input"]][rows]
        if m["kind"] == "sk":
            P = m["model"].predict_proba(X).astype(np.float32)
            cls = m["model"].classes_
        else:
            P = None
            for w in m["weights"]:
                lg = mlp_forward(w, X)
                e = np.exp(lg - lg.max(1, keepdims=True))
                p = (e / e.sum(1, keepdims=True)).astype(np.float32)
                P = p if P is None else P + p
            P = P / len(m["weights"])
            cls = m["weights"][0]["classes"]
        idx = [pos[c] for c in cls]
        acc[:, idx] += P
    if extra is not None:
        P, cls = extra
        acc[:, [pos[c] for c in cls]] += P
    return acc / max(n, 1)


def cnn_member(spec: dict, images, rows: np.ndarray, pk: np.ndarray,
               verbose: bool = True) -> tuple:
    """The control-route CNN's probabilities on `rows`, and its classes.

    Per-plate BatchNorm re-estimation and the per-plate pixel percentiles are both
    computed from the unlabelled test images, which is what the leave-one-source-out
    measurement did for each held-out source. Logits are averaged over all four
    native 250px quadrants of the field; see src/cnn_predict.py for why that differs
    from the one cached quadrant the measurement read, and src/verify_cnn.py for what
    the difference is worth.
    """
    import torch
    from cnn_predict import FieldQuadrants, Net, probs, tile_stats
    classes = np.asarray(spec["classes"])
    net = Net(len(classes), spec.get("d_emb", 256))
    net.load_state_dict({k: torch.as_tensor(v) for k, v in spec["state"].items()})
    net.eval()
    tsrc = FieldQuadrants(images)
    if verbose:
        print(f"cnn: {len(rows)} control-route images, {tsrc.n_tiles} tiles each, "
              f"per-plate BatchNorm", file=sys.stderr)
    centre, scale = tile_stats(tsrc, pk)
    return probs(net, tsrc, rows, pk[rows], centre, scale, len(classes),
                 tiles=spec.get("tiles", 4),
                 adapt_tiles=spec.get("adapt_tiles", 1)), classes


def predict(bundle: dict, F: np.ndarray, source: np.ndarray, plate: np.ndarray,
            images=None, verbose: bool = True) -> np.ndarray:
    """(N, 2000) float32 probabilities in the order of the input rows.

    `images` is required when the bundle carries a CNN member, and is the raw 500px
    fields in the same row order as `F`. Scoring without it would silently drop a
    member and stop being the thing that was measured, so it raises instead.
    """
    pk = plate_key(source, plate)
    Zc, Zrz = base_matrices(F, bundle["feature_names"], pk)
    tgt, odd = route_by_count(pk, bundle["tgt_min_images"])
    if odd and verbose:
        print(f"WARNING: {odd} plates have an image count never seen in the public "
              "data; their layout is a guess", file=sys.stderr)

    tr, cr = bundle["routes"]["target"], bundle["routes"]["control"]
    cnn = next((m for m in cr["members"] if m["kind"] == "cnn"), None)
    if cnn is not None and images is None:
        raise ValueError("this bundle carries a CNN member on the control route, so "
                         "predict() needs the raw 500px images; without them the "
                         "blend would quietly lose a member")
    tcls = np.asarray(tr["classes"])
    is_ctrl = np.isin(tcls, bundle["control_classes"])
    prior = float(bundle["target_control_prior"])

    def mats_for(t):
        return {"Z": Zc, "W": whiten(Zrz, np.char.add(source.astype(str),
                                                      t.astype(str)),
                                     bundle["shrink"])}

    # a large plate that the 301-class model reads as mostly controls is really a
    # compound plate; moving it changes the whitening groups, so this iterates
    while tgt.any():
        P = member_probs(tr["members"], mats_for(tgt), tgt, tcls)
        rows = np.flatnonzero(tgt)
        groups = pd.Series(np.arange(len(rows))).groupby(pk[rows]).indices
        out = [rows[i] for i in groups.values()
               if control_share(P[i], is_ctrl, prior) > MAX_CONTROL_SHARE]
        if not out:
            break
        moved = np.concatenate(out)
        tgt = tgt.copy()
        tgt[moved] = False
        if verbose:
            print(f"router: {len(out)} large plates read as control plates "
                  f"({len(moved)} images), sent to the 8-class model",
                  file=sys.stderr)

    mats = mats_for(tgt)
    out = np.zeros((len(F), N_CLASSES), np.float32)
    if tgt.any():
        out[np.ix_(tgt, tcls)] = member_probs(tr["members"], mats, tgt, tcls)
    if (~tgt).any():
        ccls = np.asarray(cr["classes"])
        extra = None
        if cnn is not None:
            extra = cnn_member(cnn, images, np.flatnonzero(~tgt), pk, verbose)
        out[np.ix_(~tgt, ccls)] = member_probs(cr["members"], mats, ~tgt, ccls, extra)
    out += 1e-6
    return out / out.sum(1, keepdims=True)
