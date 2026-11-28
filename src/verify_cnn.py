"""Check src/cnn_predict.py against the code the CNN's numbers were measured with.

The CNN is the one member of the submission that is not run by the same function in
both places: src/stack_cnn.py predicts through src/train_cnn.py's helpers, which pull
in a torch Dataset and the molecular head, and the container runs src/cnn_predict.py
instead. Every reimplementation in this project so far has drifted -- a tanh GELU
against torch's erf, and a router threshold calibrated against the wrong model --
and neither had a local symptom. So:

A. Drift. Same weights, same rows, same per-plate statistics, same cached tiles, on
   the CPU in float32 so neither path is using bfloat16: train_cnn.adabn_predict and
   cnn_predict.adabn_logits must agree to 1e-4.

B. What the two deliberate differences cost. The measurement read one cached 250px
   quadrant per field and per-plate percentiles from a file; the submission crops all
   four quadrants from the 500px field and recomputes the percentiles from the test
   images. Both are scored on held-out source 2 with a CNN that never saw it, so the
   comparison is like for like.

C. bfloat16 against float32. The measurement ran on the GPU under autocast and the
   container runs on the CPU in float32. That is a numerical difference in the same
   family as the GELU bug, so it is measured rather than assumed.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnn_predict as cp
from loso import TGT_MIN_IMAGES
from stack_cnn import IMG as TILES, pixel_norm

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIELDS = f"{ROOT}/data/raw/2k/500x500/train_data_images.npy"
CACHE = f"{ROOT}/data/stack"


def load_net(path: str) -> tuple:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = cp.Net(len(ck["classes"]), ck["d_emb"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net, np.asarray(ck["classes"]), ck


def context(held: str):
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    src = meta.Metadata_Source.values.astype(str)
    plate = np.char.add(np.char.add(src, "/"), meta.Metadata_Plate.values.astype(str))
    y, grp = meta.label.values, np.asarray(meta.group.values)
    _, inv, cnt = np.unique(plate, return_inverse=True, return_counts=True)
    tgt = cnt[inv] >= TGT_MIN_IMAGES
    C, S = pixel_norm(meta)
    rows = np.flatnonzero((src == held) & ~tgt)
    return meta, plate, y, grp, tgt, C, S, rows


def test_drift(net, classes, plate, C, S, rows) -> None:
    """A. the two prediction paths, on the CPU in float32, must agree."""
    from train_cnn import adabn_predict, bn_snapshot
    from concurrent.futures import ThreadPoolExecutor
    arr = np.load(TILES, mmap_mode="r")
    dev = torch.device("cpu")
    one = rows[plate[rows] == plate[rows][0]][:192]
    pool = ThreadPoolExecutor(4)
    cen, sca = torch.from_numpy(C), torch.from_numpy(S)
    t0 = time.time()
    a = adabn_predict(net, arr, one, cen, sca, dev, pool, "plate",
                      plate[one], bn_snapshot(net), n_classes=len(classes))
    b = cp.adabn_logits(net, cp.CachedTiles(arr), one, plate[one], C, S,
                        len(classes), dev=dev, tiles=1, adapt_tiles=1)
    d = float(np.abs(a - b).max())
    print(f"A. drift, {len(one)} images on one plate, cpu float32 ({time.time()-t0:.0f}s): "
          f"max |dlogit| = {d:.2e}, argmax agreement "
          f"{float((a.argmax(1) == b.argmax(1)).mean()):.4f}")
    assert d < 1e-4, f"cnn_predict has drifted from train_cnn ({d:.2e})"
    print("   PASS: the container runs the same forward pass the numbers came from")


def test_tiles(net, classes, held, plate, y, C, S, rows, dev) -> None:
    """B and C. cached quadrant against four cropped ones, and bf16 against fp32."""
    arr = np.load(TILES, mmap_mode="r")
    cached = cp.CachedTiles(arr)
    pk = plate[rows]
    truth = y[rows]

    def score(P):
        return float((classes[P.argmax(1)] == truth).mean())

    t0 = time.time()
    lg = cp.adabn_logits(net, cached, rows, pk, C, S, len(classes), dev=dev,
                         tiles=1, adapt_tiles=1)
    a_cached = score(lg)
    print(f"\nB. held-out {held}, {len(rows)} control-route images")
    print(f"   cached quadrant + stored per-plate stats   acc={a_cached:.4f}"
          f"   ({time.time()-t0:.0f}s)   <- what the LOSO number read")

    # the submission's path: crop from the 500px fields, recompute the statistics
    t0 = time.time()
    fields = np.load(FIELDS, mmap_mode="r")
    local = np.ascontiguousarray(fields[rows])
    print(f"   read {local.nbytes/1e9:.1f} GB of 500px fields ({time.time()-t0:.0f}s)")
    tsrc = cp.FieldQuadrants(local)
    lrows = np.arange(len(rows))
    t0 = time.time()
    Cl, Sl = cp.tile_stats(tsrc, pk)
    print(f"   recomputed per-plate pixel stats ({time.time()-t0:.0f}s), "
          f"centre vs stored: max |d| = {np.abs(Cl - C[rows]).max():.2f}, "
          f"scale max |d| = {np.abs(Sl - S[rows]).max():.2f}")
    res = {}
    for tiles in (1, 2, 4):
        t0 = time.time()
        lg = cp.adabn_logits(net, tsrc, lrows, pk, Cl, Sl, len(classes), dev=dev,
                             tiles=tiles, adapt_tiles=1)
        res[tiles] = score(lg)
        print(f"   {tiles} cropped quadrant(s) + recomputed stats     "
              f"acc={res[tiles]:.4f}   ({time.time()-t0:.0f}s)")
    # BatchNorm is re-estimated on one quadrant to save three passes over the test
    # set; quadrant 0 is always the same corner of the field, so if the corners
    # differ systematically that choice is a bias rather than a sample
    t0 = time.time()
    lg = cp.adabn_logits(net, tsrc, lrows, pk, Cl, Sl, len(classes), dev=dev,
                         tiles=4, adapt_tiles=4)
    a4 = score(lg)
    print(f"   4 quadrants, BatchNorm adapted on all 4   acc={a4:.4f}   "
          f"({time.time()-t0:.0f}s)   {a4-res[4]:+.4f} against adapting on one")
    print(f"   the submission uses 4 tiles / 1 adapt pass: "
          f"{res[4]-a_cached:+.4f} against the measured path")

    if dev.type == "cuda":
        sub = lrows[:1536]
        out = {}
        for d in (torch.device("cuda"), torch.device("cpu")):
            net = net.to(d)
            out[d.type] = cp.adabn_logits(net, tsrc, sub, pk[sub], Cl, Sl,
                                          len(classes), dev=d, tiles=4, adapt_tiles=1)
        net = net.to(dev)
        g, c = out["cuda"], out["cpu"]
        print(f"\nC. bfloat16 on gpu against float32 on cpu, {len(sub)} images: "
              f"max |dlogit| = {np.abs(g - c).max():.3e}, "
              f"argmax agreement {float((g.argmax(1) == c.argmax(1)).mean()):.4f}")
    return res[4]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default=f"{ROOT}/models/final_cnn_no_source_2.pt")
    ap.add_argument("--held", default="source_2")
    ap.add_argument("--skip-tiles", action="store_true")
    a = ap.parse_args()
    net, classes, ck = load_net(a.cnn)
    assert (ck["excluded"] or "") == a.held, (
        f"{a.cnn} held out {ck['excluded']}, not {a.held}")
    meta, plate, y, grp, tgt, C, S, rows = context(a.held)
    test_drift(net, classes, plate, C, S, rows)
    if not a.skip_tiles:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = net.to(dev)
        test_tiles(net, classes, a.held, plate, y, C, S, rows, dev)
    print("VERIFY_CNN_DONE")
