"""Re-measure the control-route CNN the way the submission actually runs it.

src/stack_cnn.py measured the CNN on one precomputed 250px quadrant per field,
because the 119 GB array of 500px fields sits on a spinning disk and the 30 GB
single-quadrant cache fits in RAM. The submission has no such cache for the private
images, so src/cnn_predict.py crops all four quadrants and averages the logits --
and on held-out source 2 that is worth +0.069 of control accuracy (0.448 -> 0.517),
which is far too large to leave out of the number the submission is judged against.

So this refits the control CNN for each of the nine folds, exactly as stack_cnn.py
does -- same loop, same hyperparameters, same seed, same single-quadrant training
data, since only inference changed -- and then predicts the held-out source's
control-route images through src/cnn_predict.py: four quadrants cropped from the
500px fields, per-plate BatchNorm, and per-plate pixel percentiles recomputed from
that source's own unlabelled images. That is the submission's path, so the resulting
leave-one-source-out number is the submitted configuration's own.

The refits are not bit-identical to the originals (cudnn picks algorithms by
benchmark), so each fold also reports its single-quadrant accuracy: source 2 came
back at 0.4480 against the original run's 0.4476, which is the refit noise.
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnn_predict as cp
from stack_cnn import IMG as TILES, pixel_norm, train_one
from loso import TGT_MIN_IMAGES

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIELDS = f"{ROOT}/data/raw/2k/500x500/train_data_images.npy"
CACHE = f"{ROOT}/data/stack"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cnn4")
    ap.add_argument("--suffix", default="sh0.05_c438")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-mode", default="source")
    ap.add_argument("--adabn", default="plate")
    ap.add_argument("--gain-sd", type=float, default=0.15)
    ap.add_argument("--off-sd", type=float, default=0.10)
    ap.add_argument("--chan-drop", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--sources", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiles = np.load(TILES, mmap_mode="r")
    fields = np.load(FIELDS, mmap_mode="r")
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    assert len(tiles) == len(meta) == len(fields), "all three must be row-aligned"
    src = meta.Metadata_Source.values.astype(str)
    plate = np.char.add(np.char.add(src, "/"), meta.Metadata_Plate.values.astype(str))
    y, grp = meta.label.values, np.asarray(meta.group.values)
    _, inv, cnt = np.unique(plate, return_inverse=True, return_counts=True)
    tgt = cnt[inv] >= TGT_MIN_IMAGES
    C, S = pixel_norm(meta)
    cen_t = torch.from_numpy(C).to(dev)
    sca_t = torch.from_numpy(S).to(dev)
    pool = ThreadPoolExecutor(args.workers)

    todo = args.sources.split(",") if args.sources else sorted(set(src))
    for s in todo:
        out = f"{CACHE}/{args.name}__control__{s}__{args.suffix}.npz"
        if os.path.exists(out) and not args.force:
            print(f"  {s}: cached", flush=True)
            continue
        te = np.flatnonzero((src == s) & ~tgt)
        tr = np.flatnonzero((src != s) & ~tgt & (grp == "poscon"))
        if not len(te) or not len(tr):
            continue
        classes = np.unique(y[tr])
        print(f"\n{s}: train={len(tr)} test={len(te)} classes={len(classes)}",
              flush=True)

        t0 = time.time()
        _, model = train_one(tiles, tr, None, y, classes, src, plate,
                             cen_t, sca_t, dev, pool, args, args.epochs)
        print(f"  fitted ({(time.time()-t0)/60:.1f} min)", flush=True)

        # the measured path, for comparison with the original run's number
        t0 = time.time()
        lg1 = cp.adabn_logits(model, cp.CachedTiles(tiles), te, plate[te], C, S,
                              len(classes), dev=dev, tiles=1, adapt_tiles=1)
        a1 = float((classes[lg1.argmax(1)] == y[te]).mean())
        print(f"  1 cached quadrant, stored stats: acc={a1:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

        # the submission's path
        t0 = time.time()
        local = np.ascontiguousarray(fields[te])
        print(f"  read {local.nbytes/1e9:.1f} GB of fields ({time.time()-t0:.0f}s)",
              flush=True)
        tsrc = cp.FieldQuadrants(local)
        lrows = np.arange(len(te))
        t0 = time.time()
        Cl, Sl = cp.tile_stats(tsrc, plate[te])
        lg4 = cp.adabn_logits(model, tsrc, lrows, plate[te], Cl, Sl, len(classes),
                              dev=dev, tiles=args.tiles, adapt_tiles=1)
        a4 = float((classes[lg4.argmax(1)] == y[te]).mean())
        P = torch.softmax(torch.from_numpy(lg4).float(), 1).numpy()
        np.savez_compressed(out, probs=P.astype(np.float16),
                            classes=classes.astype(np.int32),
                            rows=te.astype(np.int32))
        print(f"  -> {s} {args.tiles} cropped quadrants, recomputed stats: "
              f"acc={a4:.4f}  ({a4-a1:+.4f})  ({time.time()-t0:.0f}s)", flush=True)
        del local, tsrc
    print("CNN4_DONE", flush=True)


if __name__ == "__main__":
    main()
