"""Leave-one-source-out CNN on the native-resolution 250px tiles.

Writes held-out probabilities into data/stack/ in the same format as
src/stack.py, so src/blend.py can weigh the CNN against the feature models
without either side knowing about the other.

Two differences from src/train_cnn.py, which held out source 2 and read the
200px images:

  * the images are one native 250x250 quadrant per field (src/make_tiles250.py),
    which is 29.8 GB and therefore served from page cache -- the 119 GB 500px
    array sits on a spinning disk that cannot do random reads;
  * the routing is the one the feature path uses: an 8-class model for images on
    plates with fewer than 250 images and a 301-class model for the rest, each
    trained only on its own kind of plate.

The epoch budget is fixed in advance from the 200px runs (12 epochs, past which
the held-out accuracy fell) rather than chosen per fold, so no held-out source
influences it.
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_cnn import create_resnet18
from train_cnn import (batch_stream, to_gpu, epoch_batches, bn_snapshot,
                       adabn_predict, predict)
from loso import TGT_MIN_IMAGES

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f"{ROOT}/data/img250_tiles.npy"
STATS = f"{ROOT}/data/plate_pixel_stats_tiles250.npz"
CACHE = f"{ROOT}/data/stack"


class Net(nn.Module):
    """ResNet18 trunk plus a linear head; `.trunk` is what the AdaBN helpers touch."""

    def __init__(self, n_classes: int, d_emb: int = 256) -> None:
        super().__init__()
        self.trunk = create_resnet18(5, d_emb)
        self.head = nn.Linear(d_emb, n_classes)

    def forward(self, x):
        return self.head(Fn.gelu(self.trunk(x)))


def pixel_norm(meta) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(STATS, allow_pickle=True)
    keys = [str(k) for k in z["keys"]]
    cen = dict(zip(keys, z["centre"]))
    sca = dict(zip(keys, z["scale"]))
    gc, gs = np.mean(list(cen.values()), 0), np.mean(list(sca.values()), 0)
    k = (meta.Metadata_Source.astype(str) + "\x00" + meta.Metadata_Batch.astype(str)
         + "\x00" + meta.Metadata_Plate.astype(str)).values
    C = np.stack([cen.get(x, gc) for x in k]).astype(np.float32)
    S = np.stack([sca.get(x, gs) for x in k]).astype(np.float32)
    return C, S


def train_one(arr, rows_tr, rows_te, y, classes, src, plate, centre, scale, dev,
              pool, args, epochs: int):
    """Fit one route's CNN on `rows_tr`; return (probabilities on `rows_te`, model).

    `rows_te=None` skips prediction and returns (None, model), which is what
    src/train_final_cnn.py wants: it keeps the fitted weights for the submission
    bundle and has no held-out source to score.
    """
    remap = np.full(int(y.max()) + 1, -1, np.int64)
    remap[classes] = np.arange(len(classes))
    yy = torch.from_numpy(remap[y]).to(dev)

    model = Net(len(classes)).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    bs = args.bs
    spe = max(1, len(rows_tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=epochs * spe,
                                                pct_start=0.25)
    rng = np.random.default_rng(args.seed)
    aug = (args.gain_sd, args.off_sd, args.chan_drop)
    t0 = time.time()
    seen = 0
    for ep in range(epochs):
        model.train()
        batches = epoch_batches(rows_tr, None, bs, spe, rng, args.batch_mode, src)
        tot, nb = 0.0, 0
        for block, br in batch_stream(arr, batches, pool):
            x = to_gpu(block, br, centre, scale, dev, train=True, aug=aug)
            # dihedral_ permutes the batch in chunks of an eighth, so the labels
            # must be reordered the same way -- it concatenates the chunks in
            # order, which preserves position
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = Fn.cross_entropy(model(x), yy[torch.from_numpy(br).to(dev)],
                                        label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1; seen += len(br)
        print(f"      ep{ep+1:>2}/{epochs} loss={tot/max(nb,1):.3f} "
              f"{seen/(time.time()-t0):.0f} img/s", flush=True)

    if rows_te is None:
        return None, model

    snap = bn_snapshot(model)
    if args.adabn == "none":
        lg = predict(model, arr, rows_te, centre, scale, dev, pool,
                     n_classes=len(classes))
    else:
        lg = adabn_predict(model, arr, rows_te, centre, scale, dev, pool,
                           args.adabn, plate[rows_te], snap, n_classes=len(classes))
    P = torch.softmax(torch.from_numpy(lg).float(), 1).numpy().astype(np.float32)
    return P, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cnn")
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs-control", type=int, default=12)
    ap.add_argument("--epochs-target", type=int, default=20)
    ap.add_argument("--batch-mode", choices=("random", "source", "plate"),
                    default="source")
    ap.add_argument("--adabn", choices=("none", "source", "plate"), default="plate")
    ap.add_argument("--gain-sd", type=float, default=0.15)
    ap.add_argument("--off-sd", type=float, default=0.10)
    ap.add_argument("--chan-drop", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sources", default="")
    ap.add_argument("--routes", default="target,control")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arr = np.load(IMG, mmap_mode="r")
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    assert len(arr) == len(meta), "tile cache and metadata must be row-aligned"
    src = meta.Metadata_Source.values.astype(str)
    plate = np.char.add(np.char.add(src, "/"), meta.Metadata_Plate.values.astype(str))
    y = meta.label.values
    grp = np.asarray(meta.group.values)
    _, inv, cnt = np.unique(plate, return_inverse=True, return_counts=True)
    tgt = cnt[inv] >= TGT_MIN_IMAGES
    C, S = pixel_norm(meta)
    centre = torch.from_numpy(C).to(dev)
    scale = torch.from_numpy(S).to(dev)
    pool = ThreadPoolExecutor(args.workers)
    print(f"{len(arr)} tiles {arr.shape[1:]}, {tgt.sum()} on target plates", flush=True)

    todo = args.sources.split(",") if args.sources else sorted(set(src))
    want = args.routes.split(",")
    for s in todo:
        te_all, tr_all = src == s, src != s
        for route, layout, trmask, epochs in (
                ("target", tgt, tr_all & tgt, args.epochs_target),
                ("control", ~tgt, tr_all & ~tgt & (grp == "poscon"), args.epochs_control)):
            if route not in want:
                continue
            te = np.flatnonzero(te_all & layout)
            tr = np.flatnonzero(trmask)
            if not len(te) or not len(tr):
                continue
            out = f"{CACHE}/{args.name}__{route}__{s}__sh0.05.npz"
            if os.path.exists(out) and not args.force:
                print(f"  {s} {route}: cached", flush=True)
                continue
            classes = np.unique(y[tr])
            print(f"  {s:11} {route:7} train={len(tr)} test={len(te)} "
                  f"classes={len(classes)} epochs={epochs}", flush=True)
            t1 = time.time()
            P, _ = train_one(arr, tr, te, y, classes, src, plate, centre, scale, dev,
                             pool, args, epochs)
            acc = float((classes[P.argmax(1)] == y[te]).mean())
            np.savez_compressed(out, probs=P.astype(np.float16),
                                classes=classes.astype(np.int32),
                                rows=te.astype(np.int32))
            print(f"  -> {s} {route} {args.name} acc={acc:.4f} "
                  f"({(time.time()-t1)/60:.1f} min)", flush=True)
    print("CNN_STACK_DONE", flush=True)


if __name__ == "__main__":
    main()
