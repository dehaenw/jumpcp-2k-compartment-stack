"""Fit the submitted control-route CNN and save its weights for the bundle.

The feature members of the submission are fitted by src/train_final.py in two
minutes on the CPU; this is the one member that needs the GPU and the 30 GB tile
cache, so it is a separate script and its output is a file that src/train_final.py
embeds. That also means the CNN can be refitted without refitting 35 MLPs.

The fit is the same call src/stack_cnn.py makes for its control route -- same loop,
same hyperparameters, same seed -- with the held-out source either absent (for the
submission) or one source (for src/verify_cnn.py, which then has a fold to check
against). Only control-plate positive-control images are used, which is what the
8-class model is for; the CNN on the 301-class route scored 0.035 against the
feature stack's 0.138 and is deliberately not in the submission.
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stack_cnn import IMG, Net, pixel_norm, train_one
from loso import TGT_MIN_IMAGES

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--exclude", default="", help="hold this source out of the fit")
    ap.add_argument("--epochs", type=int, default=10)      # --epochs-control of the LOSO run
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-mode", default="source")
    ap.add_argument("--adabn", default="plate")
    ap.add_argument("--gain-sd", type=float, default=0.15)
    ap.add_argument("--off-sd", type=float, default=0.10)
    ap.add_argument("--chan-drop", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out = args.out or (f"{ROOT}/models/final_cnn.pt" if not args.exclude
                            else f"{ROOT}/models/final_cnn_no_{args.exclude}.pt")

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arr = np.load(IMG, mmap_mode="r")
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    assert len(arr) == len(meta), "tile cache and metadata must be row-aligned"
    src = meta.Metadata_Source.values.astype(str)
    plate = np.char.add(np.char.add(src, "/"), meta.Metadata_Plate.values.astype(str))
    y, grp = meta.label.values, np.asarray(meta.group.values)
    _, inv, cnt = np.unique(plate, return_inverse=True, return_counts=True)
    tgt = cnt[inv] >= TGT_MIN_IMAGES

    keep = (src != args.exclude) if args.exclude else np.ones(len(src), bool)
    rows = np.flatnonzero(keep & ~tgt & (grp == "poscon"))
    classes = np.unique(y[rows])
    C, S = pixel_norm(meta)
    pool = ThreadPoolExecutor(args.workers)
    print(f"control route: {len(rows)} images, {len(classes)} classes, "
          f"{args.epochs} epochs" + (f", holding out {args.exclude}" if args.exclude
                                     else ", all nine sources"), flush=True)

    t0 = time.time()
    _, model = train_one(arr, rows, None, y, classes, src, plate,
                         torch.from_numpy(C).to(dev), torch.from_numpy(S).to(dev),
                         dev, pool, args, args.epochs)
    state = {k: v.detach().to("cpu", torch.float32) for k, v in model.state_dict().items()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state": state, "classes": classes.astype(np.int32), "d_emb": 256,
                "epochs": args.epochs, "seed": args.seed,
                "excluded": args.exclude or None,
                "train_rows": len(rows), "tile": 250}, args.out)
    print(f"saved {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB, "
          f"{(time.time()-t0)/60:.1f} min)")
    print("TRAIN_FINAL_CNN_DONE", flush=True)


if __name__ == "__main__":
    main()
