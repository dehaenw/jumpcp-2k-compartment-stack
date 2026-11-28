"""Train the 5-channel ResNet18 + molecule-conditioned head on raw images.

Validation protocol is identical to the feature path (src/train_molhead.py):
source 2 is held out as an unseen source, its per-plate pixel statistics come
from its own unlabelled images only, and the headline number is the private-test
subset mix 0.36*POSCON + 0.55*TARGET + 0.09*REST.

Test-time adaptation is reported alongside, because on the published baselines
it is worth more than any architecture change (ResNet18 0.175 -> AdaBN 0.244):
the trunk's BatchNorm statistics are re-estimated on the unlabelled target
images, either once for the whole unseen source or once per plate.

Throughput note: the 19 GB uint8 image array is read through a memmap by a
thread pool and normalised/augmented on the GPU. Moving float32 images through
a DataLoader instead costs 5x (374 img/s against ~2000).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_data import PlateStats, row_stats, GAIN
from model_cnn import CNNMolClassifier
from molhead import load_molecular_features
from molenc_features import features_for
from plate_prior import infer_target_plates, build_label_masks, restrict
from train_baseline import report, TEST_MIX, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f"{ROOT}/data/raw/2k/200x200/final/train_data_images.npy"


# ---------------------------------------------------------------- data pipeline
def batch_stream(arr, batches: list[np.ndarray], pool: ThreadPoolExecutor,
                 lookahead: int = 6):
    """Yield (uint8 block, row indices) with reads running ahead in threads."""
    pending: deque = deque()
    it = iter(batches)
    for b in it:
        pending.append((pool.submit(np.asarray, arr[np.sort(b)]), np.sort(b)))
        if len(pending) >= lookahead:
            f, rows = pending.popleft()
            yield f.result(), rows
    while pending:
        f, rows = pending.popleft()
        yield f.result(), rows


def photometric_(x: torch.Tensor, gain_sd: float, off_sd: float,
                 chan_drop: float) -> torch.Tensor:
    """Per-image, per-channel gain and offset jitter, plus channel dropout.

    This is the augmentation that matches the actual shift: what differs between
    imaging sites is staining concentration, exposure and background, which act
    on each channel as a multiplicative gain and an additive offset. Channel
    dropout buys robustness to a channel being weak or absent -- source 15 has
    no RNA channel at all.
    """
    n, c = x.shape[0], x.shape[1]
    shp = (n, c, 1, 1)
    if gain_sd > 0:
        x = x * torch.exp(torch.randn(shp, device=x.device) * gain_sd)
    if off_sd > 0:
        x = x + torch.randn(shp, device=x.device) * off_sd
    if chan_drop > 0:
        keep = (torch.rand(shp, device=x.device) >= chan_drop).to(x.dtype)
        x = x * keep
    return x


def dihedral_(x: torch.Tensor) -> torch.Tensor:
    """Apply the 8 label-preserving symmetries of the square across the batch.

    Microscopy fields have no canonical orientation, so this is free data.
    One transform per eighth of the batch rather than one per image keeps it to
    a handful of kernels.
    """
    parts = list(torch.chunk(x, 8))
    for k, p in enumerate(parts):
        if k & 1: p = torch.flip(p, [-1])
        if k & 2: p = torch.flip(p, [-2])
        if k & 4: p = p.transpose(-1, -2)
        parts[k] = p
    return torch.cat(parts)


def to_gpu(block: np.ndarray, rows: np.ndarray, centre: torch.Tensor,
           scale: torch.Tensor, dev, train: bool, aug=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """uint8 NHWC -> normalised float NCHW(channels_last) on the GPU."""
    x = torch.from_numpy(block).to(dev, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float()
    r = torch.from_numpy(rows).to(dev)
    x = (x - centre[r][:, :, None, None]) / scale[r][:, :, None, None] * GAIN
    if train:
        x = dihedral_(x)
        if any(a > 0 for a in aug):
            x = photometric_(x, *aug)
    return x.contiguous(memory_format=torch.channels_last)


def epoch_batches(rows: np.ndarray, p, bs: int, spe: int, rng, how: str,
                  group_of: np.ndarray | None) -> list:
    """One epoch of batches, drawn `random`ly or from within a single domain.

    `source` / `plate` make every training batch homogeneous in its domain, so
    the BatchNorm statistics the network sees while training are the statistics
    of one source (or one plate) rather than of a mixture of eight. That is the
    condition it meets at test time once AdaBN re-estimates those statistics on
    the unseen source, and it is the cheap part of what ARM-BN -- the strongest
    published baseline, 0.260 against 0.175 for a plain ResNet18 -- buys by
    learning a context encoder.
    """
    if how == "random":
        order = (rng.choice(rows, spe * bs, replace=True, p=p) if p is not None
                 else rng.permutation(rows)[:spe * bs])
        return [order[i * bs:(i + 1) * bs] for i in range(spe)]
    # one domain per batch, domains visited in proportion to their size
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(group_of[r], []).append(i)
    keys = list(groups)
    w = np.array([len(groups[k]) for k in keys], dtype=np.float64)
    pick = rng.choice(len(keys), spe, replace=True, p=w / w.sum())
    out = []
    for k in pick:
        loc = np.asarray(groups[keys[k]])
        pk = None if p is None else p[loc] / p[loc].sum()
        take = rng.choice(loc, min(bs, len(loc)), replace=len(loc) < bs, p=pk)
        out.append(rows[take])
    return out


# ------------------------------------------------------------------ adaptation
def bn_layers(module: nn.Module) -> list:
    return [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_snapshot(model) -> list:
    return [(m.running_mean.clone(), m.running_var.clone(),
             m.num_batches_tracked.clone(), m.momentum) for m in bn_layers(model.trunk)]


@torch.no_grad()
def bn_restore(model, snap) -> None:
    for m, (mu, var, n, mom) in zip(bn_layers(model.trunk), snap):
        m.running_mean.copy_(mu); m.running_var.copy_(var)
        m.num_batches_tracked.copy_(n); m.momentum = mom


@torch.no_grad()
def bn_reset(model) -> None:
    """Forget the source statistics in the image trunk.

    momentum=None accumulates a cumulative average over the adaptation passes,
    so batch order does not matter. The molecule encoder's BatchNorm is left
    alone: its input is a fixed 2000-row matrix carrying no domain information.
    """
    for m in bn_layers(model.trunk):
        m.reset_running_stats()
        m.momentum = None


@torch.no_grad()
def predict(model, arr, rows: np.ndarray, centre, scale, dev, pool, bs: int = 256,
            adapt: bool = False, n_classes: int = 2000) -> np.ndarray:
    """One pass over `rows`. With adapt=True the trunk's BatchNorm runs in train
    mode, so this pass re-estimates its statistics instead of using them."""
    model.eval()
    if adapt:
        for m in bn_layers(model.trunk):
            m.train()
    batches = [rows[i:i + bs] for i in range(0, len(rows), bs)]
    out = np.zeros((len(rows), n_classes), dtype=np.float32)
    pos = {r: i for i, r in enumerate(rows)}
    for block, br in batch_stream(arr, batches, pool):
        x = to_gpu(block, br, centre, scale, dev, train=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(x).float().cpu().numpy()
        if not adapt:
            out[[pos[r] for r in br]] = lg
    return out


def adabn_predict(model, arr, rows, centre, scale, dev, pool, mode: str,
                  plate_of: np.ndarray, snap, n_classes: int = 2000) -> np.ndarray:
    """Re-estimate trunk BatchNorm on the unlabelled target images, then predict.

    mode="source": one set of statistics for the whole unseen source.
    mode="plate":  one per plate -- the pixel-level analogue of the per-plate
                   centring that carried the feature path.
    """
    groups = [rows] if mode == "source" else [rows[plate_of == p] for p in np.unique(plate_of)]
    out = np.zeros((len(rows), n_classes), dtype=np.float32)
    pos = {r: i for i, r in enumerate(rows)}
    for g in groups:
        if len(g) == 0:
            continue
        bn_reset(model)
        predict(model, arr, g, centre, scale, dev, pool, adapt=True, n_classes=n_classes)
        lg = predict(model, arr, g, centre, scale, dev, pool, adapt=False, n_classes=n_classes)
        out[[pos[r] for r in g]] = lg
    bn_restore(model, snap)
    return out


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("linear", "structural", "hybrid"), default="structural")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--d-emb", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pixel-norm", choices=("none", "center", "center+scale"),
                    default="center+scale")
    ap.add_argument("--stats", choices=("train", "negcons"), default="train")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--class-weight", choices=("none", "testmix"), default="testmix")
    ap.add_argument("--batch-sampling", choices=("random", "source", "plate"), default="random")
    ap.add_argument("--gain-sd", type=float, default=0.0, help="per-channel gain jitter")
    ap.add_argument("--off-sd", type=float, default=0.0, help="per-channel offset jitter")
    ap.add_argument("--chan-drop", type=float, default=0.0, help="per-channel dropout")
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--plates", choices=("all", "target"), default="all",
                    help="target: train and evaluate only on JUMP-Target plates, "
                         "as a 301-way specialist")
    ap.add_argument("--molenc-init", default="",
                    help="checkpoint from src/pretrain_molenc.py")
    ap.add_argument("--freeze-molenc", action="store_true")
    ap.add_argument("--select", choices=("proxy", "target"), default="proxy",
                    help="metric used to pick the best epoch and inference variant")
    ap.add_argument("--no-ecfp", action="store_true")
    ap.add_argument("--no-moa", action="store_true")
    ap.add_argument("--no-adabn", action="store_true")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    torch.backends.cudnn.benchmark = True
    t0 = time.time()

    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    src = meta.Metadata_Source.values
    tr_rows = np.where(src != VAL_SOURCE)[0]
    va_rows = np.where(src == VAL_SOURCE)[0]
    if args.subsample < 1.0:
        s = np.random.RandomState(0)
        tr_rows = np.sort(s.choice(tr_rows, int(len(tr_rows) * args.subsample), replace=False))
        va_rows = np.sort(s.choice(va_rows, int(len(va_rows) * args.subsample), replace=False))

    # plate-type label masks, learned on the training sources only
    itp = np.zeros(len(meta), dtype=bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_target, elsewhere = build_label_masks(meta.label.values[tr_rows], itp[tr_rows])

    # 301-way specialist: keep only the JUMP-Target plates and relabel their
    # compounds 0..300. POSCON falls from 51% of the training images to 3.4%, so
    # the loss is no longer dominated by 8 easy classes.
    classes = np.arange(2000)
    if args.plates == "target":
        tr_rows = tr_rows[itp[tr_rows]]
        va_rows = va_rows[itp[va_rows]]
        classes = np.where(on_target)[0]
        remap = np.full(2000, -1, dtype=np.int64)
        remap[classes] = np.arange(len(classes))
        meta = meta.assign(label=remap[meta.label.values])
        assert (meta.label.values[tr_rows] >= 0).all() and (meta.label.values[va_rows] >= 0).all()
        on_target = elsewhere = np.ones(len(classes), dtype=bool)   # mask is a no-op
    n_classes = len(classes)

    stats = None if args.pixel_norm == "none" else PlateStats(args.stats)
    cen_np, sca_np = row_stats(stats, src, meta.Metadata_Batch.values,
                               meta.Metadata_Plate.values, args.pixel_norm)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    centre = torch.from_numpy(cen_np).to(dev)
    scale = torch.from_numpy(sca_np).to(dev)

    arr = np.load(IMG, mmap_mode="r")
    labels = meta.label.values
    group_of = (src if args.batch_sampling == "source" else
                (src + "\x00" + meta.Metadata_Plate.values)
                if args.batch_sampling == "plate" else None)
    yva, gva = labels[va_rows], meta.group.values[va_rows]
    gtr = meta.group.values[tr_rows]
    plate_va = meta.Metadata_Plate.values[va_rows]

    # resample the training stream towards the private-test subset mix
    if args.class_weight == "testmix":
        w = np.ones(len(tr_rows), dtype=np.float64)
        for g in ("poscon", "target", "rest"):
            s = gtr == g
            if s.sum():
                w[s] = TEST_MIX[g] / s.mean()
        p = w / w.sum()
    else:
        p = None

    ck = None
    if args.molenc_init:
        ck = torch.load(args.molenc_init, weights_only=False)
        jol = [str(x) for x in np.load(f"{ROOT}/data/molecular.npz",
                                       allow_pickle=True)["jcp_of_label"]]
        M = features_for([jol[c] for c in classes], ck["spec"])
        tags = [f"pretrained-layout[{M.shape[1]}]"]
        assert ck["d_emb"] == args.d_emb, "d_emb must match the pretrained encoder"
    else:
        M, tags = load_molecular_features(use_ecfp=not args.no_ecfp, use_moa=not args.no_moa)
        M = M[classes]
    model = CNNMolClassifier(M, d_emb=args.d_emb, n_classes=n_classes, p_drop=args.drop,
                             alpha=0.0 if args.mode == "linear" else 1.0,
                             use_residual=args.mode != "structural",
                             mol_dims=(ck["hidden"],) if ck is not None else (512,),
                             pretrained=args.pretrained).to(dev)
    if ck is not None:
        model.molenc.load_state_dict(ck["molenc"])
        print(f"initialised molenc from {os.path.basename(args.molenc_init)}")
        if args.freeze_molenc:
            model.molenc.requires_grad_(False)
    model = model.to(memory_format=torch.channels_last)
    if args.mode == "structural":
        model.residual.requires_grad_(False)
    print(f"train {len(tr_rows)} val {len(va_rows)}  mol {tags} -> {M.shape}\n"
          f"mode={args.mode} pixel_norm={args.pixel_norm}({args.stats}) "
          f"params={sum(q.numel() for q in model.parameters())/1e6:.2f}M", flush=True)

    aug = (args.gain_sd, args.off_sd, args.chan_drop)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    spe = len(tr_rows) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * spe, pct_start=0.25)
    pool = ThreadPoolExecutor(args.threads)
    best = {"proxy": -1.0, "target": -1.0}
    hist = []
    name = f"cnn_{args.mode}{args.tag}_s{args.seed}"

    def evaluate(ep: int) -> None:
        nonlocal best
        rows, score_of = {}, {}
        snap = bn_snapshot(model)
        sv = predict(model, arr, va_rows, centre, scale, dev, pool, n_classes=n_classes)
        rows["raw"] = report("raw", yva, sv.argmax(1), gva)
        rows["+plate-mask"] = report("+plate-mask", yva,
                                     restrict(sv, itp[va_rows], on_target,
                                              elsewhere).argmax(1), gva)
        score_of["raw"] = score_of["+plate-mask"] = sv
        if not args.no_adabn:
            for m in ("source", "plate"):
                sa = adabn_predict(model, arr, va_rows, centre, scale, dev, pool, m,
                                   plate_va, snap, n_classes=n_classes)
                rows[f"adabn-{m}"] = report(f"adabn-{m}", yva, sa.argmax(1), gva)
                rows[f"adabn-{m}+plate-mask"] = report(
                    f"adabn-{m}+plate-mask", yva,
                    restrict(sa, itp[va_rows], on_target, elsewhere).argmax(1), gva)
                score_of[f"adabn-{m}"] = score_of[f"adabn-{m}+plate-mask"] = sa
        hist.append({"epoch": ep, **{k: v["proxy"] for k, v in rows.items()}})
        key = (lambda r: r["target"]) if args.select == "target" else (lambda r: r["proxy"])
        pick = max(rows.values(), key=key)
        if key(pick) > key(best):
            best = {**pick, "epoch": ep}
            torch.save(model.state_dict(), f"{ROOT}/data/{name}.pt")
            # unmasked scores of the winning inference variant, kept for
            # ensembling with the feature model in src/ensemble.py
            np.savez_compressed(f"{ROOT}/data/{name}_scores.npz",
                                scores=score_of[pick["name"]].astype(np.float16),
                                rows=va_rows, variant=pick["name"], classes=classes)

    for ep in range(args.epochs):
        model.train()
        batches = epoch_batches(tr_rows, p, args.bs, spe, rng, args.batch_sampling, group_of)
        tot = nb = 0
        te = time.time()
        for block, rws in batch_stream(arr, batches, pool):
            x = to_gpu(block, rws, centre, scale, dev, train=True, aug=aug)
            y = torch.from_numpy(labels[rws]).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(model(x), y, label_smoothing=args.label_smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1
        dt = time.time() - te
        print(f"ep{ep+1:>3} loss={tot/max(nb,1):.3f} {dt/60:.1f}min "
              f"({nb*args.bs/dt:.0f} img/s) lr={sched.get_last_lr()[0]:.2e}", flush=True)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            evaluate(ep + 1)

    print(f"\nBEST {name}: {best['name']} proxy={best['proxy']:.4f} acc={best['acc']:.4f} "
          f"poscon={best['poscon']:.4f} target={best['target']:.4f} rest={best['rest']:.4f} "
          f"@ep{best['epoch']}")
    json.dump({**best, "history": hist, "args": vars(args)},
              open(f"{ROOT}/data/{name}.json", "w"), indent=1)
    print(f"saved data/{name}.json  ({(time.time()-t0)/60:.1f} min total)")


if __name__ == "__main__":
    main()
