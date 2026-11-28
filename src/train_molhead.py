"""Train the molecule-conditioned head on normalised handcrafted features.

Ablations over how much of the class weight matrix comes from chemistry:
  --mode linear      alpha=0, free residual only        (ordinary classifier)
  --mode structural  alpha=1, residual frozen at zero   (pure zero-shot-style)
  --mode hybrid      alpha=1 + free residual            (default)
"""
from __future__ import annotations
import argparse, sys, os, time, json
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import ControlNormalizer, SourceSphering
from molhead import load_molecular_features, MolConditionedClassifier
from molenc_features import features_for
from plate_prior import infer_target_plates, build_label_masks, restrict
from train_baseline import load, prep, report, TEST_MIX, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_MIX = None  # measured from the data


def build(args):
    """Per-plate median centring (no MAD scaling, no sphering) -- the only
    normalisation measured to help transfer; see src/norm_ablation.py."""
    meta, Xraw, ncmeta, Xnc_raw, names = load()
    X = prep(Xraw, names)
    src = meta.Metadata_Source.values
    bat = meta.Metadata_Batch.values
    pla = meta.Metadata_Plate.values
    tr_sel = (src != VAL_SOURCE)
    va_sel = ~tr_sel

    Z = np.empty_like(X)
    for sel in (tr_sel, va_sel):
        cn = ControlNormalizer(8).fit(X[sel], src[sel], bat[sel], pla[sel])
        Z[sel] = cn.transform(X[sel], src[sel], bat[sel], pla[sel], scale=False)
    mu, sd = Z[tr_sel].mean(0), Z[tr_sel].std(0)
    Z = np.clip((Z - mu) / np.where(sd > 1e-6, sd, 1.0), -10, 10).astype(np.float32)

    itp = np.zeros(len(meta), dtype=bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_target, elsewhere = build_label_masks(meta.label.values[tr_sel], itp[tr_sel])

    # 301-way specialist: JUMP-Target plates only, compounds relabelled 0..300
    classes = np.arange(2000)
    lab = meta.label.values
    if getattr(args, "plates", "all") == "target":
        tr_sel = tr_sel & itp
        va_sel = va_sel & itp
        classes = np.where(on_target)[0]
        remap = np.full(2000, -1, dtype=np.int64)
        remap[classes] = np.arange(len(classes))
        lab = remap[lab]
        assert (lab[tr_sel] >= 0).all() and (lab[va_sel] >= 0).all()
        on_target = elsewhere = np.ones(len(classes), dtype=bool)   # mask is a no-op
    return (Z[tr_sel], lab[tr_sel], meta.group.values[tr_sel],
            Z[va_sel], lab[va_sel], meta.group.values[va_sel],
            itp[va_sel], on_target, elsewhere, classes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("linear", "structural", "hybrid"), default="hybrid")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d-emb", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--sphering", type=int, default=1)
    ap.add_argument("--class-weight", choices=("none", "testmix"), default="testmix")
    ap.add_argument("--no-ecfp", action="store_true")
    ap.add_argument("--no-moa", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-scores", action="store_true")
    ap.add_argument("--plates", choices=("all", "target"), default="all",
                    help="target: train and evaluate only on JUMP-Target plates")
    ap.add_argument("--select", choices=("proxy", "target"), default="proxy")
    ap.add_argument("--molenc-init", default="",
                    help="checkpoint from src/pretrain_molenc.py: use its feature "
                         "layout and initialise the molecule encoder from it")
    ap.add_argument("--freeze-molenc", action="store_true")
    ap.add_argument("--molenc-layout-only", action="store_true",
                    help="use the pretrained checkpoint's feature layout but NOT its "
                         "weights -- the control that separates the two effects")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    Str, ytr, gtr, Sva, yva, gva, itp_va, on_target, elsewhere, classes = build(args)
    print(f"train {Str.shape} val {Sva.shape}  ({time.time()-t0:.0f}s)")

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
    print(f"molecular blocks: {tags} -> {M.shape}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MolConditionedClassifier(
        Str.shape[1], M, d_emb=args.d_emb, n_classes=len(classes), p_drop=args.drop,
        mol_dims=(ck["hidden"],) if ck is not None else (512,),
        alpha=0.0 if args.mode == "linear" else 1.0,
        use_residual=args.mode != "structural",
    ).to(dev)
    if args.mode == "structural":
        model.residual.requires_grad_(False)
    if ck is not None and not args.molenc_layout_only:
        model.molenc.load_state_dict(ck["molenc"])
        print(f"initialised molenc from {os.path.basename(args.molenc_init)}")
        if args.freeze_molenc:
            model.molenc.requires_grad_(False)
    elif ck is not None:
        print("using the pretrained feature layout only, weights left random")
    print(f"mode={args.mode}  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # reweight the training loss towards the private-test subset mix
    if args.class_weight == "testmix":
        w = np.ones(len(ytr), dtype=np.float32)
        for g in ("poscon", "target", "rest"):
            s = gtr == g
            if s.sum():
                w[s] = TEST_MIX[g] / (s.mean())
        w /= w.mean()
        print("sample weights by group: " + "  ".join(
            f"{g}={w[gtr==g][0]:.3f}" for g in ("poscon", "target", "rest") if (gtr == g).any()))
    else:
        w = np.ones(len(ytr), dtype=np.float32)

    Xt = torch.from_numpy(Str); Yt = torch.from_numpy(ytr); Wt = torch.from_numpy(w)
    Xv = torch.from_numpy(Sva).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(1, len(Xt) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.15)
    best = {"proxy": -1, "target": -1}
    gstep = 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0; nb = 0
        for i in range(0, len(perm) - args.bs + 1, args.bs):
            idx = perm[i:i + args.bs]
            xb = Xt[idx].to(dev, non_blocking=True)
            yb = Yt[idx].to(dev, non_blocking=True)
            wb = Wt[idx].to(dev, non_blocking=True)
            logits = model(xb)
            loss = (F.cross_entropy(logits, yb, reduction="none") * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if gstep < steps - 1:
                sched.step(); gstep += 1
            tot += loss.item(); nb += 1
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.inference_mode():
                sv = torch.cat([model(Xv[i:i + 4096]).cpu()
                                for i in range(0, len(Xv), 4096)]).numpy()
            print(f"ep{ep+1:>3} loss={tot/max(nb,1):.3f}", end="")
            r = report("raw   ", yva, sv.argmax(1), gva)
            rm = restrict(sv, itp_va, on_target, elsewhere)
            print(" " * 22, end="")
            r2 = report("+plate-mask", yva, rm.argmax(1), gva)
            key = (lambda d: d["target"]) if args.select == "target" else (lambda d: d["proxy"])
            if key(r2) > key(best):
                best = {**r2, "epoch": ep + 1, "raw_proxy": r["proxy"], "raw_acc": r["acc"]}
                if args.save_scores:   # for src/ensemble.py
                    np.savez_compressed(
                        f"{ROOT}/data/molhead_{args.mode}{args.tag}_s{args.seed}_scores.npz",
                        scores=sv.astype(np.float16), variant="raw", classes=classes)
    print(f"\nBEST {args.mode}{args.tag}: proxy={best['proxy']:.4f} acc={best['acc']:.4f} "
          f"poscon={best['poscon']:.4f} target={best['target']:.4f} rest={best['rest']:.4f} "
          f"@ep{best['epoch']}")
    out = f"{ROOT}/data/molhead_{args.mode}{args.tag}_s{args.seed}.json"
    json.dump({**best, "args": vars(args)}, open(out, "w"), indent=1)
    print(f"saved {out}   ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
