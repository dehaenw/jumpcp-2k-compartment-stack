"""Fast GPU softmax/MLP probe on handcrafted features.

Uses whole-plate normalisation so it needs only the train features. A softmax
classifier learns class priors through its bias, which a cosine centroid cannot
-- that matters enormously here, where class frequencies span 10 to 5,200
images.
"""
from __future__ import annotations
import argparse, sys, os, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import ControlNormalizer, SourceSphering
from plate_prior import infer_target_plates, build_label_masks, restrict
from train_baseline import prep, report, TEST_MIX, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", choices=("none", "center", "center+sphere", "z"),
                    default="center")
    ap.add_argument("--ctrl", choices=("allwells", "controls"), default="allwells",
                    help="fit plate statistics on all wells or on DMSO controls only")
    ap.add_argument("--head", choices=("linear", "mlp"), default="mlp")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--class-weight", choices=("none", "testmix"), default="none")
    ap.add_argument("--reg", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.time()
    ft = np.load(f"{ROOT}/data/features_train.npz", allow_pickle=True)
    names = [str(x) for x in ft["feature_names"]]
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    X = prep(ft["features"], names)
    src, bat, pla = (meta.Metadata_Source.values, meta.Metadata_Batch.values,
                     meta.Metadata_Plate.values)
    y, grp = meta.label.values, meta.group.values
    tr, va = src != VAL_SOURCE, src == VAL_SOURCE

    # Plate-level MAD scaling was measured to destroy the signal (POSCON 8-way
    # 0.59 -> 0.26, TARGET 293-way 0.049 -> 0.002); centring alone is what helps.
    scale = args.norm == "z"
    if args.norm == "none":
        Z = X.copy()
    else:
        if args.ctrl == "controls":
            fnz = np.load(f"{ROOT}/data/features_negcons.npz", allow_pickle=True)
            ncz = np.load(f"{ROOT}/data/raw/negcons/200x200/negcons_train_data_metadata.npz",
                          allow_pickle=True)
            XN = prep(fnz["features"], names)
            nsrc, nbat, npla = ncz["source_id"], ncz["batch_id"], ncz["plate_id"]
        Z = np.empty_like(X)
        for sel in (tr, va):
            if args.ctrl == "controls":
                nsel = np.isin(nsrc, np.unique(src[sel]))
                cn = ControlNormalizer(8).fit(XN[nsel], nsrc[nsel], nbat[nsel], npla[nsel])
            else:
                cn = ControlNormalizer(8).fit(X[sel], src[sel], bat[sel], pla[sel])
            Z[sel] = cn.transform(X[sel], src[sel], bat[sel], pla[sel], scale=scale)
            if args.norm == "center+sphere":
                if args.ctrl == "controls":
                    Rn = cn.transform(XN[nsel], nsrc[nsel], nbat[nsel], npla[nsel], scale=scale)
                    sp = SourceSphering(reg=args.reg).fit(Rn, nsrc[nsel])
                else:
                    sp = SourceSphering(reg=args.reg).fit(Z[sel], src[sel])
                Z[sel] = sp.transform(Z[sel], src[sel])
    mu, sd = Z[tr].mean(0), Z[tr].std(0)
    Z = (Z - mu) / np.where(sd > 1e-6, sd, 1.0)
    Z = np.clip(Z, -10, 10).astype(np.float32)

    itp = np.zeros(len(meta), dtype=bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_t, elsew = build_label_masks(y[tr], itp[tr])
    print(f"norm={args.norm}/{args.ctrl} head={args.head} cw={args.class_weight}  "
          f"dims={Z.shape[1]}  train={tr.sum()} val={va.sum()}")

    dev = torch.device("cuda")
    K = 2000
    if args.head == "linear":
        model = nn.Linear(Z.shape[1], K)
    else:
        model = nn.Sequential(
            nn.Linear(Z.shape[1], args.hidden), nn.BatchNorm1d(args.hidden), nn.GELU(),
            nn.Dropout(args.drop),
            nn.Linear(args.hidden, args.hidden // 2), nn.BatchNorm1d(args.hidden // 2),
            nn.GELU(), nn.Dropout(args.drop),
            nn.Linear(args.hidden // 2, K))
    model = model.to(dev)

    w = np.ones(tr.sum(), dtype=np.float32)
    if args.class_weight == "testmix":
        gtr = grp[tr]
        for g in ("poscon", "target", "rest"):
            s = gtr == g
            if s.sum():
                w[s] = TEST_MIX[g] / s.mean()
        w /= w.mean()

    Xt = torch.from_numpy(Z[tr]); Yt = torch.from_numpy(y[tr]); Wt = torch.from_numpy(w)
    Xv = torch.from_numpy(Z[va]).to(dev)
    yva, gva, itv = y[va], grp[va], itp[va]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(1, len(Xt) // args.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    best = {"proxy": -1}
    gs = 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = nb = 0
        for i in range(0, len(perm) - args.bs + 1, args.bs):
            idx = perm[i:i + args.bs]
            xb, yb, wb = (Xt[idx].to(dev), Yt[idx].to(dev), Wt[idx].to(dev))
            loss = (F.cross_entropy(model(xb), yb, reduction="none") * wb).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if gs < steps - 1: sch.step(); gs += 1
            tot += loss.item(); nb += 1
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.inference_mode():
                sv = torch.cat([model(Xv[i:i+8192]).float().cpu() for i in range(0, len(Xv), 8192)]).numpy()
            print(f"ep{ep+1:>3} loss={tot/max(nb,1):.3f}")
            report("    raw", yva, sv.argmax(1), gva)
            r = report("    +plate-mask", yva, restrict(sv, itv, on_t, elsew).argmax(1), gva)
            if r["proxy"] > best["proxy"]: best = {**r, "epoch": ep + 1}
    print(f"\nBEST proxy={best['proxy']:.4f} acc={best['acc']:.4f} poscon={best['poscon']:.4f} "
          f"target={best['target']:.4f} rest={best['rest']:.4f} @ep{best['epoch']}")
    print(f"published best: overall 0.260 poscon 0.665 target 0.035 rest 0.004")
    tag = f"{args.norm}_{args.ctrl}_{args.head}_{args.class_weight}"
    json.dump({**best, "args": vars(args)}, open(f"{ROOT}/data/probe_{tag}.json", "w"), indent=1)
    print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
