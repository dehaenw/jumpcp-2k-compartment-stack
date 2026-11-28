"""Pretrain the molecule encoder against measured phenotypes, at 115k compounds.

This is the user's original contrastive hypothesis -- align a molecular
embedding with an image-derived embedding -- moved to the only scale at which it
can plausibly work. Inside the challenge's 2,000 compounds the molecular side
has never beaten 209 RDKit descriptors; the question here is whether
structure -> phenotype is learnable at all when the encoder sees 50x more
compounds, each with a measured consensus profile.

Trained with symmetric InfoNCE and evaluated by retrieval on compounds held out
entirely: given a structure, rank its true phenotype against every held-out
phenotype. The held-out set deliberately excludes the challenge's 2,000
compounds, so the metric is not contaminated by them, while they stay in the
training half so the encoder knows them before it is transferred.
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from molhead import MLP
from molenc_features import raw_blocks, fit_spec, apply_spec

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def retrieval(mz: torch.Tensor, pz: torch.Tensor) -> dict:
    """Rank each molecule's true phenotype against all phenotypes in the set."""
    sim = mz @ pz.t()
    n = len(sim)
    truth = torch.arange(n, device=sim.device)
    rank = (sim > sim[truth, truth].unsqueeze(1)).sum(1) + 1
    r = rank.float()
    return {"n": n,
            "top1": float((r <= 1).float().mean()),
            "top10": float((r <= 10).float().mean()),
            "top100": float((r <= 100).float().mean()),
            "median_pct": float(r.median() / n * 100),
            "enrich_top1": float((r <= 1).float().mean() * n),
            "enrich_top100": float((r <= 100).float().mean() * n / 100)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d-emb", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--n-heldout", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    t0 = time.time()

    ph = np.load(f"{ROOT}/data/pheno_consensus.npz", allow_pickle=True)
    pj = np.array([str(x) for x in ph["jcp"]])
    Z = ph["Z"].astype(np.float32)
    print(f"phenotypes: {Z.shape}, excluded sources {list(ph['excluded_sources'])}")

    jcp_all, Xraw = raw_blocks()
    pos = {j: i for i, j in enumerate(jcp_all)}
    have = np.array([j in pos for j in pj])
    pj, Z = pj[have], Z[have]
    Xraw = Xraw[[pos[j] for j in pj]]
    print(f"paired compounds: {len(pj):,}  molecular dims {Xraw.shape[1]:,}")

    # held-out compounds exclude the challenge's 2,000, so the retrieval metric
    # is clean while the challenge compounds stay in the training half
    challenge = set(str(x) for x in
                    np.load(f"{ROOT}/data/molecular.npz", allow_pickle=True)["jcp_of_label"])
    eligible = np.where(~np.isin(pj, list(challenge)))[0]
    ho = rng.choice(eligible, min(args.n_heldout, len(eligible)), replace=False)
    is_ho = np.zeros(len(pj), dtype=bool); is_ho[ho] = True
    tr = np.where(~is_ho)[0]
    print(f"train {len(tr):,}  held-out {is_ho.sum():,} "
          f"(challenge compounds in train: {len(challenge & set(pj[tr])):,})")

    spec = fit_spec(Xraw, tr)
    X = apply_spec(Xraw, spec)
    del Xraw
    print(f"molecular features after column selection: {X.shape}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    molenc = MLP(X.shape[1], (args.hidden,), args.d_emb, args.drop).to(dev)
    phenoenc = MLP(Z.shape[1], (args.hidden,), args.d_emb, args.drop).to(dev)
    logit_scale = torch.nn.Parameter(torch.tensor(float(np.log(1 / 0.07),), device=dev))
    params = list(molenc.parameters()) + list(phenoenc.parameters()) + [logit_scale]
    print(f"molenc params {sum(p.numel() for p in molenc.parameters())/1e6:.2f}M")

    Xt = torch.from_numpy(X).to(dev)
    Zt = torch.from_numpy(Z).to(dev)
    tr_t = torch.from_numpy(tr).to(dev)
    ho_t = torch.from_numpy(np.where(is_ho)[0]).to(dev)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    spe = max(1, len(tr) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * spe, pct_start=0.2)

    def evaluate():
        molenc.eval(); phenoenc.eval()
        with torch.inference_mode():
            out = {}
            for nm, idx in (("heldout", ho_t), ("train", tr_t[:len(ho_t)])):
                mz = F.normalize(molenc(Xt[idx]), dim=-1)
                pz = F.normalize(phenoenc(Zt[idx]), dim=-1)
                out[nm] = retrieval(mz, pz)
            return out

    best = {"heldout": {"top100": -1.0}}
    hist = []
    for ep in range(args.epochs):
        molenc.train(); phenoenc.train()
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        tot = nb = 0
        for i in range(0, len(perm) - args.bs + 1, args.bs):
            idx = perm[i:i + args.bs]
            mz = F.normalize(molenc(Xt[idx]), dim=-1)
            pz = F.normalize(phenoenc(Zt[idx]), dim=-1)
            s = logit_scale.clamp(max=np.log(100)).exp() * mz @ pz.t()
            lab = torch.arange(len(idx), device=dev)
            loss = 0.5 * (F.cross_entropy(s, lab) + F.cross_entropy(s.t(), lab))
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1
        if (ep + 1) % 10 == 0 or ep == args.epochs - 1:
            r = evaluate()
            h = r["heldout"]
            print(f"ep{ep+1:>3} loss={tot/nb:.3f}  held-out top1={h['top1']:.4f} "
                  f"top10={h['top10']:.4f} top100={h['top100']:.4f} "
                  f"median_pct={h['median_pct']:.1f}  (train top100={r['train']['top100']:.4f})",
                  flush=True)
            hist.append({"epoch": ep + 1, **{f"ho_{k}": v for k, v in h.items()}})
            if h["top100"] > best["heldout"]["top100"]:
                best = {**r, "epoch": ep + 1}
                torch.save({"molenc": molenc.state_dict(),
                            "spec": {k: v for k, v in spec.items()},
                            "d_in": X.shape[1], "d_emb": args.d_emb,
                            "hidden": args.hidden, "drop": args.drop},
                           f"{ROOT}/data/molenc_pretrained{args.tag}.pt")

    h, n = best["heldout"], best["heldout"]["n"]
    print(f"\nBEST @ep{best['epoch']}  held-out retrieval over {n:,} compounds:")
    print(f"  top-1   {h['top1']:.4f}  (random {1/n:.5f}, {h['enrich_top1']:.1f}x)")
    print(f"  top-10  {h['top10']:.4f}  (random {10/n:.5f})")
    print(f"  top-100 {h['top100']:.4f}  (random {100/n:.5f}, {h['enrich_top100']:.1f}x)")
    print(f"  median percentile rank {h['median_pct']:.1f} (random 50.0)")
    json.dump({"best": best, "history": hist, "args": vars(args)},
              open(f"{ROOT}/data/molenc_pretrain{args.tag}.json", "w"), indent=1)
    print(f"saved data/molenc_pretrained{args.tag}.pt  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
