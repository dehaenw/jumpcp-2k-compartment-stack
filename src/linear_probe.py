"""How close does a purely linear model get, and how small is the result?

The submitted bundle is 188 MB, almost all of it 35 MLPs and a ResNet18. The
rank-1 entry is 6.9 MB. A linear model over the same 438 features is
438 x 301 + 438 x 8 weights -- about half a megabyte in fp32, a quarter in
fp16 -- so if it stays close, a submission could be three orders of magnitude
smaller than ours and still competitive. This measures how close.

Two arms, both writing into `data/stack` like every other member so the
existing harness scores them without a special case:

  lin     linear softmax on hard labels, epoch picked on the inner source
  linkd   the same linear model distilled from an MLP teacher

The distillation is honest about the leave-one-source-out boundary, which is
the only subtle part. A student needs teacher soft labels on its *training*
rows, and the cached members hold only held-out predictions, so the teacher is
refit per fold here and asked for its predictions on the rows it was just
fitted on. Those labels are in-sample and therefore overconfident, which costs
the distillation some of its usual benefit -- but they contain nothing about
the held-out source, which is what matters. Using another fold's cached
predictions would have been cheaper and would have leaked: the model that
predicts source o was trained on every other source, the held-out one included.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stack import load_all, CACHE
from train_baseline import TEST_MIX  # noqa: F401  (kept for the suffix contract)

TGT_MIN_IMAGES = 250


def standardise(X, fit):
    mu, sd = X[fit].mean(0), X[fit].std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return mu, sd


def _std(A, mu, sd):
    import torch
    return torch.from_numpy(np.clip((A - mu) / sd, -10, 10).astype(np.float32))


def fit_teacher(Xtr, Ytr, Xin, yin, K, dev, epochs, drop, width, depth, seed):
    """The m3 member: mlp15, width 1024, depth 2, dropout 0.3."""
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    widths = [width // (2 ** i) for i in range(depth)]
    layers, prev = [], Xtr.shape[1]
    for w in widths:
        layers += [nn.Linear(prev, w), nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(drop)]
        prev = w
    net = nn.Sequential(*layers, nn.Linear(prev, K)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, total_steps=epochs * max(1, len(Xtr) // 256))
    best, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm) - 255, 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            acc = float((net(Xin).argmax(1).cpu().numpy() == yin).mean())
        if acc > best:
            best, best_state = acc, {k: v.detach().clone()
                                     for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, best


def fit_linear(Xtr, Ytr, Xin, yin, Xte, K, dev, epochs, wd, lr,
               teacher_logp=None, temp=2.0, alpha=0.9, seed=0):
    """Linear softmax, epoch chosen on the inner source. Returns held-out probs."""
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.manual_seed(seed)
    lin = nn.Linear(Xtr.shape[1], K).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    best, best_state = -1.0, None
    for ep in range(epochs):
        lin.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm) - 255, 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lg = lin(Xtr[b])
            loss = Fn.cross_entropy(lg, Ytr[b])
            if teacher_logp is not None:
                kd = Fn.kl_div(Fn.log_softmax(lg / temp, 1),
                               teacher_logp[b], log_target=True,
                               reduction="batchmean") * temp * temp
                loss = (1 - alpha) * loss + alpha * kd
            loss.backward()
            opt.step()
        lin.eval()
        with torch.no_grad():
            acc = float((lin(Xin).argmax(1).cpu().numpy() == yin).mean())
        if acc > best:
            best, best_state = acc, {k: v.detach().clone()
                                     for k, v in lin.state_dict().items()}
    lin.load_state_dict(best_state)
    lin.eval()
    with torch.no_grad():
        P = torch.softmax(lin(Xte), 1).cpu().numpy()
    return P, best, lin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lin", help="member name written to data/stack")
    ap.add_argument("--kd", action="store_true", help="distil from an MLP teacher")
    ap.add_argument("--teachers", default="0.3",
                    help="comma-separated dropouts, one teacher each; their "
                         "in-sample probabilities are averaged into one soft "
                         "target, which is how the stack rather than a single "
                         "member gets distilled")
    ap.add_argument("--teacher-both", action="store_true",
                    help="also fit each teacher on the other matrix. A teacher "
                         "may read features the student cannot: the student is "
                         "the thing that has to stay 0.5 MB, not the teacher")
    ap.add_argument("--feats", default=f"{ROOT}/data/feat_c438_avg.npz")
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--prep-tag", default="_c438")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--teacher-epochs", type=int, default=15)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sources", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    meta, src, tgt, Z, W = load_all(a.feats, a.shrink)
    y = meta.label.values
    poscon = np.asarray(meta.group.values) == "poscon"
    suffix = f"sh{a.shrink}{a.prep_tag}"
    sources = sorted(set(src))
    todo = a.sources.split(",") if a.sources else sources
    print(f"{len(Z):,} images, {tgt.sum():,} on target plates "
          f"({time.time()-t0:.0f}s)", flush=True)

    for s in todo:
        te_all, tr_all = src == s, src != s
        cand = [(int((src == o).sum()), o) for o in sources
                if o != s and (tgt & (src == o)).any()]
        inner = src == min(cand)[1]
        for route, layout, tr in (("target", tgt, tr_all & tgt),
                                  ("control", ~tgt, tr_all & ~tgt & poscon)):
            te = te_all & layout
            if not te.any() or not tr.any():
                continue
            out = f"{CACHE}/{a.name}__{route}__{s}__{suffix}.npz"
            if os.path.exists(out) and not a.force:
                continue
            X = W if route == "target" else Z
            fit_rows = tr & ~inner
            classes, yy = np.unique(y[fit_rows], return_inverse=True)
            remap = np.full(int(y.max()) + 1, -1, np.int64)
            remap[classes] = np.arange(len(classes))
            mu, sd = standardise(X, fit_rows)
            Xtr = _std(X[fit_rows], mu, sd).to(dev)
            Ytr = torch.from_numpy(yy).to(dev)
            Xin = _std(X[inner & tr], mu, sd).to(dev)
            yin = remap[y[inner & tr]]
            Xte = _std(X[te], mu, sd).to(dev)

            t1, tlog, tacc = time.time(), None, None
            if a.kd:
                Xalt = Z if route == "target" else W
                feeds = [(Xtr, Xin)]
                if a.teacher_both:
                    amu, asd = standardise(Xalt, fit_rows)
                    feeds.append((_std(Xalt[fit_rows], amu, asd).to(dev),
                                  _std(Xalt[inner & tr], amu, asd).to(dev)))
                probs, accs = None, []
                for k, drop in enumerate(float(v) for v in a.teachers.split(",")):
                    for j, (Ftr, Fin) in enumerate(feeds):
                        net, ta = fit_teacher(Ftr, Ytr, Fin, yin, len(classes),
                                              dev, a.teacher_epochs, drop,
                                              1024, 2, a.seed + 10 * k + j)
                        accs.append(ta)
                        with torch.no_grad():
                            # in-sample on the rows the teacher was just fitted
                            # on: overconfident, but it has never seen `s`
                            pr = torch.softmax(net(Ftr), 1)
                        probs = pr if probs is None else probs + pr
                        del net
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                probs /= len(accs)
                tacc = float(np.mean(accs))
                tlog = torch.log_softmax(torch.log(probs.clamp_min(1e-9))
                                         / a.temp, 1)
            P, inacc, lin = fit_linear(Xtr, Ytr, Xin, yin, Xte, len(classes), dev,
                                       a.epochs, a.wd, a.lr, tlog,
                                       a.temp, a.alpha, a.seed)
            acc = float((classes[P.argmax(1)] == y[te]).mean())
            np.savez_compressed(out, probs=P.astype(np.float16),
                                classes=classes.astype(np.int32),
                                rows=np.flatnonzero(te).astype(np.int32))
            n_par = sum(p.numel() for p in lin.parameters())
            print(f"  {s:11} {route:7} acc={acc:.4f}  inner={inacc:.4f}"
                  + (f"  teachers_inner={tacc:.4f}" if tacc is not None else "")
                  + f"  {n_par:,} params ({time.time()-t1:.0f}s)", flush=True)
    print(f"done ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
