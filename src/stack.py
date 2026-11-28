"""Leave-one-source-out model zoo on the 500px tiled features, with caching.

src/loso.py measures one classifier at a time. This fits several per route and
writes each one's held-out probabilities to data/stack/, so src/blend.py can
sweep ensemble weights without refitting anything, and a new model can be added
to an existing stack by running only that model.

Preprocessing is fixed to the best configuration the 500px ablation found
(--split-prep, shrink 0.05, LOSO 0.2679): per-plate centring for the 8-class
control route, regularised per-plate robust z plus shrunk per-(source, layout)
whitening for the 301-class target route. All of it is label-free, so a
submission's adapt() can do the same thing to the test images.

Models
  lda       shrinkage LDA on each route's preferred matrix      (the 0.2679 run)
  lda-alt   shrinkage LDA on the other matrix -- ensemble diversity for free
  hgb       histogram gradient boosting, control route only; 301 classes would
            cost 301 trees per boosting round
  mlp       3-layer MLP, epoch chosen on an inner validation source
  molmlp    the same MLP with the class weight matrix generated from chemistry
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import prep, TEST_MIX
from loso import normalise, tile_normalise, whiten, TGT_MIN_IMAGES

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = f"{ROOT}/data/stack"


# ---------------------------------------------------------------- shared setup
def load_all(feats: str, shrink: float, log1p: bool = True,
             eig_floor: float = 0.0):
    z = np.load(feats, allow_pickle=True)
    F = z["features"].astype(np.float32)
    names = [str(x) for x in z["feature_names"]]
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    assert len(F) == len(meta), "features and metadata must be row-aligned"
    if log1p:
        shp = F.shape
        F = prep(F.reshape(-1, shp[-1]), names).reshape(shp)
    F[~np.isfinite(F)] = 0.0

    src = meta.Metadata_Source.values.astype(str)
    plate_key = np.char.add(np.char.add(src, "/"),
                            meta.Metadata_Plate.values.astype(str))
    _, inv, cnt = np.unique(plate_key, return_inverse=True, return_counts=True)
    tgt = cnt[inv] >= TGT_MIN_IMAGES
    Z = tile_normalise(F, plate_key, "center")
    W = whiten(tile_normalise(F, plate_key, "rz-reg"),
               np.char.add(src, tgt.astype(str)), shrink, eig_floor)
    return meta, src, tgt, Z, W


# ------------------------------------------------------------------- the models
def _lda():
    return LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")


def fit_lda(X, y, tr, te):
    m = _lda().fit(X[tr], y[tr])
    return m.classes_, m.predict_proba(X[te]).astype(np.float32)


def fit_hgb(X, y, tr, te):
    m = HistGradientBoostingClassifier(max_iter=300, early_stopping=True,
                                       random_state=0).fit(X[tr], y[tr])
    return m.classes_, m.predict_proba(X[te]).astype(np.float32)


def fit_rf(X, y, tr, te):
    """Diversity for the control route. Trees ignore the whitening, so this is
    fed the centred features like the boosting is."""
    m = RandomForestClassifier(300, min_samples_leaf=1, n_jobs=8,
                               random_state=0).fit(X[tr], y[tr])
    return m.classes_, m.predict_proba(X[te]).astype(np.float32)


def mlp_forward(w: dict, X: np.ndarray) -> np.ndarray:
    """The exported MLP's forward pass in numpy, so a submission needs no torch.

    Linear -> BatchNorm (folded into a scale and a shift) -> GELU, then a linear
    head. Dropout is the identity at evaluation time. `mlp_roundtrip` in
    src/train_final.py checks this against the torch module it was exported from.

    The GELU is the exact erf form, not the tanh approximation: nn.GELU() defaults
    to exact, and the approximation disagrees with it by up to 3.4e-4 in the
    output probabilities, which is enough to fail that check.
    """
    from scipy.special import erf
    H = np.clip((X - w["mu"]) / w["sd"], -10, 10).astype(np.float32)
    for lin, bn in zip(w["lin"], w["bn"]):
        H = H @ lin[0].T + lin[1]
        H = (H - bn[0]) / np.sqrt(bn[1] + 1e-5) * bn[2] + bn[3]
        H = 0.5 * H * (1.0 + erf(H / np.sqrt(2.0)))
    return H @ w["head"][0].T + w["head"][1]


def fit_mlp(X, y, tr, te, inner: np.ndarray, mol: np.ndarray | None,
            epochs: int = 80, bs: int = 256, lr: float = 2e-3, seed: int = 0,
            width: int = 1024, depth: int = 2, drop: float = 0.3,
            noise: float = 0.0, mixup: float = 0.0, export: bool = False):
    """MLP with the epoch picked on a held-out training source.

    `inner` marks rows of the training fold used only to choose the epoch, never
    to fit. The test probabilities returned are the snapshot from that epoch, so
    nothing from the held-out source touches the choice.
    """
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fit_rows = tr & ~inner
    classes, yy = np.unique(y[fit_rows], return_inverse=True)
    remap = np.full(int(y.max()) + 1, -1, np.int64)
    remap[classes] = np.arange(len(classes))

    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    def std(A):
        return torch.from_numpy(np.clip((A - mu) / sd, -10, 10).astype(np.float32))

    Xtr, Ytr = std(X[fit_rows]).to(dev), torch.from_numpy(yy).to(dev)
    Xin = std(X[inner & tr]).to(dev)
    yin = remap[y[inner & tr]]
    Xte = std(X[te]).to(dev)

    d, K = X.shape[1], len(classes)
    widths = [width // (2 ** i) for i in range(depth)]
    layers, prev = [], d
    for w in widths:
        layers += [nn.Linear(prev, w), nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(drop)]
        prev = w
    body = nn.Sequential(*layers).to(dev)
    if mol is None:
        head = nn.Linear(prev, K).to(dev)
        params = list(body.parameters()) + list(head.parameters())
        def logits(h):
            return head(h)
    else:
        # the class weight matrix is generated from chemistry plus a free
        # residual, as src/molhead.py does
        M = torch.from_numpy(mol[classes].astype(np.float32)).to(dev)
        enc = nn.Sequential(nn.Linear(M.shape[1], 512), nn.GELU(),
                            nn.Linear(512, prev)).to(dev)
        res = nn.Parameter(torch.zeros(K, prev, device=dev))
        logit_scale = nn.Parameter(torch.tensor(2.5, device=dev))
        params = (list(body.parameters()) + list(enc.parameters())
                  + [res, logit_scale])
        def logits(h):
            Wc = Fn.normalize(enc(M) + res, dim=1)
            return logit_scale.exp() * Fn.normalize(h, dim=1) @ Wc.T

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    steps = epochs * max(1, len(Xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.15)
    def snapshot():
        """The best epoch's weights as plain numpy, for src/train_final.py."""
        lin, bn = [], []
        for mod in body:
            if isinstance(mod, nn.Linear):
                lin.append((mod.weight.detach().cpu().numpy().copy(),
                            mod.bias.detach().cpu().numpy().copy()))
            elif isinstance(mod, nn.BatchNorm1d):
                bn.append((mod.running_mean.cpu().numpy().copy(),
                           mod.running_var.cpu().numpy().copy(),
                           mod.weight.detach().cpu().numpy().copy(),
                           mod.bias.detach().cpu().numpy().copy()))
        return {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
                "lin": lin, "bn": bn,
                "head": (head.weight.detach().cpu().numpy().copy(),
                         head.bias.detach().cpu().numpy().copy()),
                "classes": classes.astype(np.int64)}

    best = (-1.0, None, -1, None)
    gstep = 0
    for ep in range(epochs):
        body.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm) - bs + 1, bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr[idx], Ytr[idx]
            if noise > 0:        # the shift between sources is partly additive
                xb = xb + torch.randn_like(xb) * noise
            if mixup > 0:
                lam = float(np.random.beta(mixup, mixup))
                j = torch.randperm(len(xb), device=xb.device)
                xb = lam * xb + (1 - lam) * xb[j]
                lg = logits(body(xb))
                loss = (lam * Fn.cross_entropy(lg, yb, label_smoothing=0.05)
                        + (1 - lam) * Fn.cross_entropy(lg, yb[j], label_smoothing=0.05))
            else:
                loss = Fn.cross_entropy(logits(body(xb)), yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            if gstep < steps - 1:
                sched.step(); gstep += 1
        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            body.eval()
            with torch.inference_mode():
                acc = float((logits(body(Xin)).argmax(1).cpu().numpy() == yin).mean())
                if acc > best[0]:
                    P = (torch.cat([Fn.softmax(logits(body(Xte[i:i + 8192])), 1).cpu()
                                    for i in range(0, len(Xte), 8192)]).numpy()
                         if len(Xte) else np.zeros((0, len(classes)), np.float32))
                    best = (acc, P.astype(np.float32), ep + 1,
                            snapshot() if (export and mol is None) else None)
    print(f"      mlp inner-val {best[0]:.4f} @ep{best[2]}", flush=True)
    return (classes, best[1], best[3]) if export else (classes, best[1])


# ------------------------------------------------------------------ the harness
def run(args) -> None:
    t0 = time.time()
    meta, src, tgt, Z, W = load_all(args.feats, args.shrink,
                                    eig_floor=args.eig_floor)
    y = meta.label.values
    grp = np.asarray(meta.group.values)
    poscon = grp == "poscon"
    print(f"{len(Z)} images, {tgt.sum()} on target plates  ({time.time()-t0:.0f}s)",
          flush=True)

    mol = None
    if any(k.startswith("molmlp") for k in args.models.split(",")):
        from molhead import load_molecular_features
        mol, tags = load_molecular_features(use_ecfp=True, use_moa=True)
        print(f"molecular blocks {tags} -> {mol.shape}", flush=True)

    sources = sorted(set(src))
    todo = args.sources.split(",") if args.sources else sources
    for s in todo:
        te_all, tr_all = src == s, src != s
        # the inner validation source for epoch selection: the smallest training
        # source that has target plates, so both routes have inner rows
        cand = [(int((src == o).sum()), o) for o in sources
                if o != s and (tgt & (src == o)).any()]
        inner_src = min(cand)[1]
        inner = src == inner_src
        for route, layout, tr in (("target", tgt, tr_all & tgt),
                                  ("control", ~tgt, tr_all & ~tgt & poscon)):
            te = te_all & layout
            if not te.any() or not tr.any():
                continue
            X = W if route == "target" else Z
            Xalt = Z if route == "target" else W
            for kind in args.models.split(","):
                if kind in ("hgb", "rf") and route == "target":
                    continue        # 301 classes of trees do not fit in RAM
                # the seed goes in the model name, not the preprocessing tag,
                # so several seeds blend as separate members of one stack
                base = args.alias or kind
                name = base if args.seed == 0 else f"{base}s{args.seed}"
                out = (f"{CACHE}/{name}__{route}__{s}__"
                       f"sh{args.shrink}{args.prep_tag}.npz")
                if os.path.exists(out) and not args.force:
                    continue
                t1 = time.time()
                if kind == "lda":
                    cls, P = fit_lda(X, y, tr, te)
                elif kind == "lda-alt":
                    cls, P = fit_lda(Xalt, y, tr, te)
                elif kind == "hgb":
                    cls, P = fit_hgb(X, y, tr, te)
                elif kind == "rf":
                    cls, P = fit_rf(X, y, tr, te)
                elif kind.startswith("mlp") or kind.startswith("molmlp"):
                    # a trailing -alt feeds the route the other matrix: the MLP's
                    # whole advantage on target plates is robustness to whitening,
                    # so it is worth asking whether it wants whitening at all
                    Xm = Xalt if kind.endswith("-alt") else X
                    # mlp15 / molmlp15: the same model on a 15-epoch one-cycle
                    # schedule. The 80-epoch runs all picked epoch 4 to 12 on the
                    # inner validation source, so the schedule never decayed.
                    digits = "".join(c for c in kind if c.isdigit())
                    cls, P = fit_mlp(Xm, y, tr, te, inner,
                                     mol if kind.startswith("molmlp") else None,
                                     epochs=int(digits) if digits else args.epochs,
                                     seed=args.seed, width=args.width,
                                     depth=args.depth, drop=args.drop,
                                     noise=args.noise, mixup=args.mixup)
                else:
                    raise SystemExit(f"unknown model {kind}")
                acc = float((cls[P.argmax(1)] == y[te]).mean())
                np.savez_compressed(out, probs=P.astype(np.float16),
                                    classes=cls.astype(np.int32),
                                    rows=np.flatnonzero(te).astype(np.int32))
                print(f"  {s:11} {route:7} {kind:7} acc={acc:.4f} "
                      f"({time.time()-t1:.0f}s)", flush=True)
    print(f"done ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=f"{ROOT}/data/features_train_500.npz")
    ap.add_argument("--models", default="lda")
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--eig-floor", type=float, default=0.0)
    ap.add_argument("--alias", default="",
                    help="cache the result under this name instead of the model's, "
                         "so an architecture variant becomes its own stack member")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--noise", type=float, default=0.0,
                    help="Gaussian noise added to the standardised inputs while "
                         "training")
    ap.add_argument("--mixup", type=float, default=0.0, help="beta parameter")
    ap.add_argument("--prep-tag", default="",
                    help="suffix for the cache files, so a different feature file "
                         "or whitening does not overwrite an existing stack")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sources", default="")
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
