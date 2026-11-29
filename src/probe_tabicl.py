"""Does a tabular foundation model beat the target route's three-MLP blend?

The target route carries 55% of the test mix at 0.138 and is where all the
remaining headroom is. It is also 301 classes with a median of 76 training rows
each, which on paper is the regime where in-context tabular models beat
gradient boosting and MLPs. This script asks the only version of that question
worth asking.

Adding TabICL as a *fourth* member is not worth measuring: a +0.02 member gain
diluted over three equal members, weighted by the TARGET subset's 0.549 share
and then discounted by its ~0.57 leave-one-source-out-to-leaderboard transfer
ratio, is +0.002 on the board. So the bar here is the blend, not a member:
TabICL has to beat the equal-weight average of m7 + m7a + m3 (seven seeds each)
on the same held-out source and the same rows, by enough to survive that 0.57.

Both the fold and the feature matrix come from `stack.load_all`, the same
function the cached numbers were measured with, so the baseline is read from
`data/stack/*.npz` rather than retyped.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stack import load_all, CACHE

N_CLASSES = 2000
TARGET_MEMBERS = ("m7", "m7a", "m3")        # the submitted target route
SEEDS = 7


def blend_baseline(held: str, rows: np.ndarray, y: np.ndarray, suffix: str):
    """The submitted three-member target-route blend, on exactly `rows`.

    Returns its accuracy, each member's accuracy alone, and the blended
    probabilities, so a new member can be averaged in and the blend re-scored --
    the CNN was worse than the feature blend on seven of nine sources and still
    worth +0.006, so being beaten alone does not settle the question.
    """
    acc_of, P_sum = {}, None
    for base in TARGET_MEMBERS:
        names = [base] + [f"{base}s{i}" for i in range(1, SEEDS)]
        Pm = None
        for nm in names:
            f = f"{CACHE}/{nm}__target__{held}__{suffix}.npz"
            if not os.path.exists(f):
                raise SystemExit(f"missing cached member {os.path.basename(f)}")
            z = np.load(f)
            assert np.array_equal(z["rows"], rows), f"{nm}: cached rows differ"
            P = np.zeros((len(rows), N_CLASSES), np.float32)
            P[:, z["classes"]] = z["probs"].astype(np.float32)
            Pm = P if Pm is None else Pm + P
        Pm /= len(names)
        acc_of[base] = float((Pm.argmax(1) == y[rows]).mean())
        P_sum = Pm if P_sum is None else P_sum + Pm
    P_sum /= len(TARGET_MEMBERS)
    return float((P_sum.argmax(1) == y[rows]).mean()), acc_of, P_sum


def run_tabicl(Xtr, ytr, Xte, n_estimators, device, seed, many=True):
    from tabicl import TabICLClassifier
    clf = TabICLClassifier(n_estimators=n_estimators, device=device,
                           support_many_classes=many, random_state=seed,
                           offload_mode="auto", verbose=True)
    t = time.time()
    clf.fit(Xtr, ytr)
    fit_s = time.time() - t
    t = time.time()
    P = clf.predict_proba(Xte)
    return P, clf.classes_, fit_s, time.time() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", default="source_7",
                    help="the held-out source; source_7's target accuracy "
                         "0.1401 is the closest of the nine to the 0.1379 mean")
    ap.add_argument("--feats", default=f"{ROOT}/data/feat_c438_avg.npz")
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--suffix", default="sh0.05_c438")
    ap.add_argument("--pca", type=int, default=0,
                    help="reduce to this many dimensions first; TabICL was "
                         "pretrained on <=100 features and ours is 438")
    ap.add_argument("--n-estimators", type=int, default=2)
    ap.add_argument("--matrix", default="W", choices=("W", "Z"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subsample", type=int, default=0,
                    help="cap the context at this many rows, for timing only")
    a = ap.parse_args()

    meta, src, tgt, Z, W = load_all(a.feats, a.shrink)
    y = meta.label.values
    X = {"W": W, "Z": Z}[a.matrix]
    tr = (src != a.held) & tgt
    te = (src == a.held) & tgt
    rows = np.flatnonzero(te).astype(np.int32)
    if not te.any():
        raise SystemExit(f"{a.held} has no target plates")

    base_acc, per_member, P_base = blend_baseline(a.held, rows, y, a.suffix)
    print(f"held out {a.held}: {tr.sum():,} context rows, {te.sum():,} test rows, "
          f"{len(set(y[tr]))} classes, {X.shape[1]} features")
    print("  the bar, on these exact rows:")
    for k, v in per_member.items():
        print(f"    {k:4} alone                 {v:.4f}")
    print(f"    equal-weight blend of 3    {base_acc:.4f}   <- beat this")

    Xtr, ytr, Xte = X[tr], y[tr], X[te]
    if a.subsample and a.subsample < len(Xtr):
        rs = np.random.RandomState(0)
        keep = rs.choice(len(Xtr), a.subsample, replace=False)
        Xtr, ytr = Xtr[keep], ytr[keep]
        print(f"  context subsampled to {len(Xtr):,} rows (timing only)")
    if a.pca:
        from sklearn.decomposition import PCA
        t = time.time()
        p = PCA(n_components=a.pca, random_state=0).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        print(f"  PCA to {a.pca} dims, {p.explained_variance_ratio_.sum():.3f} "
              f"of variance ({time.time()-t:.0f}s)")

    print(f"\ntabicl n_estimators={a.n_estimators} on {a.device}", flush=True)
    Pt, cls, fit_s, pred_s = run_tabicl(Xtr, ytr, Xte, a.n_estimators,
                                       a.device, a.seed)
    P = np.zeros((len(rows), N_CLASSES), np.float32)
    P[:, cls.astype(int)] = Pt.astype(np.float32)
    acc = float((P.argmax(1) == y[te]).mean())
    print(f"\n  tabicl alone               {acc:.4f}   "
          f"(fit {fit_s:.0f}s, predict {pred_s:.0f}s)")
    d = acc - base_acc
    print(f"  against the blend          {d:+.4f}")
    if d > 0:
        print(f"  if it replaced the route:  {d*0.5493:+.4f} on the LOSO test "
              f"mix, {d*0.5493*0.57:+.4f} projected on the leaderboard")

    # the question being beaten alone does not settle: is it decorrelated enough
    # to raise the blend anyway, as the CNN did on the control route?
    four = (P_base * len(TARGET_MEMBERS) + P) / (len(TARGET_MEMBERS) + 1)
    acc4 = float((four.argmax(1) == y[te]).mean())
    print(f"  blend of 4 with tabicl     {acc4:.4f}   ({acc4-base_acc:+.4f} "
          f"against the blend of 3)")
    g = acc4 - base_acc
    print(f"  that is worth              {g*0.5493:+.4f} on the LOSO test mix, "
          f"{g*0.5493*0.57:+.4f} projected on the leaderboard")
    # how often it is right where the blend is wrong, which is what a member is for
    ok_b, ok_t = P_base.argmax(1) == y[te], P.argmax(1) == y[te]
    print(f"  tabicl right where the blend is wrong: "
          f"{int((ok_t & ~ok_b).sum())} of {int((~ok_b).sum())} images "
          f"({(ok_t & ~ok_b).mean():.4f} of all)")


if __name__ == "__main__":
    main()
