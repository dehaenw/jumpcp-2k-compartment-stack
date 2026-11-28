"""Fit the submitted stack on all nine public sources and export one bundle.

The configuration is the third row of the selection ladder in NOTES.md: the
member set chosen on the leave-one-source-out folds, equal weights within each
route, nothing else tuned. Nothing from sources 4, 6, 9 or 13 is touched -- those
are the private test sources and are not in this data at all.

The MLPs are exported as plain numpy arrays (weights, folded BatchNorm statistics,
and the standardiser), so `submission.py` needs scikit-learn and numpy but not
torch. `mlp_roundtrip` checks the numpy forward against the torch module it came
from before anything is written.

Each MLP still excludes one training source, the one its epoch was chosen on, so
the fitted model matches the measured procedure exactly rather than quietly
getting an extra source of data.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np, pandas as pd, joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stack import load_all, fit_lda, fit_hgb, fit_mlp, mlp_forward
from loso import lda, TGT_MIN_IMAGES

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATS = f"{ROOT}/data/feat_c438_avg.npz"
OUT = f"{ROOT}/models/final_bundle.joblib"
SHRINK = 0.05
SEEDS = 7

# (member name, kind, which matrix, dropout). "Z" is the per-plate centred matrix
# and "W" the regularised robust z plus shrunk per-(source, layout) whitening.
# Equal weights within each route.
PLAN = {
    "control": [("lda", "lda", "Z", None),
                ("hgb", "hgb", "Z", None),
                ("mlp_d07", "mlp", "W", 0.7),
                ("mlp_d03", "mlp", "W", 0.3)],
    "target": [("mlp_d07_w", "mlp", "W", 0.7),
               ("mlp_d07_z", "mlp", "Z", 0.7),
               ("mlp_d03_w", "mlp", "W", 0.3)],
}


def mlp_roundtrip(w: dict, X: np.ndarray, P_ref: np.ndarray) -> float:
    """Largest absolute disagreement between the numpy forward and torch's."""
    lg = mlp_forward(w, X)
    e = np.exp(lg - lg.max(1, keepdims=True))
    return float(np.abs(e / e.sum(1, keepdims=True) - P_ref).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=FEATS)
    ap.add_argument("--out", default="")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--cnn", default="",
                    help="a control-route CNN from src/train_final_cnn.py to embed "
                         "as a seventh member; worth +0.0060 of LOSO test mix and "
                         "the only reason the container needs torch")
    ap.add_argument("--exclude", default="",
                    help="hold this source out of the fit; used by "
                         "src/verify_submission.py to check that the submission "
                         "path reproduces that source's leave-one-out number")
    args = ap.parse_args()
    args.out = args.out or (OUT if not args.exclude
                            else OUT.replace(".joblib", f"_no_{args.exclude}.joblib"))
    t0 = time.time()

    meta, src, tgt, Z, W = load_all(args.feats, SHRINK)
    keep = (src != args.exclude) if args.exclude else np.ones(len(src), bool)
    if args.exclude:
        print(f"holding out {args.exclude}: fitting on {keep.sum()} of {len(src)} images")
    names = [str(x) for x in np.load(args.feats, allow_pickle=True)["feature_names"]]
    y = meta.label.values
    grp = np.asarray(meta.group.values)
    poscon = grp == "poscon"
    mats = {"Z": Z, "W": W}

    # the source whose exclusion lets each MLP's epoch be chosen honestly: the
    # smallest source that has target plates, so both routes have inner rows
    sources = sorted(set(src))
    inner_src = min((int((src == s).sum()), s) for s in sources
                    if (tgt & (src == s)).any() and s != args.exclude)[1]
    inner = src == inner_src
    print(f"{len(Z)} images, {len(names)} features, inner validation source "
          f"{inner_src}  ({time.time()-t0:.0f}s)", flush=True)

    bundle = {"feature_names": names, "shrink": SHRINK,
              "tgt_min_images": TGT_MIN_IMAGES, "seeds": args.seeds,
              "epochs": args.epochs, "routes": {}}
    none_te = np.zeros(len(Z), bool)

    for route, plan in PLAN.items():
        rows = keep & (tgt if route == "target" else (~tgt) & poscon)
        classes = np.unique(y[rows])
        print(f"\n{route}: {rows.sum()} images, {len(classes)} classes", flush=True)
        members = []
        for name, kind, mat, drop in plan:
            X = mats[mat]
            t1 = time.time()
            if kind == "lda":
                m = lda().fit(X[rows], y[rows])
                members.append({"name": name, "kind": "sk", "input": mat,
                                "model": m, "classes": m.classes_})
            elif kind == "hgb":
                from sklearn.ensemble import HistGradientBoostingClassifier
                m = HistGradientBoostingClassifier(
                    max_iter=300, early_stopping=True, random_state=0
                ).fit(X[rows], y[rows])
                members.append({"name": name, "kind": "sk", "input": mat,
                                "model": m, "classes": m.classes_})
            else:
                # a few training rows are passed as the "test" set purely so each
                # fit returns torch's own probabilities for them, which the
                # exported numpy weights then have to reproduce exactly
                probe_rows = np.flatnonzero(rows)[:512]
                probe_mask = np.zeros(len(X), bool)
                probe_mask[probe_rows] = True
                ws, err = [], 0.0
                for sd in range(args.seeds):
                    cls, P_torch, w = fit_mlp(X, y, rows, probe_mask, inner, None,
                                              epochs=args.epochs, seed=sd, drop=drop,
                                              export=True)
                    assert w is not None and np.array_equal(w["classes"], cls)
                    err = max(err, mlp_roundtrip(w, X[probe_rows], P_torch))
                    ws.append(w)
                print(f"    numpy forward vs torch: max |dp| = {err:.2e}",
                      flush=True)
                assert err < 1e-4, f"the exported MLP does not match torch ({err})"
                members.append({"name": name, "kind": "mlp", "input": mat,
                                "weights": ws, "classes": ws[0]["classes"]})
            print(f"  {name:10} {kind:3} on {mat}  ({time.time()-t1:.0f}s)",
                  flush=True)
        if route == "control" and args.cnn:
            # stored as numpy so the bundle unpickles without torch; infer.cnn_member
            # rebuilds the tensors only when it actually runs the CNN
            import torch
            ck = torch.load(args.cnn, map_location="cpu", weights_only=False)
            cc = np.asarray(ck["classes"]).astype(classes.dtype)
            assert np.array_equal(cc, classes), (
                f"the CNN was fitted on {len(cc)} classes and this route has "
                f"{len(classes)}; refit it with the same --exclude")
            assert (ck["excluded"] or "") == args.exclude, (
                f"the CNN held out {ck['excluded']} and this bundle holds out "
                f"{args.exclude or 'nothing'}")
            members.append({"name": "cnn", "kind": "cnn", "input": None,
                            "classes": classes, "d_emb": ck["d_emb"], "tiles": 4,
                            "adapt_tiles": 1,
                            "state": {k: v.numpy() for k, v in ck["state"].items()}})
            print(f"  {'cnn':10} resnet18 on 250px tiles, {ck['epochs']} epochs, "
                  f"{ck['train_rows']} images  ({os.path.basename(args.cnn)})",
                  flush=True)

        bundle["routes"][route] = {"classes": classes, "members": members,
                                   "weight": 1.0 / len(members)}

    bundle["control_classes"] = np.unique(y[keep & poscon])
    prior = float(np.isin(y[keep & tgt], bundle["control_classes"]).mean())
    bundle["target_control_prior"] = prior
    print(f"\ncontrol classes {len(bundle['control_classes'])}, "
          f"their share of target plates {prior:.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)
    mb = os.path.getsize(args.out) / 1e6
    print(f"saved {args.out}  ({mb:.1f} MB, {(time.time()-t0)/60:.1f} min)")
    print("TRAIN_FINAL_DONE", flush=True)


if __name__ == "__main__":
    main()
