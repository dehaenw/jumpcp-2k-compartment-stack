"""Early signal: whole-plate normalisation (no controls needed) + classifier.

Per-plate robust z-scoring computed from *all* wells on the plate. This is
transductive but permitted — test images arrive with their plate ids, so the
same statistics are computable at inference. Serves as the ablation against
control-based normalisation in train_baseline.py.
"""
from __future__ import annotations
import argparse, sys, os, time, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import ControlNormalizer, SourceSphering
from plate_prior import infer_target_plates, build_label_masks, restrict
from train_baseline import prep, report, TEST_MIX, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", choices=("none", "plate", "plate+sphere"), default="plate+sphere")
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--skip-lda", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ft = np.load(f"{ROOT}/data/features_train.npz", allow_pickle=True)
    names = [str(x) for x in ft["feature_names"]]
    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    X = prep(ft["features"], names)
    print(f"loaded {X.shape}  ({time.time()-t0:.0f}s)")

    src = meta.Metadata_Source.values; bat = meta.Metadata_Batch.values
    pla = meta.Metadata_Plate.values; y = meta.label.values; grp = meta.group.values
    tr = src != VAL_SOURCE; va = ~tr

    if args.norm == "none":
        mu, sd = X[tr].mean(0), X[tr].std(0)
        Z = (X - mu) / np.where(sd > 1e-6, sd, 1.0)
    else:
        # fit per-plate stats on each split's own wells, as at test time
        Z = np.empty_like(X)
        for sel in (tr, va):
            cn = ControlNormalizer(min_controls=8).fit(X[sel], src[sel], bat[sel], pla[sel])
            Z[sel] = cn.transform(X[sel], src[sel], bat[sel], pla[sel])
        if args.norm == "plate+sphere":
            for sel in (tr, va):
                sp = SourceSphering(reg=args.reg).fit(Z[sel], src[sel])
                Z[sel] = sp.transform(Z[sel], src[sel])
    print(f"normalisation: {args.norm}")

    itp = np.zeros(len(meta), dtype=bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_t, elsew = build_label_masks(y[tr], itp[tr])
    print(f"plate masks: on-target={on_t.sum()} elsewhere={elsew.sum()};  "
          f"val on target plates={itp[va].sum()}/{va.sum()}")
    print(f"train n={tr.sum()} val n={va.sum()}  val mix={dict(pd.Series(grp[va]).value_counts())}")

    Ztr, Zva, ytr, yva, gva = Z[tr], Z[va], y[tr], y[va], grp[va]
    results = []

    def ev(name, sc):
        results.append(report(name, yva, sc.argmax(1), gva))
        results.append(report(name + " +plate-mask", yva,
                              restrict(sc, itp[va], on_t, elsew).argmax(1), gva))

    from sklearn.preprocessing import normalize as l2
    K = 2000
    C = np.zeros((K, Ztr.shape[1]), dtype=np.float32); cnt = np.zeros(K)
    np.add.at(C, ytr, Ztr); np.add.at(cnt, ytr, 1)
    seen = cnt > 0; C[seen] /= cnt[seen, None]
    sc = (l2(Zva) @ l2(C).T).astype(np.float32); sc[:, ~seen] = -1e9
    ev("cosine-centroid", sc)

    if not args.skip_lda:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
        t = time.time()
        lda = LDA(solver="eigen", shrinkage="auto").fit(Ztr, ytr)
        full = np.full((len(Zva), K), -1e9, dtype=np.float32)
        full[:, lda.classes_] = lda.decision_function(Zva).astype(np.float32)
        print(f"  (LDA fit {time.time()-t:.0f}s)")
        ev("LDA(shrinkage)", full)

    json.dump(results, open(f"{ROOT}/data/quick_eval_{args.norm}.json", "w"), indent=1)
    print(f"\nchance 0.0005 | published best overall 0.260, POSCON 0.665, TARGET 0.035, REST 0.004")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
