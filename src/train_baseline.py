"""Baseline: handcrafted features -> control normalisation -> sphering -> classifier.

Validation protocol mirrors the leaderboard. Source 2 is held out as an
"unseen source": its normaliser and sphering are fitted only on source-2
negative controls, exactly as a submission would fit them on the test
sources' controls inside adapt(). Nothing from source 2's labels is used.
"""
from __future__ import annotations
import argparse, sys, os, time, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import ControlNormalizer, SourceSphering
from plate_prior import infer_target_plates, build_label_masks, restrict

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAL_SOURCE = "source_2"
# private-test subset proportions from Table 1 of the challenge report
TEST_MIX = {"poscon": 16691 / 46150, "target": 25352 / 46150, "rest": 4107 / 46150}


def load() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, list[str]]:
    ft = np.load(f"{ROOT}/data/features_train.npz", allow_pickle=True)
    fn = np.load(f"{ROOT}/data/features_negcons.npz", allow_pickle=True)
    names = [str(x) for x in ft["feature_names"]]
    tr = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    nc = np.load(f"{ROOT}/data/raw/negcons/200x200/negcons_train_data_metadata.npz",
                 allow_pickle=True)
    ncd = pd.DataFrame({"Metadata_Source": nc["source_id"], "Metadata_Batch": nc["batch_id"],
                        "Metadata_Plate": nc["plate_id"]})
    return tr, ft["features"], ncd, fn["features"], names


def prep(X: np.ndarray, names: list[str]) -> np.ndarray:
    """Variance-stabilise the heavy-tailed, non-negative features."""
    X = X.copy()
    for i, n in enumerate(names):
        if any(k in n for k in ("integrated", "area", "perim", "eqdiam", "n_obj",
                                "_max", "_in", "_out", "std", "mad")):
            c = X[:, i]
            if c.min() >= 0:
                X[:, i] = np.log1p(c)
    X[~np.isfinite(X)] = 0.0
    return X


def normalise_block(Xtr_feat, meta, Xnc_feat, ncmeta, sources, reg, n_comp):
    """Fit normaliser+sphering on the controls of `sources`, apply to their wells."""
    nsel = ncmeta.Metadata_Source.isin(sources).values
    tsel = meta.Metadata_Source.isin(sources).values
    cn = ControlNormalizer().fit(Xnc_feat[nsel], ncmeta.Metadata_Source.values[nsel],
                                ncmeta.Metadata_Batch.values[nsel],
                                ncmeta.Metadata_Plate.values[nsel])
    Znc = cn.transform(Xnc_feat[nsel], ncmeta.Metadata_Source.values[nsel],
                       ncmeta.Metadata_Batch.values[nsel], ncmeta.Metadata_Plate.values[nsel])
    Z, lv = cn.transform(Xtr_feat[tsel], meta.Metadata_Source.values[tsel],
                         meta.Metadata_Batch.values[tsel], meta.Metadata_Plate.values[tsel],
                         return_levels=True)
    sp = SourceSphering(reg=reg, n_components=n_comp).fit(Znc, ncmeta.Metadata_Source.values[nsel])
    S = sp.transform(Z, meta.Metadata_Source.values[tsel])
    return S, tsel, dict(zip(*np.unique(lv, return_counts=True)))


def report(name, yt, yp, groups):
    acc = float((yt == yp).mean())
    per = {}
    for g in ("poscon", "target", "rest"):
        s = groups == g
        per[g] = float((yt[s] == yp[s]).mean()) if s.sum() else float("nan")
    proxy = sum(TEST_MIX[g] * per[g] for g in TEST_MIX if np.isfinite(per[g]))
    print(f"  {name:<24} acc={acc:.4f}  poscon={per['poscon']:.4f} "
          f"target={per['target']:.4f} rest={per['rest']:.4f}  test-mix-proxy={proxy:.4f}")
    return {"name": name, "acc": acc, **per, "proxy": proxy}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--n-comp", type=int, default=0)
    ap.add_argument("--no-sphering", action="store_true")
    args = ap.parse_args()
    n_comp = args.n_comp or None

    t0 = time.time()
    meta, Xraw, ncmeta, Xnc_raw, names = load()
    print(f"loaded: train {Xraw.shape}  negcons {Xnc_raw.shape}  ({time.time()-t0:.0f}s)")
    X, Xnc = prep(Xraw, names), prep(Xnc_raw, names)

    train_sources = sorted(set(meta.Metadata_Source) - {VAL_SOURCE})
    print(f"train sources: {train_sources}\nval source: {VAL_SOURCE}")

    if args.no_sphering:
        # ablation: plate normalisation only, no per-source whitening
        def block(srcs):
            nsel = ncmeta.Metadata_Source.isin(srcs).values
            tsel = meta.Metadata_Source.isin(srcs).values
            cn = ControlNormalizer().fit(Xnc[nsel], ncmeta.Metadata_Source.values[nsel],
                                         ncmeta.Metadata_Batch.values[nsel],
                                         ncmeta.Metadata_Plate.values[nsel])
            Z, lv = cn.transform(X[tsel], meta.Metadata_Source.values[tsel],
                                 meta.Metadata_Batch.values[tsel],
                                 meta.Metadata_Plate.values[tsel], return_levels=True)
            return Z, tsel, dict(zip(*np.unique(lv, return_counts=True)))
        Str, tr_sel, lv_tr = block(train_sources)
        Sva, va_sel, lv_va = block([VAL_SOURCE])
    else:
        Str, tr_sel, lv_tr = normalise_block(X, meta, Xnc, ncmeta, train_sources, args.reg, n_comp)
        Sva, va_sel, lv_va = normalise_block(X, meta, Xnc, ncmeta, [VAL_SOURCE], args.reg, n_comp)
    print(f"normalisation levels  train={lv_tr}  val={lv_va}")
    print(f"feature dims after pipeline: {Str.shape[1]}")

    ytr = meta.label.values[tr_sel]; yva = meta.label.values[va_sel]
    gva = meta.group.values[va_sel]
    print(f"train n={len(ytr)} ({len(np.unique(ytr))} classes)  val n={len(yva)} "
          f"({len(np.unique(yva))} classes)")
    print(f"val group mix: {dict(pd.Series(gva).value_counts())}")

    # plate-type masks, learned from the training sources only
    itp = np.zeros(len(meta), dtype=bool)
    for src, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_target, elsewhere = build_label_masks(meta.label.values[tr_sel], itp[tr_sel])
    itp_va = itp[va_sel]
    print(f"plate masks: target-plate candidates={on_target.sum()} "
          f"other-plate candidates={elsewhere.sum()}; "
          f"val images on target plates={itp_va.sum()}/{len(itp_va)}")

    results = []

    def evaluate(name, scores):
        results.append(report(name, yva, scores.argmax(1), gva))
        m = restrict(scores, itp_va, on_target, elsewhere)
        results.append(report(name + " +plate-mask", yva, m.argmax(1), gva))

    # 1. cosine nearest class centroid
    from sklearn.preprocessing import normalize as l2
    K = 2000
    C = np.zeros((K, Str.shape[1]), dtype=np.float32)
    cnt = np.zeros(K)
    np.add.at(C, ytr, Str); np.add.at(cnt, ytr, 1)
    seen = cnt > 0
    C[seen] /= cnt[seen, None]
    sc = l2(Sva) @ l2(C).T
    sc[:, ~seen] = -1e9
    evaluate("cosine-centroid", sc)

    # 2. shrinkage LDA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    t = time.time()
    lda = LDA(solver="eigen", shrinkage="auto")
    lda.fit(Str, ytr)
    df_ = lda.decision_function(Sva)
    full = np.full((len(Sva), K), -1e9, dtype=np.float32)
    full[:, lda.classes_] = df_
    print(f"    (LDA fit {time.time()-t:.0f}s)")
    evaluate("LDA(shrinkage=auto)", full)

    json.dump(results, open(f"{ROOT}/data/baseline_results.json", "w"), indent=1)
    print(f"\nchance = {1/2000:.4f};  published best overall = 0.260 (ARM-BN)")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
