"""Compose the generalist and the 301-way TARGET specialist into one predictor.

Routing is decided by the plate-size rule in src/plate_prior.py, which is
available at test time from `test_metadata` alone:

  * images NOT on a JUMP-Target plate -> generalist CNN + generalist features,
    label space restricted to the 1,934 compounds seen off target plates;
  * images ON a JUMP-Target plate     -> the same generalist pair *and* the
    specialist pair, all four restricted to the 301 compounds that occur there.

Blending happens inside the 301-class space for target plates, which is the
only place the specialist is defined. Everything is averaged as log-softmax, a
product of calibrated probabilities, because the models' logit scales differ.
Three mixing weights are swept, so treat the final number as mildly optimistic.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.special import log_softmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plate_prior import infer_target_plates, build_label_masks
from train_baseline import report, TEST_MIX, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_scores(path: str):
    z = np.load(path, allow_pickle=True)
    cls = z["classes"] if "classes" in z.files else np.arange(z["scores"].shape[1])
    return z["scores"].astype(np.float32), np.asarray(cls)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn-gen", required=True)
    ap.add_argument("--feat-gen", required=True)
    ap.add_argument("--cnn-spec", default="")
    ap.add_argument("--feat-spec", default="")
    ap.add_argument("--out", default=f"{ROOT}/data/compose.json")
    ap.add_argument("--poscon-only-off-target", action="store_true",
                    help="off target plates, predict only the 8 positive controls. "
                         "Gives up REST (9% of the test set, ~0.002 accuracy) to stop "
                         "1,926 rare compounds acting as distractors for POSCON -- what "
                         "the leaderboard's top entry does.")
    args = ap.parse_args()

    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    src = meta.Metadata_Source.values
    tr_rows = np.where(src != VAL_SOURCE)[0]
    va_rows = np.where(src == VAL_SOURCE)[0]
    itp = np.zeros(len(meta), dtype=bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_target, elsewhere = build_label_masks(meta.label.values[tr_rows], itp[tr_rows])
    tgt_cols = np.where(on_target)[0]
    oth_cols = np.where(elsewhere)[0]
    if args.poscon_only_off_target:
        poscon = np.unique(meta.label.values[(meta.group == "poscon").values])
        oth_cols = np.intersect1d(oth_cols, poscon)
        print(f"off-target-plate candidates restricted to {len(oth_cols)} positive controls")

    yva, gva = meta.label.values[va_rows], meta.group.values[va_rows]
    on_tp = itp[va_rows]                      # which val rows sit on target plates
    print(f"val {len(va_rows)}  on target plates {on_tp.sum()}  elsewhere {(~on_tp).sum()}")

    Cg, _ = load_scores(args.cnn_gen)
    Fg, _ = load_scores(args.feat_gen)
    assert Cg.shape[1] == Fg.shape[1] == 2000

    # ---- region A: everything not on a target plate, 1934 candidates ----------
    A_c = log_softmax(Cg[~on_tp][:, oth_cols], axis=1)
    A_f = log_softmax(Fg[~on_tp][:, oth_cols], axis=1)

    # ---- region B: target plates, 301 candidates -----------------------------
    B_c = log_softmax(Cg[on_tp][:, tgt_cols], axis=1)
    B_f = log_softmax(Fg[on_tp][:, tgt_cols], axis=1)
    B_cs = B_fs = None
    if args.cnn_spec:
        s, cls = load_scores(args.cnn_spec)
        assert np.array_equal(cls, tgt_cols), "specialist class order differs"
        B_cs = log_softmax(s, axis=1)
        assert len(B_cs) == on_tp.sum()
    if args.feat_spec:
        s, cls = load_scores(args.feat_spec)
        assert np.array_equal(cls, tgt_cols), "specialist class order differs"
        B_fs = log_softmax(s, axis=1)
        assert len(B_fs) == on_tp.sum()

    def evaluate(a: float, b: float, c: float, label: str, quiet: bool = False):
        pred = np.zeros(len(va_rows), dtype=np.int64)
        pred[~on_tp] = oth_cols[(a * A_c + (1 - a) * A_f).argmax(1)]
        gen_B = a * B_c + (1 - a) * B_f
        if c > 0 and (B_cs is not None or B_fs is not None):
            if B_cs is not None and B_fs is not None:
                spec_B = b * B_cs + (1 - b) * B_fs
            else:
                spec_B = B_cs if B_cs is not None else B_fs
            fin_B = c * spec_B + (1 - c) * gen_B
        else:
            fin_B = gen_B
        pred[on_tp] = tgt_cols[fin_B.argmax(1)]
        r = report(label, yva, pred, gva) if not quiet else {
            "acc": float((yva == pred).mean()),
            **{g: float((yva[gva == g] == pred[gva == g]).mean()) for g in TEST_MIX},
        }
        if quiet:
            r["proxy"] = sum(TEST_MIX[g] * r[g] for g in TEST_MIX if np.isfinite(r[g]))
            r["name"] = label
        return {**r, "a": a, "b": b, "c": c}

    base = evaluate(0.7, 0.0, 0.0, "generalist only (a=0.7)")
    grid = []
    for a in (0.5, 0.6, 0.7, 0.8):
        for b in ((0.0, 0.3, 0.5, 0.7, 1.0) if (B_cs is not None and B_fs is not None) else (0.5,)):
            for c in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
                grid.append(evaluate(a, b, c, f"a={a} b={b} c={c}", quiet=True))
    best = max(grid, key=lambda r: r["proxy"])
    print("\ntop 8 of the mixing sweep (a: cnn-vs-feature, b: spec cnn-vs-feature, "
          "c: specialist weight on target plates)")
    for r in sorted(grid, key=lambda r: -r["proxy"])[:8]:
        print(f"  a={r['a']:.1f} b={r['b']:.1f} c={r['c']:.1f}  proxy={r['proxy']:.4f} "
              f"poscon={r['poscon']:.4f} target={r['target']:.4f} rest={r['rest']:.4f}")
    print()
    final = evaluate(best["a"], best["b"], best["c"], "BEST composed")
    print(f"\ngeneralist only: proxy={base['proxy']:.4f} target={base['target']:.4f}")
    print(f"composed       : proxy={final['proxy']:.4f} target={final['target']:.4f} "
          f"({final['proxy']-base['proxy']:+.4f})")
    json.dump({"base": base, "best": final, "grid": grid,
               "inputs": {k: (os.path.basename(v) if isinstance(v, str) else v)
                          for k, v in vars(args).items() if v}},
              open(args.out, "w"), indent=1)
    print(f"saved {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
