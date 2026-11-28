"""Combine the CNN and the handcrafted-feature model on the held-out source.

The two make different mistakes: the CNN is stronger on the 8 positive controls
(whose phenotypes are gross and visual) while the feature model is stronger on
the 293 JUMP-Target compounds (whose signal is a small shift in a measured
quantity). Both score files hold *unmasked* logits for the same source-2 rows,
so the plate-type mask is applied after combining.

Scores are averaged as log-softmax -- i.e. a product of calibrated
probabilities -- because the two models' logit scales are unrelated.
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy.special import log_softmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plate_prior import infer_target_plates, build_label_masks, restrict
from train_baseline import report, VAL_SOURCE

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="")
    ap.add_argument("--feat", default="")
    args = ap.parse_args()
    cnn_f = args.cnn or sorted(glob.glob(f"{ROOT}/data/cnn_*_scores.npz"),
                               key=os.path.getmtime)[-1]
    feat_f = args.feat or sorted(glob.glob(f"{ROOT}/data/molhead_*_scores.npz"),
                                 key=os.path.getmtime)[-1]
    print(f"cnn  {os.path.basename(cnn_f)}\nfeat {os.path.basename(feat_f)}")

    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    src = meta.Metadata_Source.values
    tr_rows = np.where(src != VAL_SOURCE)[0]
    va_rows = np.where(src == VAL_SOURCE)[0]
    itp = np.zeros(len(meta), dtype=bool)
    for s, d in meta.groupby("Metadata_Source"):
        itp[d.index.values] = infer_target_plates(d.Metadata_Plate.values)
    on_target, elsewhere = build_label_masks(meta.label.values[tr_rows], itp[tr_rows])
    yva, gva = meta.label.values[va_rows], meta.group.values[va_rows]

    zc = np.load(cnn_f, allow_pickle=True)
    zf = np.load(feat_f, allow_pickle=True)
    assert np.array_equal(zc["rows"], va_rows), "CNN scores cover different rows"
    A = log_softmax(zc["scores"].astype(np.float32), axis=1)
    B = log_softmax(zf["scores"].astype(np.float32), axis=1)
    print(f"cnn variant={zc['variant']}  feat variant={zf['variant']}  shapes {A.shape} {B.shape}")

    rows = []
    for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
        S = restrict(w * A + (1 - w) * B, itp[va_rows], on_target, elsewhere)
        rows.append({"w_cnn": float(w), **report(f"w_cnn={w:.1f}", yva, S.argmax(1), gva)})
    best = max(rows, key=lambda r: r["proxy"])
    print(f"\nBEST w_cnn={best['w_cnn']:.1f} proxy={best['proxy']:.4f} "
          f"poscon={best['poscon']:.4f} target={best['target']:.4f} rest={best['rest']:.4f}")
    json.dump({"best": best, "sweep": rows, "cnn": os.path.basename(cnn_f),
               "feat": os.path.basename(feat_f)},
              open(f"{ROOT}/data/ensemble.json", "w"), indent=1)
    print(f"saved data/ensemble.json")


if __name__ == "__main__":
    main()
