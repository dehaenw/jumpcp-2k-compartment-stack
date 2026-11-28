"""Does the content-based router catch a large plate that is really a control plate?

The public data cannot answer this directly: every public compound plate has at
most 202 images and every public target plate at least 314, so the count rule is
never wrong here. Large control plates are therefore simulated the way the rank-1
entry simulates them -- pool ten public compound plates into one -- and the test
asks two things of the EM control-share estimate:

  1. every simulated large control plate is recognised (share > 0.2), and
  2. no real target plate is moved (share < 0.2).

A false positive is far worse than a false negative, because it would take a real
target plate's 301 candidate labels down to 8.
"""
from __future__ import annotations
import sys, os, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stack import load_all
from loso import lda, normalise, whiten
from train_baseline import prep
from router import control_share

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POOL = 10


def main() -> None:
    t0 = time.time()
    meta, src, tgt, Z, W = load_all(f"{ROOT}/data/features_train_500.npz", 0.05)
    z = np.load(f"{ROOT}/data/features_train_500.npz", allow_pickle=True)
    F_prep = prep(z["features"].astype(np.float32),
                  [str(x) for x in z["feature_names"]])
    F_prep[~np.isfinite(F_prep)] = 0.0
    y = meta.label.values
    grp = np.asarray(meta.group.values)
    plate = np.char.add(np.char.add(src, "/"), meta.Metadata_Plate.values.astype(str))
    plate_key = plate
    poscon = grp == "poscon"
    ctrl_classes = np.unique(y[poscon])
    print(f"loaded ({time.time()-t0:.0f}s); {len(ctrl_classes)} control classes")

    m = lda().fit(W[tgt], y[tgt])
    prior = float(m.priors_[np.isin(m.classes_, ctrl_classes)].sum())
    print(f"301-class model fitted, control prior {prior:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # 1. real target plates must stay
    shares = []
    for p in np.unique(plate[tgt]):
        sel = tgt & (plate == p)
        shares.append(control_share(m.predict_proba(W[sel]), 
                                    np.isin(m.classes_, ctrl_classes), prior))
    shares = np.array(shares)
    print(f"\nreal target plates (n={len(shares)}): share "
          f"min={shares.min():.3f} median={np.median(shares):.3f} "
          f"max={shares.max():.3f}; moved at >0.2: {(shares > 0.2).sum()}")

    # 2. simulated large control plates must move. A pooled plate would be
    #    *classified* as a target plate, so it would also be whitened in its
    #    source's target-layout group -- the first version of this test whitened
    #    it with the control-layout group instead, which is the wrong input for
    #    this model and made the estimator look useless (15 of 141 caught).
    rng = np.random.default_rng(0)
    is_ctrl = np.isin(m.classes_, ctrl_classes)
    Zrz = normalise(F_prep, plate_key, "rz-reg")
    sim = []
    for src_name in sorted(set(src)):
        cps = list(np.unique(plate[(src == src_name) & ~tgt]))
        rng.shuffle(cps)
        for i in range(0, len(cps) - POOL + 1, POOL):
            sel = (~tgt) & np.isin(plate, cps[i:i + POOL])
            if sel.sum() < 250:
                continue
            # whiten as the submission would: this source's target-layout rows,
            # now including the pooled plate
            grp_rows = ((src == src_name) & tgt) | sel
            Wg = whiten(Zrz[grp_rows], np.zeros(int(grp_rows.sum()), np.int8), 0.05)
            take = sel[grp_rows]
            sh = control_share(m.predict_proba(Wg[take]), is_ctrl, prior)
            sim.append((src_name, int(sel.sum()), sh, float(poscon[sel].mean()),
                        int(((src == src_name) & tgt).sum())))
    print(f"\nsimulated large control plates (n={len(sim)}):")
    print(f"  {'source':11} {'images':>7} {'est share':>10} {'true poscon':>12} "
          f"{'real tgt rows':>14}")
    for row in sim:
        print(f"  {row[0]:11} {row[1]:7d} {row[2]:10.3f} {row[3]:12.3f} {row[4]:14d}")
    est = np.array([x[2] for x in sim])
    print(f"\ncaught at >0.2: {(est > 0.2).sum()}/{len(est)}; "
          f"share min={est.min():.3f} median={np.median(est):.3f} "
          f"max={est.max():.3f}")
    print(f"a threshold of 0.2 sits between target plates (max "
          f"{shares.max():.3f}) and pooled control plates (min {est.min():.3f})")

    print(f"ROUTER_TEST_DONE ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
