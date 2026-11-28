"""Per-source leave-one-source-out numbers for one fixed, equal-weight stack.

src/blend.py reports means over the nine folds, which is the quantity the
private test mix estimates. The spread behind that mean is what says how much
of it to expect on four sources nobody has seen: the rank-1 entry's own README
says its submitted variant ranges from 0.252 on source 11 to 0.402 on source 2
against a 0.323 mean and a 0.282 leaderboard score, so the leaderboard landed
near the low end of its public spread, not at the mean.

This prints that spread for our stack. Equal weights only -- there is nothing
to search here, and a weight search is what makes a mean untrustworthy.

Per-source test mix is reported over the subsets that source actually has,
with the private-test weights renormalised over those subsets, so a source
with no target plates is scored on POSCON and REST alone and is marked.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import TEST_MIX
from blend import load, ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, help="comma-separated members")
    ap.add_argument("--target", required=True)
    ap.add_argument("--suffix", default="sh0.05_c438")
    ap.add_argument("--json", default="",
                    help="also write the per-source accuracies here, so "
                         "src/calibrate_lb.py reads them instead of a hand-copied "
                         "table -- eighteen numbers is too many to retype safely")
    a = ap.parse_args()
    want = {"control": a.control.split(","), "target": a.target.split(",")}

    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    y, grp = meta.label.values, np.asarray(meta.group.values)
    src = meta.Metadata_Source.values.astype(str)
    cache = load(sorted({m for v in want.values() for m in v}), a.suffix)
    sources = sorted({s for _, s in cache})

    # hits[source][group] pooled over both routes, equal weights within a route
    hits = {s: {g: 0 for g in TEST_MIX} for s in sources}
    for route, members in want.items():
        for s in sources:
            e = cache.get((route, s))
            if not e:
                continue
            ms = [m for m in members if m in e]
            missing = [m for m in members if m not in e]
            if missing:
                print(f"note: {route}/{s} lacks {missing}")
            rows = e[ms[0]][0]
            P = sum(e[m][1] for m in ms) / len(ms)
            ok = P.argmax(1) == y[rows]
            for g in TEST_MIX:
                hits[s][g] += int(ok[grp[rows] == g].sum())

    n = {s: {g: int(((src == s) & (grp == g)).sum()) for g in TEST_MIX}
         for s in sources}
    acc = {s: {g: hits[s][g] / n[s][g] for g in TEST_MIX if n[s][g]}
           for s in sources}

    hdr = "source      " + "".join(f"{g:>9}" for g in TEST_MIX) + "   test mix"
    print("\n" + hdr)
    print("-" * len(hdr))
    for s in sources:
        have = [g for g in TEST_MIX if g in acc[s]]
        w = sum(TEST_MIX[g] for g in have)
        mix = sum(TEST_MIX[g] * acc[s][g] for g in have) / w
        cells = "".join(f"{acc[s].get(g, float('nan')):>9.4f}" for g in TEST_MIX)
        flag = "" if "target" in have else "   (no target plates)"
        print(f"{s:<12}{cells}   {mix:.4f}{flag}")

    # the mean the leaderboard estimates: per subset over the sources that have it
    tot = 0.0
    print("-" * len(hdr))
    means = {}
    for g, wt in TEST_MIX.items():
        have = [s for s in sources if n[s][g]]
        means[g] = float(np.mean([acc[s][g] for s in have]))
        tot += wt * means[g]
    print("mean        " + "".join(f"{means[g]:>9.4f}" for g in TEST_MIX)
          + f"   {tot:.4f}   <- the LOSO test mix")

    both = [s for s in sources if "target" in acc[s]]
    mixes = []
    for s in both:
        w = sum(TEST_MIX[g] for g in TEST_MIX if g in acc[s])
        mixes.append(sum(TEST_MIX[g] * acc[s][g] for g in acc[s]) / w)
    mixes = np.array(mixes)
    print(f"\n{len(both)} sources with target plates: test mix "
          f"min {mixes.min():.4f}  med {np.median(mixes):.4f}  "
          f"mean {mixes.mean():.4f}  max {mixes.max():.4f}  sd {mixes.std(ddof=1):.4f}")
    order = np.argsort(mixes)
    print("  " + "  ".join(f"{both[i]}={mixes[i]:.3f}" for i in order))
    print(f"\nmean of the 4 worst of {len(both)}: {np.sort(mixes)[:4].mean():.4f}"
          "   <- four unseen sources drawn from the hard end")

    if a.json:
        import json
        json.dump({"control": a.control, "target": a.target, "suffix": a.suffix,
                   "loso_test_mix": tot,
                   "per_subset_mean": {g: means[g] for g in TEST_MIX},
                   "with_target": {s_: [acc[s_]["poscon"], acc[s_]["target"]]
                                   for s_ in sources if "target" in acc[s_]},
                   "poscon_only": {s_: acc[s_]["poscon"]
                                   for s_ in sources if "target" not in acc[s_]}},
                  open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
