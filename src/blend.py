"""Weigh the cached leave-one-source-out predictions against each other.

Two facts make this cheap and make the honest version affordable.

The private-test mix is a sum over subsets of a mean over sources of a ratio of
correct images to images, and every image is routed to exactly one of the two
models, so the score splits into a target-route term plus a control-route term.
Each route's weights can therefore be searched on their own, and the two searches
are independent.

Weights fitted on the same nine folds that are then reported are not an estimate
of anything: on this data a 50/50 blend of whitened and unwhitened LDA scores
0.2613 against 0.2679 for whitened alone, while the best grid point scores
0.2726, so the tuning is worth more than the ensemble. --nested therefore picks
each held-out source's weights on the other eight folds only. The models behind
those eight folds did see the held-out source while training, so the nested
number is not entirely clean either, but a scalar weight is all that crosses the
boundary, and it is the honest one of the two.
"""
from __future__ import annotations
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import TEST_MIX

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = f"{ROOT}/data/stack"
N_CLASSES = 2000
ROUTES = ("target", "control")


def _read(name, suffix):
    """{(route, source): (rows, (n, 2000) probabilities)} for one cached model."""
    out = {}
    for f in sorted(os.listdir(CACHE)):
        if not f.startswith(f"{name}__") or not f.endswith(f"{suffix}.npz"):
            continue
        _, route, source, _ = f[:-4].split("__")
        z = np.load(f"{CACHE}/{f}")
        P = np.zeros((len(z["rows"]), N_CLASSES), np.float32)
        P[:, z["classes"]] = z["probs"].astype(np.float32)
        out[(route, source)] = (z["rows"], P)
    return out


def load(models, suffix):
    """cache[(route, source)][member] = (rows, (n, 2000) float32 probabilities).

    A member named `a+b+c` is the equal-weight average of those three cached
    models and enters the weight search as one thing. That is how seed replicas
    belong in a stack: averaging them needs no weights, so it cannot be an
    artefact of selection, and it should not spend grid points either.
    """
    cache: dict = {}
    for member in models:
        parts = member.split("+")
        reads = [_read(p, suffix) for p in parts]
        keys = set(reads[0])
        for r in reads[1:]:
            keys &= set(r)
        if len(keys) < len(reads[0]):
            print(f"note: {member} averages over the "
                  f"{len(keys)} (route, source) cells all parts have")
        for k in sorted(keys):
            rows = reads[0][k][0]
            for r in reads[1:]:
                assert np.array_equal(r[k][0], rows), "cached rows disagree"
            P = sum(r[k][1] for r in reads) / len(reads)
            cache.setdefault(k, {})[member] = (rows, P)
    return cache


def simplex(models, step):
    """Weight vectors in units of `step` summing to one, the origin excluded."""
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=len(models)):
        if sum(c) == n:
            yield tuple(v * step for v in c)


def hits_tensor(cache, models, route, grid, y, grp, sources):
    """H[w][source][group] = images of that group in that source this route got right."""
    H = {w: {s: {g: 0 for g in TEST_MIX} for s in sources} for w in grid}
    for s in sources:
        e = cache.get((route, s))
        if not e:
            continue
        ms = [k for k in models if k in e]
        rows = e[ms[0]][0]
        stack = np.stack([e[k][1] for k in ms])          # (model, n, 2000)
        truth, g_of = y[rows], grp[rows]
        for w in grid:
            ww = np.array([dict(zip(models, w))[k] for k in ms], np.float32)
            if ww.sum() == 0:
                continue
            ok = (np.tensordot(ww, stack, axes=1).argmax(1) == truth)
            for g in TEST_MIX:
                H[w][s][g] = int(ok[g_of == g].sum())
    return H


def contribution(H, w, n, sources, denom):
    """This route's additive share of the private-test mix over `sources`."""
    out = 0.0
    for g, wt in TEST_MIX.items():
        have = [s for s in sources if n[s][g] > 0]
        if not have:
            continue
        out += wt * sum(H[w][s][g] / n[s][g] for s in have) / denom[g]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lda")
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--prep-tag", default="")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--nested", action="store_true",
                    help="choose each fold's weights on the other eight folds")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    models = a.models.split(",")
    suffix = f"sh{a.shrink}{a.prep_tag}"

    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    y, grp = meta.label.values, np.asarray(meta.group.values)
    src = meta.Metadata_Source.values.astype(str)
    cache = load(models, suffix)
    if not cache:
        raise SystemExit(f"no cached predictions matching *{suffix}.npz")
    sources = sorted({s for _, s in cache})
    n = {s: {g: int(((src == s) & (grp == g)).sum()) for g in TEST_MIX}
         for s in sources}
    denom = {g: sum(1 for s in sources if n[s][g] > 0) for g in TEST_MIX}
    print("cached models per route:",
          {r: sorted({k for (rr, _), e in cache.items() if rr == r for k in e})
           for r in ROUTES})

    report, chosen, total, H_all = {}, {}, 0.0, {}
    for route in ROUTES:
        ms = [k for k in models
              if any(k in e for (r, _), e in cache.items() if r == route)]
        if not ms:
            continue
        grid = list(simplex(ms, a.step))
        H = hits_tensor(cache, ms, route, grid, y, grp, sources)
        scored = sorted(((contribution(H, w, n, sources, denom), w) for w in grid),
                        key=lambda t: -t[0])
        print(f"\n{route} route, {len(grid)} grid points, top 5 by this route's share:")
        for sc, w in scored[:5]:
            print("  share={:.4f}   {}".format(
                sc, " ".join(f"{k}={v:.2f}" for k, v in zip(ms, w) if v)))
        if a.nested:
            # per fold, the weights that win on the other eight
            per = {}
            for s in sources:
                rest = [o for o in sources if o != s]
                dn = {g: sum(1 for o in rest if n[o][g] > 0) for g in TEST_MIX}
                per[s] = max(grid, key=lambda w: contribution(H, w, n, rest, dn))
            share = 0.0
            for g, wt in TEST_MIX.items():
                have = [s for s in sources if n[s][g] > 0]
                if have:
                    share += wt * sum(H[per[s]][s][g] / n[s][g]
                                      for s in have) / denom[g]
            chosen[route] = {s: dict(zip(ms, per[s])) for s in sources}
            print(f"  nested share={share:.4f}  "
                  f"(best-on-all-folds {scored[0][0]:.4f})")
            sel = {tuple(v) for v in per.values()}
            print(f"  {len(sel)} distinct weight vectors chosen across folds")
        else:
            share, chosen[route] = scored[0][0], dict(zip(ms, scored[0][1]))
        total += share
        report[route] = {"share": share, "weights": chosen[route],
                         "best_on_all_folds": scored[0][0]}
        # the hits that produced `share`, kept so the subset means can be printed
        H_all[route] = (H, per if a.nested else
                        {s_: scored[0][1] for s_ in sources}, ms)

    # per-subset means over sources, pooling both routes, as src/loso.py prints
    acc = {g: [] for g in TEST_MIX}
    for s_ in sources:
        for g in TEST_MIX:
            if n[s_][g] == 0:
                continue
            hit = sum(H_all[r][0][H_all[r][1][s_]][s_][g] for r in H_all)
            acc[g].append(hit / n[s_][g])
    print("\nper-subset mean over sources: " + "  ".join(
        f"{g}={np.mean(v):.4f}" for g, v in acc.items() if v))
    print(f"\nLOSO test-mix = {total:.4f}"
          f"{'  (nested weight selection)' if a.nested else '  (weights fitted on these folds)'}")
    for route in report:
        print(f"  {route:8} share={report[route]['share']:.4f}")
    out = (f"{ROOT}/data/blend_{'-'.join(models)}_{suffix}"
           f"{'_nested' if a.nested else ''}{a.tag}.json")
    json.dump({"loso_test_mix": total, "routes": report, "step": a.step,
               "nested": a.nested}, open(out, "w"), indent=1, default=str)
    print(f"saved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
