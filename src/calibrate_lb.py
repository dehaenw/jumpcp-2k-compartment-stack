"""Project this stack's leave-one-source-out numbers onto the public leaderboard.

The only entry on the leaderboard that also publishes its internal
leave-one-source-out numbers is the rank-1 entry, and the leaderboard publishes
each entry's three subset accuracies, so its LOSO-to-leaderboard shift can be
read per subset rather than as one scalar:

    POSCON  0.698 -> 0.669   ratio 0.958
    TARGET  0.129 -> 0.073   ratio 0.566

That asymmetry is the whole story. An 8-class model with thousands of images per
class barely notices four unseen imaging sources; a 301-class model with about
70 images per class loses 43% of its accuracy. The earlier flat "-0.041"
estimate hid this, and it flatters us specifically, because our entire margin
over that entry is on TARGET (0.138 vs 0.129) while POSCON is level.

Three sources of spread are kept apart here:
  1. which four sources the private test happens to contain -- bootstrap over
     our seven public sources that have target plates, the dominant term;
  2. how well each subset transfers -- the ratios above, varied;
  3. counting noise at 46,150 test images -- negligible, computed to show it.
"""
from __future__ import annotations
import numpy as np

MIX = {"poscon": 0.3617, "target": 0.5493, "rest": 0.0890}
N_TEST = {"poscon": 16691, "target": 25352, "rest": 4107}
N_PRIVATE_SOURCES = 4

# rank 1, from its repo (LOSO) and the live leaderboard (per-subset LB)
R1 = {"loso": {"poscon": 0.698, "target": 0.129},
      "lb": {"poscon": 0.669, "target": 0.073}}
RATIO = {g: R1["lb"][g] / R1["loso"][g] for g in R1["lb"]}

# Our per-source LOSO accuracies, from src/per_source.py, for the seven sources with
# target plates (source_1 and source_15 have none and cannot inform TARGET). These
# literals are the ones PREREGISTRATION.md was written against and are kept so it
# stays reproducible; `load_variant` adds further variants from the JSON that
# src/per_source.py --json writes, rather than having them retyped.
OURS = {
    "no_cnn": {
        "source_2":  (0.7996, 0.1926), "source_3":  (0.7108, 0.1214),
        "source_5":  (0.6976, 0.1213), "source_7":  (0.7604, 0.1401),
        "source_8":  (0.8287, 0.1456), "source_10": (0.7494, 0.1290),
        "source_11": (0.5783, 0.1153)},
    "with_cnn": {
        "source_2":  (0.8024, 0.1926), "source_3":  (0.7241, 0.1214),
        "source_5":  (0.7083, 0.1213), "source_7":  (0.7649, 0.1401),
        "source_8":  (0.8322, 0.1456), "source_10": (0.7658, 0.1290),
        "source_11": (0.5964, 0.1153)},
}
# the two sources without target plates, POSCON only, for the full nine-source mean
POSCON_ONLY = {"no_cnn": {"source_1": 0.5395, "source_15": 0.5221},
               "with_cnn": {"source_1": 0.5539, "source_15": 0.5876}}


def load_variant(name: str, path: str) -> None:
    """Add a variant measured by `src/per_source.py --json` under `name`."""
    import json
    d = json.load(open(path))
    OURS[name] = {k: tuple(v) for k, v in d["with_target"].items()}
    POSCON_ONLY[name] = dict(d["poscon_only"])


def mix_of(poscon: float, target: float) -> float:
    return MIX["poscon"] * poscon + MIX["target"] * target


def loso(variant: str) -> tuple[float, float, float]:
    """The published LOSO numbers: POSCON over nine sources, TARGET over seven."""
    p = [v[0] for v in OURS[variant].values()] + list(POSCON_ONLY[variant].values())
    t = [v[1] for v in OURS[variant].values()]
    return float(np.mean(p)), float(np.mean(t)), mix_of(np.mean(p), np.mean(t))


def counting_noise(poscon: float, target: float) -> float:
    """Standard error of the metric from the finite test set alone."""
    var = 0.0
    for g, acc in (("poscon", poscon), ("target", target)):
        n_per_source = N_TEST[g] / N_PRIVATE_SOURCES
        se_source = np.sqrt(acc * (1 - acc) / n_per_source)
        var += (MIX[g] * se_source / np.sqrt(N_PRIVATE_SOURCES)) ** 2
    return float(np.sqrt(var))


def bootstrap(variant: str, rp: float, rt: float, n: int = 40000,
              seed: int = 0) -> np.ndarray:
    """Four private sources resampled from our seven, at the given transfer ratios.

    POSCON is drawn from all nine public sources, since a private source's
    POSCON accuracy is informed by sources without target plates too; TARGET
    from the seven that have them. The two draws are kept independent, which
    widens the interval slightly against us -- in the public data the two are
    positively correlated (r=0.42), so a pessimistic reading is the right one.
    """
    rng = np.random.default_rng(seed)
    p_all = np.array([v[0] for v in OURS[variant].values()]
                     + list(POSCON_ONLY[variant].values()))
    t_all = np.array([v[1] for v in OURS[variant].values()])
    p = p_all[rng.integers(0, len(p_all), (n, N_PRIVATE_SOURCES))].mean(1) * rp
    t = t_all[rng.integers(0, len(t_all), (n, N_PRIVATE_SOURCES))].mean(1) * rt
    return MIX["poscon"] * p + MIX["target"] * t


def breakeven(variant: str, rp: float, beat: float = 0.282) -> float:
    """TARGET transfer ratio needed to reach `beat`, at a given POSCON ratio."""
    p, t, _ = loso(variant)
    return (beat - MIX["poscon"] * p * rp) / (MIX["target"] * t)



# --- the predictive distribution that PREREGISTRATION.md commits to ----------
#
# Two things are genuinely unknown and neither is captured by resampling sources.
#
# `s` is how much of the member-selection premium transfers. NOTES.md's measured
# selection ladder puts choosing which members to include at 0.012 of LOSO (0.3244
# for the selected set against 0.3125 for every member at equal weight) and those
# folds are the same ones the mean is read off, so s=0 is a real possibility.
#
# `(rp, rt)` is how the two subsets transfer. rank 1's own ratios are the only
# measured pair; the pessimistic pair assumes we generalise worse than it, which is
# the live worry, since our whole margin is a 301-class MLP where its margin is LDA.
SCENARIOS = [
    # (poscon ratio, target ratio, selection retained, weight)
    (0.958, 0.566, 1.0, 0.10),   # as rank 1, and the member set transfers whole
    (0.958, 0.566, 0.5, 0.20),
    (0.958, 0.566, 0.0, 0.15),
    (0.930, 0.450, 1.0, 0.10),   # we generalise worse than rank 1
    (0.930, 0.450, 0.5, 0.20),
    (0.930, 0.450, 0.0, 0.15),
    (0.980, 0.650, 0.5, 0.10),   # the shift is milder than rank 1 saw
]
SELECTION_PREMIUM = 0.012


def predictive(variant: str, n: int = 200000, seed: int = 7) -> np.ndarray:
    """Draws of the leaderboard score, over scenarios and over which four sources."""
    rng = np.random.default_rng(seed)
    p_all = np.array([v[0] for v in OURS[variant].values()]
                     + list(POSCON_ONLY[variant].values()))
    t_all = np.array([v[1] for v in OURS[variant].values()])
    _, _, m = loso(variant)
    w = np.array([c[3] for c in SCENARIOS], float)
    pick = rng.choice(len(SCENARIOS), size=n, p=w / w.sum())
    rp = np.array([SCENARIOS[i][0] for i in pick])
    rt = np.array([SCENARIOS[i][1] for i in pick])
    k = np.array([(m - (1 - SCENARIOS[i][2]) * SELECTION_PREMIUM) / m for i in pick])
    P = p_all[rng.integers(0, len(p_all), (n, N_PRIVATE_SOURCES))].mean(1) * k * rp
    T = t_all[rng.integers(0, len(t_all), (n, N_PRIVATE_SOURCES))].mean(1) * k * rt
    out = MIX["poscon"] * P + MIX["target"] * T
    # counting noise on 46,150 images, included for completeness; worth +-0.0016
    return out + rng.normal(0, counting_noise(float(P.mean()), float(T.mean())), n)


def main() -> None:
    import glob, os
    for f in sorted(glob.glob(f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}"
                              "/data/per_source_*.json")):
        load_variant(os.path.basename(f)[11:-5], f)
    print("variants: " + ", ".join(sorted(OURS)) + "\n")
    print("rank-1 transfer ratios read off the leaderboard: "
          f"poscon {RATIO['poscon']:.3f}  target {RATIO['target']:.3f}\n")

    for variant in sorted(OURS):
        p, t, m = loso(variant)
        print(f"=== {variant}:  LOSO poscon {p:.4f}  target {t:.4f}  "
              f"test mix {m:.4f} ===")
        print(f"  counting noise on 46,150 private images: "
              f"+-{2*counting_noise(p*RATIO['poscon'], t*RATIO['target']):.4f} (2 sigma)")

        print("\n  projected leaderboard score over transfer ratios")
        print("  poscon\\target " + "".join(f"{rt:>8.2f}" for rt in
                                            (0.40, 0.45, 0.50, 0.566, 0.65)))
        for rp in (0.90, 0.93, 0.958, 0.98, 1.00):
            row = "".join(f"{MIX['poscon']*p*rp + MIX['target']*t*rt:>8.3f}"
                          for rt in (0.40, 0.45, 0.50, 0.566, 0.65))
            star = "  <- rank-1's own poscon ratio" if rp == 0.958 else ""
            print(f"  {rp:<13.3f}{row}{star}")

        print("\n  TARGET ratio needed to reach 0.282 (rank 1):")
        for rp in (0.90, 0.93, 0.958, 1.00):
            print(f"    at poscon ratio {rp:.3f}: {breakeven(variant, rp):.3f}"
                  f"   ({breakeven(variant, rp)/RATIO['target']:.2f}x "
                  "as well as rank 1's TARGET transferred)")

        b = bootstrap(variant, RATIO["poscon"], RATIO["target"])
        q = np.percentile(b, [5, 25, 50, 75, 95])
        print(f"\n  which four sources, at rank-1's ratios: median {q[2]:.3f}, "
              f"50% interval {q[1]:.3f}-{q[3]:.3f}, 90% {q[0]:.3f}-{q[4]:.3f}")
        print(f"  P(beat 0.282) = {(b > 0.282).mean():.2f}      "
              f"P(top 3, >0.259) = {(b > 0.259).mean():.2f}")
        bp = bootstrap(variant, 0.93, 0.45)
        print(f"  pessimistic ratios (0.93 / 0.45): median {np.median(bp):.3f}, "
              f"90% {np.percentile(bp,5):.3f}-{np.percentile(bp,95):.3f}, "
              f"P(beat 0.282) = {(bp > 0.282).mean():.2f}")
        print()

    # how our per-source spread compares with rank 1's, on the two sources they name
    print("the predictive distribution PREREGISTRATION.md commits to")
    LB = {"rank 1": 0.282, "rank 2": 0.269, "rank 3": 0.259}
    for variant in sorted(OURS):
        d = predictive(variant)
        q = np.percentile(d, [5, 10, 25, 50, 75, 90, 95])
        print(f"  {variant:9} median {q[3]:.3f}   "
              f"50% {q[2]:.3f}-{q[4]:.3f}   80% {q[1]:.3f}-{q[5]:.3f}   "
              f"90% {q[0]:.3f}-{q[6]:.3f}")
        print("            " + "   ".join(
            f"P(>{k} {v:.3f})={(d > v).mean():.2f}" for k, v in LB.items()))
    print()
    print("per-source LOSO test mix, the two sources rank 1 names")
    print("  source_11 (their worst):  them 0.252   us 0.279 (+0.027)")
    print("  source_2  (their best):   them 0.402   us 0.396 (-0.006)")
    print("  our advantage sits on the hard sources, which is what the private test is")


if __name__ == "__main__":
    main()
