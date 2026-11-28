"""Run the submission class inside the container on a fixture of whole plates.

Scores whatever bundle is mounted at /submission/models/final_bundle.joblib. With
the bundle fitted on all nine sources this is a smoke test only -- the fixture's
source is in its training data -- so run it with the no-source-2 bundle mounted to
get a number that means something.
"""
from __future__ import annotations
import time
import numpy as np, pandas as pd

FIX = "/fixture"
MIX = {"poscon": 0.3617, "target": 0.5493, "rest": 0.0890}


def main() -> None:
    from submission import Submission
    images = np.load(f"{FIX}/images.npy", mmap_mode="r")
    m = pd.read_csv(f"{FIX}/meta.csv")
    md = list(zip(m.Metadata_Source.astype(str), m.Metadata_Batch.astype(str),
                  m.Metadata_Plate.astype(str)))
    print(f"{len(images)} images {images.shape[1:]}, "
          f"{m.Metadata_Plate.nunique()} plates", flush=True)

    s = Submission()
    n_cnn = sum(mm["kind"] == "cnn"
                for mm in s.bundle["routes"]["control"]["members"])
    print(f"bundle: control route "
          f"{len(s.bundle['routes']['control']['members'])} members "
          f"({n_cnn} cnn), target route "
          f"{len(s.bundle['routes']['target']['members'])} members", flush=True)

    t0 = time.time()
    s.adapt(images, md)
    t1 = time.time()
    P = s.predict(images, md)
    t2 = time.time()
    print(f"adapt {t1-t0:.0f}s ({len(images)/(t1-t0):.1f} img/s), "
          f"predict {t2-t1:.0f}s ({len(images)/(t2-t1):.1f} img/s)", flush=True)
    assert P.shape == (len(images), 2000) and P.dtype == np.float32, (P.shape, P.dtype)
    assert np.isfinite(P).all() and (P >= 0).all()
    assert np.abs(P.sum(1) - 1).max() < 1e-4

    ok = P.argmax(1) == m.label.values
    mix = 0.0
    for g, w in MIX.items():
        sub = m.group.values == g
        if sub.any():
            a = float(ok[sub].mean())
            mix += w * a
            print(f"  {g:7} n={int(sub.sum()):5d} acc={a:.4f}")
    print(f"  overall acc={float(ok.mean()):.4f}   test mix={mix:.4f}")
    print(f"  estimated time for 46,150 test images: "
          f"{46150/(len(images)/(t2-t0))/60:.0f} min")
    print("CONTAINER_OK")


if __name__ == "__main__":
    main()
