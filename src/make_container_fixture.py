"""Dump a few whole plates of 500px fields for the container test to chew on.

Whole plates, not a random sample: the submission routes by plate image count,
re-estimates BatchNorm per plate and whitens per (source, layout), so a fixture of
scattered rows would exercise none of that. Both plate kinds are included so both
routes run.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np, pandas as pd

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f"{ROOT}/data/raw/2k/500x500/train_data_images.npy"
OUT = f"{ROOT}/data/container_fixture"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="source_2")
    ap.add_argument("--control-plates", type=int, default=3)
    ap.add_argument("--target-plates", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    meta = pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
    src = meta.Metadata_Source.values.astype(str)
    plate = meta.Metadata_Plate.values.astype(str)
    sel = src == a.source
    sizes = pd.Series(plate[sel]).value_counts()
    ctrl = [p for p in sizes.index if sizes[p] < 250][:a.control_plates]
    tgt = [p for p in sizes.index if sizes[p] >= 250][:a.target_plates]
    want = np.flatnonzero(sel & np.isin(plate, ctrl + tgt))
    print(f"{a.source}: {len(ctrl)} control plates {[int(sizes[p]) for p in ctrl]}, "
          f"{len(tgt)} target plates {[int(sizes[p]) for p in tgt]} -> {len(want)} images")

    os.makedirs(a.out, exist_ok=True)
    arr = np.load(IMG, mmap_mode="r")
    np.save(f"{a.out}/images.npy", np.ascontiguousarray(arr[want]))
    meta.iloc[want][["Metadata_Source", "Metadata_Batch", "Metadata_Plate",
                     "label", "group"]].to_csv(f"{a.out}/meta.csv", index=False)
    print(f"wrote {a.out}/images.npy "
          f"({os.path.getsize(a.out + '/images.npy')/1e9:.2f} GB) and meta.csv")


if __name__ == "__main__":
    main()
