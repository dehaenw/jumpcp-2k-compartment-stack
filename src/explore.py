import os
import numpy as np, pandas as pd, re, json
pd.set_option('display.width', 200)
ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = f"{ROOT}/data/raw"
df = pd.read_csv(f"{D}/2k/200x200/train_domain_data.csv")
print("shape", df.shape)

# well + site from filename: <source>_<batch>_<plate>_<WELL>_<site>
def parse(fn, src, batch, plate):
    pref = f"{src}_{batch}_{plate}_"
    assert fn.startswith(pref), (fn, pref)
    rest = fn[len(pref):]
    well, site = rest.rsplit("_", 1)
    return well, site
wells, sites = [], []
for fn, s, b, p in zip(df.filename, df.Metadata_Source, df.Metadata_Batch, df.Metadata_Plate):
    try:
        w, st = parse(fn, s, b, p); wells.append(w); sites.append(st)
    except AssertionError:
        wells.append(None); sites.append(None)
df["well"] = wells; df["site"] = sites
print("well parse failures:", df.well.isna().sum())
print("n wells:", df.well.nunique(), "n sites:", df.site.nunique(), sorted(df.site.dropna().unique())[:12])

print("\n=== group counts ===");  print(df.group.value_counts())
print("\n=== compounds per group ==="); print(df.groupby("group").Metadata_JCP2022.nunique())
print("\n=== per source ===")
print(df.groupby("Metadata_Source").agg(n=("label","size"), nlab=("label","nunique"),
      nbatch=("Metadata_Batch","nunique"), nplate=("Metadata_Plate","nunique")))
print("\n=== group x source ===")
print(pd.crosstab(df.Metadata_Source, df.group))
print("\n=== missing_channels ===")
print(df.missing_channels.notna().sum(), "rows with missing channels")
print(df.missing_channels.value_counts(dropna=True).head(10))
print("\n=== images per label (train sources, excl source_2) ===")
tr = df[df.Metadata_Source != "source_2"]
print(tr.groupby("group").label.value_counts().groupby("group").describe())
print("\n=== POSCON well positions ===")
pos = df[df.group=="poscon"]
print("poscon labels:", sorted(pos.label.unique()))
print("n distinct wells used by poscon:", pos.well.nunique())
ct = pd.crosstab(pos.label, pos.well)
print("top wells per poscon label:")
for lab in sorted(pos.label.unique()):
    s = ct.loc[lab].sort_values(ascending=False)
    top = s[s>0].head(5)
    print(f"  label {lab}: n={s.sum()}, top wells {dict(top)}")
print("\n=== does a plate contain all 8 poscon? ===")
pp = pos.groupby(["Metadata_Source","Metadata_Plate"]).label.nunique()
print(pp.value_counts().sort_index())
print("\n=== images per plate (all) ===")
print(df.groupby(["Metadata_Source","Metadata_Plate"]).size().describe())
df.to_parquet(f"{ROOT}/data/train_domain.parquet")
print("\nsaved parquet")
