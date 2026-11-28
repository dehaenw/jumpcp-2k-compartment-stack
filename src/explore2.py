import os
import numpy as np, pandas as pd, re
ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D=f"{ROOT}/data/raw"
df=pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
# well format
rows=df.well.str.extract(r'^([A-Z]+)(\d+)$')
print("row letters:", sorted(rows[0].unique()))
print("col range:", rows[1].astype(int).min(), "-", rows[1].astype(int).max())
df['wrow']=rows[0]; df['wcol']=rows[1].astype(int)
print("\nwells per plate:")
print(df.groupby(['Metadata_Source','Metadata_Plate']).well.nunique().describe())
print("\nwell-format per source (max row letter, max col):")
print(df.groupby('Metadata_Source').agg(maxrow=('wrow','max'), maxcol=('wcol','max'), nwell=('well','nunique')))
# negcons
nc=np.load(f"{D}/negcons/200x200/negcons_train_data_metadata.npz", allow_pickle=True)
print("\n=== negcons metadata keys:", list(nc.keys()))
ncd=pd.DataFrame({k:nc[k] for k in nc.keys() if nc[k].ndim==1})
print(ncd.shape); print(ncd.head(3).to_string())
print("\nnegcons per source:"); print(ncd.source_id.value_counts())
# plate overlap
tr_plates=set(zip(df.Metadata_Source,df.Metadata_Plate))
nc_plates=set(zip(ncd.source_id,ncd.plate_id))
print(f"\ntrain plates: {len(tr_plates)}  negcon plates: {len(nc_plates)}  overlap: {len(tr_plates&nc_plates)}")
print(f"train plates WITHOUT negcons: {len(tr_plates-nc_plates)}")
ncc=ncd.groupby(['source_id','plate_id']).size()
print("negcons per plate:"); print(ncc.describe())
