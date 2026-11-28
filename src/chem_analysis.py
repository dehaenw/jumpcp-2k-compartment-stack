import os
"""How much chemical neighbourhood structure is there to exploit?"""
import numpy as np, json
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
m=np.load(f"{ROOT}/data/molecular.npz", allow_pickle=True)
smi=m["smiles_of_label"]; jcp=m["jcp_of_label"]
import pandas as pd
df=pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
grp = df.groupby("label").group.first().reindex(range(2000)).values

gen=rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
fps=[]; valid=[]
for i,s in enumerate(smi):
    mol=Chem.MolFromSmiles(s) if s else None
    if mol is None: fps.append(None)
    else: fps.append(gen.GetFingerprint(mol)); valid.append(i)
valid=np.array(valid); print(f"valid fps: {len(valid)}/2000")

# full upper-triangular Tanimoto
S=np.zeros((len(valid),len(valid)),dtype=np.float32)
for a,i in enumerate(valid):
    S[a]=DataStructs.BulkTanimotoSimilarity(fps[i],[fps[j] for j in valid])
np.fill_diagonal(S,0.0)
iu=np.triu_indices(len(valid),1); vals=S[iu]
print(f"\nALL {len(valid)} compounds, {len(vals):,} pairs:")
for t in (0.3,0.4,0.5,0.6,0.7,0.85):
    print(f"  pairs Tanimoto>{t}: {int((vals>t).sum()):>7,}  ({100*(vals>t).mean():.4f}%)")
nn=S.max(1)
print(f"  nearest-neighbour Tanimoto: mean={nn.mean():.3f} median={np.median(nn):.3f}")
for t in (0.4,0.5,0.6,0.7):
    print(f"  compounds with >=1 neighbour >{t}: {int((nn>t).sum()):>5} / {len(valid)} ({100*(nn>t).mean():.1f}%)")

gv=grp[valid]
for g in ("poscon","target","rest"):
    sel=np.where(gv==g)[0]
    if len(sel)<2: continue
    Sg=S[np.ix_(sel,sel)]; nng=Sg.max(1)
    print(f"\n{g.upper()} ({len(sel)} compounds): NN Tanimoto mean={nng.mean():.3f} "
          f"median={np.median(nng):.3f}  frac with NN>0.5={np.mean(nng>0.5):.3f}")
np.savez_compressed(f"{ROOT}/data/tanimoto.npz", sim=S, valid=valid)
print(f"\nsaved tanimoto.npz  (S shape {S.shape})")
