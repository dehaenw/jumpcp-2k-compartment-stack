import os
"""Map the 2,000 labels to protein targets and measure shared-target structure."""
import numpy as np, pandas as pd, gzip, csv, json
from collections import defaultdict
ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
label_map=json.load(open(f"{ROOT}/data/raw/2k/200x200/train_data.label_mapping.json"))
df=pd.read_parquet(f"{ROOT}/data/train_domain.parquet")
grp=df.groupby("label").group.first().reindex(range(2000)).values

# JCP -> InChIKey
ik_of_jcp={}
with gzip.open(f"{ROOT}/data/jump_meta/compound.csv.gz","rt") as fh:
    for r in csv.DictReader(fh):
        if r["Metadata_JCP2022"] in label_map: ik_of_jcp[r["Metadata_JCP2022"]]=r["Metadata_InChIKey"]

# JUMP-Target: InChIKey -> targets, name
tgt=defaultdict(set); name={}
for f in ("JUMP-Target-2_compound_metadata.tsv","JUMP-Target-1_compound_metadata.tsv"):
    t=pd.read_csv(f"{ROOT}/data/jump_meta/{f}", sep="\t")
    for _,r in t.iterrows():
        ik=r["InChIKey"]
        if isinstance(r.get("target_list"),str) and r["target_list"] not in ("NA",""):
            tgt[ik] |= set(r["target_list"].split("|"))
        if isinstance(r.get("pert_iname"),str): name.setdefault(ik, r["pert_iname"])
print(f"JUMP-Target annotations: {len(tgt)} InChIKeys with targets")

targets=[set() for _ in range(2000)]; names=[""]*2000; ann=np.zeros(2000,bool)
# match on full key and on the 14-char skeleton (stereo/salt-insensitive)
tgt_skel=defaultdict(set); name_skel={}
for ik,s in tgt.items(): tgt_skel[ik.split("-")[0]] |= s
for ik,n in name.items(): name_skel.setdefault(ik.split("-")[0], n)
for jcp,lab in label_map.items():
    ik=ik_of_jcp.get(jcp,"")
    s = tgt.get(ik) or tgt_skel.get(ik.split("-")[0], set())
    if s: targets[lab]=set(s); ann[lab]=True
    names[lab]= name.get(ik) or name_skel.get(ik.split("-")[0], "")

print(f"\nlabels with target annotation: {ann.sum()}/2000")
for g in ("poscon","target","rest"):
    sel=grp==g
    print(f"  {g:7s}: {ann[sel].sum():>5}/{sel.sum():<5} ({100*ann[sel].mean():.1f}%)")
print(f"\nPOSCON compounds (label, name, targets):")
for lab in np.where(grp=="poscon")[0]:
    print(f"  {lab:>5} {names[lab]:<22} {sorted(targets[lab])[:6]}")

# shared-target pair structure
allt=sorted({t for s in targets for t in s})
print(f"\n{len(allt)} distinct targets")
tix={t:i for i,t in enumerate(allt)}
M=np.zeros((2000,len(allt)),dtype=np.float32)
for lab,s in enumerate(targets):
    for t in s: M[lab,tix[t]]=1
cnt=M.sum(1)
print(f"targets per annotated compound: median={np.median(cnt[ann]):.0f} mean={cnt[ann].mean():.1f}")
A=(M@M.T)>0; np.fill_diagonal(A,False)
for g in ("target","rest","poscon"):
    sel=np.where((grp==g)&ann)[0]
    if len(sel)<2: continue
    Ag=A[np.ix_(sel,sel)]
    print(f"{g.upper():7s} annotated={len(sel):>4}  frac with >=1 target-sharing partner={Ag.any(1).mean():.3f}  mean partners={Ag.sum(1).mean():.1f}")
np.savez_compressed(f"{ROOT}/data/moa.npz", target_matrix=M, target_names=np.array(allt),
                    annotated=ann, pert_iname=np.array(names))
print(f"\nsaved moa.npz")
