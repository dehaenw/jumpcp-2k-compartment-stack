"""Molecular features for the 2,000 JUMP-CP-2k compounds.

ECFP6 counts (folded) + RDKit 2D descriptors, keyed by label index 0..1999.
"""
from __future__ import annotations
import os
import gzip, csv, json, sys
import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Descriptors, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABEL_MAP = f"{ROOT}/data/raw/2k/200x200/train_data.label_mapping.json"
COMPOUND = f"{ROOT}/data/jump_meta/compound.csv.gz"
OUT = f"{ROOT}/data/molecular.npz"

N_BITS = 2048
RADIUS = 3  # ECFP6


def main() -> None:
    label_map: dict[str, int] = json.load(open(LABEL_MAP))
    n = len(label_map)
    print(f"{n} compounds in label map")

    smiles_by_jcp: dict[str, str] = {}
    inchi_by_jcp: dict[str, str] = {}
    with gzip.open(COMPOUND, "rt") as fh:
        for row in csv.DictReader(fh):
            j = row["Metadata_JCP2022"]
            if j in label_map:
                smiles_by_jcp[j] = row["Metadata_SMILES"]
                inchi_by_jcp[j] = row["Metadata_InChI"]
    print(f"matched {len(smiles_by_jcp)}/{n} in JUMP compound metadata")
    missing = sorted(set(label_map) - set(smiles_by_jcp))
    if missing:
        print(f"MISSING {len(missing)}: {missing[:20]}")

    desc_names = [d[0] for d in Descriptors._descList]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)

    ecfp = np.zeros((n, N_BITS), dtype=np.float32)
    desc = np.full((n, len(desc_names)), np.nan, dtype=np.float32)
    jcp_of_label = [""] * n
    smiles_of_label = [""] * n
    ok = 0
    for jcp, lab in label_map.items():
        jcp_of_label[lab] = jcp
        smi = smiles_by_jcp.get(jcp)
        if not smi:
            continue
        smiles_of_label[lab] = smi
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            # Several JUMP SMILES write phosphonates as [PH](=O)(=O)O, a
            # valence error. Fall back to the InChI, then to a textual repair.
            inchi = inchi_by_jcp.get(jcp, "")
            if inchi:
                mol = Chem.MolFromInchi(inchi, sanitize=True)
            if mol is None:
                mol = Chem.MolFromSmiles(smi.replace("[PH](=O)(=O)", "P(=O)(O)"))
            if mol is None:
                print(f"UNPARSEABLE {jcp}: {smi}")
                continue
            smiles_of_label[lab] = Chem.MolToSmiles(mol)
        fp = gen.GetCountFingerprintAsNumPy(mol)
        ecfp[lab] = fp.astype(np.float32)
        vals = []
        for name, fn in Descriptors._descList:
            try:
                v = fn(mol)
            except Exception:
                v = np.nan
            vals.append(v)
        desc[lab] = np.asarray(vals, dtype=np.float32)
        ok += 1
    print(f"featurised {ok}/{n}")

    # descriptor hygiene: drop all-nan / constant columns, median-impute rest
    finite = np.isfinite(desc)
    keep = finite.mean(0) > 0.98
    desc = desc[:, keep]
    kept_names = [nm for nm, k in zip(desc_names, keep) if k]
    med = np.nanmedian(np.where(np.isfinite(desc), desc, np.nan), axis=0)
    desc = np.where(np.isfinite(desc), desc, med)
    nonconst = desc.std(0) > 0
    desc = desc[:, nonconst]
    kept_names = [nm for nm, k in zip(kept_names, nonconst) if k]

    ecfp_nonconst = ecfp.std(0) > 0
    print(f"ECFP: {N_BITS} bits -> {ecfp_nonconst.sum()} non-constant")
    print(f"descriptors: {len(desc_names)} -> {len(kept_names)} kept")

    np.savez_compressed(
        OUT,
        ecfp_counts=ecfp,
        ecfp_nonconst=ecfp_nonconst,
        descriptors=desc,
        descriptor_names=np.array(kept_names),
        jcp_of_label=np.array(jcp_of_label),
        smiles_of_label=np.array(smiles_of_label),
    )
    print(f"saved {OUT}")

    # sanity: Tanimoto structure of the 8 poscon + overall similarity spread
    from rdkit import DataStructs
    bgen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    mols = [Chem.MolFromSmiles(s) if s else None for s in smiles_of_label]
    fps = [bgen.GetFingerprint(m) if m is not None else None for m in mols]
    rng = np.random.default_rng(0)
    idx = rng.choice([i for i, f in enumerate(fps) if f is not None], 600, replace=False)
    sims = []
    for a in range(0, 200):
        i = idx[a]
        s = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in idx[200:]])
        sims.extend(s)
    sims = np.array(sims)
    print(f"pairwise Tanimoto (random pairs): mean={sims.mean():.3f} "
          f"p90={np.percentile(sims,90):.3f} p99={np.percentile(sims,99):.3f} "
          f"frac>0.4={np.mean(sims>0.4):.4f}")


if __name__ == "__main__":
    main()
