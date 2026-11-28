"""ECFP6 counts + RDKit 2D descriptors for all 115,795 JUMP compounds.

Same featurisation as src/molecular.py (ECFP6 folded to 2048 counts, the full
RDKit 2D descriptor list, SMILES repaired via InChI where RDKit rejects the
written form), but over the whole compound library rather than the 2,000 in the
challenge, so the molecule encoder can be pretrained at a scale where chemistry
might actually be learnable.
"""
from __future__ import annotations
import os
import csv, gzip, multiprocessing as mp, time
import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Descriptors
RDLogger.DisableLog("rdApp.*")

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMPOUND = f"{ROOT}/data/jump_meta/compound.csv.gz"
OUT = f"{ROOT}/data/mol_bigset.npz"
N_BITS, RADIUS = 2048, 3
DESC_NAMES = [d[0] for d in Descriptors._descList]
_gen = None


def _featurise(arg):
    """(ecfp counts clipped to uint16, descriptors float32) for one compound."""
    global _gen
    if _gen is None:
        _gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    jcp, smi, inchi = arg
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None and inchi:
        mol = Chem.MolFromInchi(inchi, sanitize=True)
    if mol is None and smi:
        mol = Chem.MolFromSmiles(smi.replace("[PH](=O)(=O)", "P(=O)(O)"))
    if mol is None:
        return jcp, None, None
    fp = _gen.GetCountFingerprintAsNumPy(mol)
    try:
        # note the list(): np.array() on a dict_values object builds a 0-d
        # object array and raises, which silently NaN'd every row once already
        d = np.array(list(Descriptors.CalcMolDescriptors(mol).values()),
                     dtype=np.float64)
        d = np.clip(d, -1e30, 1e30).astype(np.float32)   # Ipc overflows
    except Exception:
        d = np.full(len(DESC_NAMES), np.nan, dtype=np.float32)
    return jcp, np.minimum(fp, 65535).astype(np.uint16), d


def main() -> None:
    rows = []
    with gzip.open(COMPOUND, "rt") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["Metadata_JCP2022"], r["Metadata_SMILES"] or "",
                         r["Metadata_InChI"] or ""))
    print(f"{len(rows):,} compounds to featurise", flush=True)

    n = len(rows)
    ecfp = np.zeros((n, N_BITS), dtype=np.uint16)
    desc = np.full((n, len(DESC_NAMES)), np.nan, dtype=np.float32)
    jcps = [""] * n
    bad = 0
    t0 = time.time()
    with mp.Pool(18) as pool:
        for i, (jcp, fp, d) in enumerate(pool.imap(_featurise, rows, chunksize=256)):
            jcps[i] = jcp
            if fp is None:
                bad += 1
            else:
                ecfp[i] = fp
                desc[i] = d
            if (i + 1) % 20000 == 0:
                el = time.time() - t0
                print(f"  {i+1:,}/{n:,}  {el/60:.1f}min  "
                      f"ETA {el/(i+1)*(n-i-1)/60:.1f}min", flush=True)
    print(f"unparseable: {bad}")
    np.savez_compressed(OUT, jcp=np.array(jcps), ecfp=ecfp, descriptors=desc,
                        descriptor_names=np.array(DESC_NAMES))
    print(f"saved {OUT}  ({(time.time()-t0)/60:.1f} min)")
    print(f"  ecfp nonzero cols: {(ecfp.sum(0) > 0).sum()}/{N_BITS}; "
          f"descriptors finite: {np.isfinite(desc).all(1).sum():,}/{n:,}")


if __name__ == "__main__":
    main()
