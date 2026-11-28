"""Fetch the 500x500 training set -- the resolution every leaderboard entry uses.

Only the compound images and their metadata: the 500x500 negative controls are
another 82 GB and the feature-level ablation showed plate statistics from all
wells beat statistics from controls only, so they are not needed.
"""
from __future__ import annotations
import os
from huggingface_hub import hf_hub_download

REPO = "ai-lab-jku/jumpcp-challenge-datasets"
ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL = f"{ROOT}/data/raw"
FILES = [
    "2k/500x500/train_data_metadata.npz",
    "2k/500x500/train_data_labels.npy",
    "2k/500x500/train_data_images.npy",      # 110.8 GiB, last so metadata lands first
]

for f in FILES:
    print(f"--- {f}", flush=True)
    p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=LOCAL)
    print(f"    {p}  {os.path.getsize(p)/2**30:.2f} GiB", flush=True)
print("=== DOWNLOAD500 DONE ===")
