import os
"""Fetch the JUMP-CP-2k 200x200 prototyping set + negative controls."""
import sys, time
from huggingface_hub import hf_hub_download

REPO = "ai-lab-jku/jumpcp-challenge-datasets"
ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL = f"{ROOT}/data/raw"

FILES = [
    "2k/200x200/train_data.label_mapping.json",
    "2k/200x200/train_domain_data.csv",
    "2k/200x200/final/train_data_labels.npy",
    "2k/200x200/final/train_data_metadata.npz",
    "negcons/200x200/negcons_train_data_metadata.npz",
    "2k/200x200/final/train_data_images.npy",
    "negcons/200x200/negcons_train_data_images.npy",
]

for f in FILES:
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] START {f}", flush=True)
    p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=LOCAL)
    print(f"[{time.strftime('%H:%M:%S')}] DONE  {f}  ({time.time()-t:.0f}s) -> {p}", flush=True)
print("ALL DONE", flush=True)
