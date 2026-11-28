"""Split models/final_bundle.joblib into chunks a git host will accept, and back.

The evaluation server clones the public repository and builds the Dockerfile itself,
and its runtime has no network, so the weights have to be committed. The bundle is
188 MB and GitHub rejects any file over 100 MB, so it is committed as chunks and the
Dockerfile concatenates them during the build. Git LFS would be the other option and
is worse here: a plain `git clone` without `git lfs pull` yields 130-byte pointer
files, the image builds without error, and the submission fails at load time.

`--check` reassembles the chunks in memory and compares the sha256 with the original,
which is the only thing that makes the split safe to rely on.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUNDLE = f"{ROOT}/models/final_bundle.joblib"
CHUNK = 90 * 1024 * 1024          # under GitHub's 100 MB hard limit


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split(bundle: str, chunk: int) -> None:
    for old in sorted(f for f in os.listdir(os.path.dirname(bundle))
                      if f.startswith(os.path.basename(bundle) + ".part")):
        os.remove(os.path.join(os.path.dirname(bundle), old))
    digest, parts = sha256(bundle), []
    with open(bundle, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            name = f"{bundle}.part{len(parts):02d}"
            open(name, "wb").write(b)
            parts.append(os.path.basename(name))
    manifest = {"file": os.path.basename(bundle), "sha256": digest,
                "bytes": os.path.getsize(bundle), "parts": parts}
    json.dump(manifest, open(f"{bundle}.manifest.json", "w"), indent=1)
    for p in parts:
        print(f"  {p}  {os.path.getsize(os.path.join(os.path.dirname(bundle), p))/1e6:.1f} MB")
    print(f"sha256 {digest}")


def check(bundle: str) -> int:
    m = json.load(open(f"{bundle}.manifest.json"))
    h = hashlib.sha256()
    total = 0
    for p in m["parts"]:
        b = open(os.path.join(os.path.dirname(bundle), p), "rb").read()
        h.update(b); total += len(b)
    ok = h.hexdigest() == m["sha256"] and total == m["bytes"]
    print(f"{len(m['parts'])} chunks, {total/1e6:.1f} MB, sha256 "
          f"{'matches' if ok else 'DOES NOT MATCH'} the manifest")
    if os.path.exists(bundle):
        print(f"on-disk bundle {'matches' if sha256(bundle) == m['sha256'] else 'DIFFERS'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=BUNDLE)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sys.exit(check(a.bundle) if a.check else split(a.bundle, a.chunk))
