# Submitting this repository to the BatchBench leaderboard

## What the challenge actually wants

A submission is **a public Git repository plus a commit hash**. There is no
prediction file to upload and no image to push. From the challenge report, section 3:

> A leaderboard submission is a public Git repository together with a commit hash.
> The repository must contain the training code and a Dockerfile from which the
> evaluation server builds a container image.

So the evaluation server clones this repository at the commit we name, **builds the
`Dockerfile` itself, and runs the resulting image on its own hardware against the
private test images**, which we never see. Three consequences drive everything below.

**The build is the contract.** The `Dockerfile` must sit at the repository root,
which is where `docker build .` looks and where the baseline repository keeps it. The
build has network access, because it pip-installs; the *runtime* does not. The
baselines' README is explicit:

> The official runtime has no network access, so a model checkpoint must already
> exist inside the built image.

Nothing may be downloaded while predicting, so every weight is committed here and
copied in at build time.

**Weights have to fit a git host.** `models/final_bundle.joblib` is 188 MB and GitHub
rejects any file over 100 MB, so it is committed as two ~94 MB chunks by
`src/split_bundle.py` and concatenated during the build, which also verifies the
sha256 against `models/final_bundle.joblib.manifest.json`. Git LFS was the obvious
alternative and is worse: a plain `git clone` without `git lfs pull` leaves 130-byte
pointer files, the image still builds cleanly, and the submission fails at load time
on their machine with no way for us to see why.

**Their hardware, not ours.** We do not know the evaluation server's CPU count,
memory or whether a GPU is present. The image therefore installs CPU-only torch: a
CUDA build would be several GB and would risk a driver mismatch, and a mismatch is a
hard failure where slowness is not. On this machine, 20 cores, the whole test set is
projected at **about 70 minutes**. No time limit is stated anywhere in the report, the
leaderboard or the baselines. If one turns out to exist, the cheapest lever is the
CNN's tile count: `bundle["routes"]["control"][...]["tiles"]`, 4 by default, costs
about 9 minutes per tile and is worth +0.069 of control accuracy at 4 against 1.

## The interface

The server passes the **memory-mapped** `uint8` test array, shaped `(N, H, W, 5)`,
and a metadata list of `(source_id, batch_id, plate_id)` tuples, to both methods:

```python
class Submission:
    def adapt(self, test_images, test_metadata, negative_controls_images, negative_controls_metadata) -> None: ...
    def predict(self, test_images, test_metadata, negative_controls_images, negative_controls_metadata): ...
```

`submission/submission.py` takes the control arguments as `*args` and ignores them.
`predict` returns `(N, 2000)` float32 probabilities in the input order. Because the
array is memory-mapped, `src/cnn_predict.py` copies each plate's fields into RAM once
and runs its five passes off that copy rather than reading the file five times.

## Before submitting

Each of these must pass, in this order. They are cheap next to the cost of a wasted
leaderboard probe.

```bash
python src/train_final_cnn.py && python src/train_final.py --cnn models/final_cnn.pt
```

```bash
python src/split_bundle.py && python src/split_bundle.py --check
```

```bash
python src/verify_cnn.py
```

```bash
python src/train_final.py --exclude source_2 --cnn models/final_cnn_no_source_2.pt && python src/verify_submission.py
```

```bash
bash src/run_container.sh
```

What each one is for: `verify_cnn` checks that the container's CNN forward pass is
bit-identical to the code the CNN's numbers were measured with, and that the
four-quadrant inference the submission uses is worth what we think against the single
cached quadrant the measurement read. `verify_submission` fits a bundle without
source 2 and reproduces that held-out source's fold through the submission's own code
path. `run_container.sh` builds the image exactly as the evaluation server will and
runs the `Submission` class inside it on whole plates, with the no-source-2 bundle
mounted over the baked-in one so the number means something.

Both bugs this project shipped and caught were silent reimplementation drift with no
local symptom — a tanh GELU where torch uses the exact erf form, and a BatchNorm
reset missing `momentum = None`. Neither would have failed anything except these
checks. See NOTES.md.

## Publishing

Nothing is published yet, and nothing should be until the numbers are final: the
leaderboard is a held-out set that stops being one after a few probes.

1. `git init && git add -A` — check `git status` first. `.gitignore` keeps out
   `data/` (193 GB), `cache/`, `logs/`, `ref/` (a copy of another entry's repository),
   the assembled bundle, the intermediate `.pt` checkpoints and the challenge PDF,
   which is theirs to distribute. The two bundle chunks and the manifest **must** be
   committed; confirm with `git status --porcelain models/`.
2. Push to a public repository and record the commit hash.
3. From a clean clone of that commit, build and run. This is the only test of what
   the evaluation server actually does, and the one that catches a file gitignored by
   accident. The fixture and the held-out bundle are test inputs and are deliberately
   not in the repository, so they are mounted from the working checkout:

   ```bash
   git clone <url> /tmp/clone && cd /tmp/clone && docker build -t jumpcp-clone .
   ```

   ```bash
   docker run --rm -v $CHECKOUT/data/container_fixture:/fixture:ro -v $CHECKOUT/models/final_bundle_no_source_2.joblib:/submission/models/final_bundle.joblib:ro -v $CHECKOUT/src/container_test.py:/submission/container_test.py:ro -e OMP_NUM_THREADS=16 jumpcp-clone python /submission/container_test.py
   ```

   It must print `CONTAINER_OK` and the same accuracies as the working-tree build.
4. Fill the form at <https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge>,
   Submit tab.

## The form

| field | answer | why |
|---|---|---|
| Model Name | `Routed Compartment Stack` | shown on the leaderboard |
| Team | `Wim Dehaen` | |
| Git Repo URL | `https://github.com/dehaenw/jumpcp-2k-compartment-stack` | |
| Commit Hash | the full hash of the tested commit | not a branch name |
| Short Description | see below | |
| Training Dataset | `JUMPCP-2k-500` | the 500px set, nothing else |
| Pretrained | **No** | the ResNet18 is trained from scratch; `create_resnet18(..., pretrained=False)` |
| Domain Adaptation | **Yes** | see below |
| Test Leakage | **No** | |
| Model Type | 🟡 Other | not adversarial, generative, distance-based, meta-learning or LLM |
| I confirm that I did not use sources 4, 6, 9 or 13 | **tick** | true: those sources are not in the public data at all |

**Domain Adaptation is Yes.** The current rank-1 entry answers No while whitening per
source on the test images, but the honest answer for this entry is Yes and the
description should say which operations: per-plate normalisation, whitening within
each (source, plate-layout) group, per-plate BatchNorm re-estimation in the CNN, and
routing each plate by its image count. All of it is label-free and all of it reads
the unlabelled test images, which the rules permit explicitly — "Test-time adaptation
on the unlabelled test images through `adapt()` is permitted."

Draft short description:

> 438 handcrafted features per image, including intensity in nuclei, cells, cytoplasm
> and perinuclear rings, measured on four native 250px tiles of each field. Normalised
> per plate, whitened per source and plate layout, and routed by plate size to an
> 8-class or a 301-class model. Equal-weight blend of LDA, gradient boosting, MLPs and
> one 250px ResNet18. CPU only, no pretraining.
