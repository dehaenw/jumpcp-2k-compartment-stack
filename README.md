# BatchBench / JUMP-CP-2k — compound identification from Cell Painting images

Given one five-channel Cell Painting image (DNA, RNA, ER, AGP, Mito), identify which
of **K = 2,000** compounds the imaged cells were treated with. The test images come
from **four imaging sources that are never seen in training** (sources 4, 6, 9, 13),
so every test image is also from an unseen experimental batch and an unseen plate.

Leaderboard: <https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge> ·
report: `jumpcp_challenge_report.pdf` ·
baselines: <https://github.com/ml-jku/batchbench-baselines>

Trained on JUMPCP-2k-500 only. **Nothing from sources 4, 6, 9 or 13** was used for
training, pre-training or model selection, and no pretrained weights are used at all.

## What it does

Each 500x500 field is cut into its four native 250x250 quadrants and **438
handcrafted features** are measured per quadrant and averaged. Roughly a third of
them are compartment-resolved: nuclei are segmented with Otsu on the DNA channel and
cells with Otsu on the sum of the other four, and intensity is then measured
separately inside nuclei, inside cells, in the cytoplasm and in a ring around each
nucleus. The rest are whole-image intensity moments, band-pass energies, spot counts,
LBP and GLCM texture, channel correlations, and the count, size, shape and spacing of
nuclei. The compartment features are what distinguishes a Cell Painting profile from
a generic texture descriptor: a compound acts by moving a stain from one compartment
to another, and whole-image moments cannot see a redistribution that leaves the total
unchanged.

The images are then normalised **per plate**, which is the only reliable way to
remove the batch effect and needs no labels, so it applies to the test plates too.
Which normalisation depends on where the image is going, because the two destinations
want different things: plates with fewer than 250 images hold only the eight positive
controls and a few rare compounds, and go to an 8-class model on per-plate
median-centred features; larger plates hold the ~301-compound JUMP-Target layout and
go to a 301-class model on a regularised robust z-score followed by whitening within
each (source, plate-layout) group. A large plate that the 301-class model reads as
mostly controls is moved to the 8-class model, which guards against plate sizes that
do not exist in the public data. Each route is an **equal-weight blend**. The control
route blends shrinkage LDA, histogram gradient boosting, two MLPs (dropout 0.7 and
0.3, seven seeds each) and a 250px ResNet18 whose BatchNorm statistics are
re-estimated on each test plate and whose logits are averaged over the field's
four quadrants. The target route blends three MLPs: dropout 0.7 on
each of the two feature matrices and dropout 0.3 on the whitened one. Equal weights
because a nested weight search scored *worse* than equal weighting, and tuned
weights scored better only on the folds they were tuned on.

Everything above is label-free at test time, so the submission needs only the
unlabelled test images and their (source, batch, plate) identifiers. It runs on CPU,
in 65 to 100 minutes for the 46,150 test images depending on the host, measured in
the container. **Be careful with the headline number below:** the member set was
chosen on the same nine folds the number is read from,
which is measurably worth 0.012, and the leave-one-source-out metric is known to
overstate the leaderboard — by 0.041 overall for the current rank-1 entry, and by
much more on TARGET than on POSCON. [PREREGISTRATION.md](PREREGISTRATION.md) works
that through and commits to a predicted leaderboard score before any submission.

## Where this stands

Leave-one-source-out over the nine public sources, equal weights, nested where
anything was tuned. The rank-1 column is that entry's own published number under the
same protocol.

| | this stack | rank-1 entry | gap |
|---|---|---|---|
| POSCON (8 compounds) | **0.708** | 0.698 | +0.010 |
| TARGET (301 compounds) | **0.138** | 0.129 | +0.009 |
| REST (1,926 compounds) | 0.000 | 0.000 | 0 |
| LOSO test mix | **0.3317** | 0.323 | +0.009 |
| predicted leaderboard | 0.276 (80%: 0.251-0.302) | 0.282 actual | -0.006 |

`src/verify_submission.py` runs a bundle fitted without source 2 through the
submission's own code path on that source's 13,335 images and reproduces the research
harness to four decimals. `src/verify_cnn.py` checks the container's CNN forward pass
against the one the CNN was measured with, bit for bit.

## Layout

```
Dockerfile              what the evaluation server builds
submission/             the Submission class and its pinned requirements
models/                 final_bundle.joblib, committed as chunks (src/split_bundle.py)
src/features.py         the 438 features
src/loso.py             per-plate normalisation, whitening, the LOSO harness
src/router.py           plate-type routing and the EM recheck
src/stack.py            the model zoo and the cached per-fold predictions
src/train_final.py      fits the submitted bundle on all nine public sources
src/train_final_cnn.py  fits the control-route ResNet18
src/infer.py            the inference half: features, routing, blending
src/cnn_predict.py      the CNN's inference half, torch only
src/verify_*.py         the checks that have to pass before submitting
data/                   downloaded arrays and caches (not in the repository)
```

## Reproduce

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements-dev.txt
```

```bash
python src/download_500.py && python src/extract_features_500.py --compartments 1
```

```bash
python src/loso.py --split-prep --shrink 0.05        # the single-model baseline
```

```bash
python src/train_final_cnn.py && python src/train_final.py --cnn models/final_cnn.pt
```

```bash
python src/verify_cnn.py && python src/verify_submission.py && bash src/run_container.sh
```

## Also here

- [NOTES.md](NOTES.md) — the working log: every ablation, the four ideas that cost a
  day each and were worth nothing, and the two bugs the verification caught.
- [PREREGISTRATION.md](PREREGISTRATION.md) — what we expect on the public
  leaderboard, written before submitting, and what each outcome would mean.
- [SUBMITTING.md](SUBMITTING.md) — how this repository becomes a leaderboard entry.

## Disclosure

This entry was developed autonomously by Claude Opus 5 running in Claude Code,
under human steering: the human set the goal and the constraints, decided what to
pursue and what to freeze, and the model wrote the code, ran the measurements and
wrote the notes. Every number in this repository and in
[PREREGISTRATION.md](PREREGISTRATION.md) was measured by running the code here, not
estimated.
