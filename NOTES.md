# Notes: how this entry was built, and what did not work

The working log behind [README.md](README.md). Every number here is
leave-one-source-out over the nine public sources unless it says otherwise, and the
sections are in the order the work happened, so earlier ones are sometimes corrected
by later ones -- where that happens the later section says so.

It is kept because most of it is negative results, and a negative result that is not
written down gets re-run. Four separate ideas in here cost a day each and were worth
nothing: a molecule-conditioned classifier head (four times), eigenvalue flooring in
the whitening, global per-source whitening, and per-tile normalisation. Two cheap
things were worth more than all the modelling put together: using the 500px images
instead of the 200px ones, and measuring intensity per cell compartment.

For what the public leaderboard is expected to show, and what each outcome would
mean, see [PREREGISTRATION.md](PREREGISTRATION.md). For how the repository becomes a
submission, see [SUBMITTING.md](SUBMITTING.md).

## What the data actually looks like

95,215 training images over 9 public sources, 102 batches, 1,534 plates.
Source 2 is the designated validation source; the other eight are for training.

| subset | compounds | train images/compound | share of **private test** |
|---|---|---|---|
| POSCON | 8 | ~5,225 | 36% |
| TARGET | 293 | ~70 | **55%** |
| REST | 1,926 | ~10 | 9% |

Published best overall accuracy is **0.260** (ARM-BN); chance is 0.0005.
Per subset the best entries sit at POSCON 0.665, TARGET 0.035, REST 0.004.

**Where the headroom is.** Overall accuracy is a weighted average of the three
subsets. POSCON is already at 0.66 and is only 36% of the test set, so the
remaining POSCON headroom is worth about +0.12 overall. TARGET is 55% of the test
set and sits at 0.035 — moving it to a modest 0.30 is worth **+0.15 overall on its
own**. REST is capped at +0.09 even if solved perfectly. **TARGET is the prize.**

## Four findings that shaped the approach

**1. Plate identity collapses the label space for 55% of the test set.** All 293
JUMP-Target compounds live on 76 dedicated plates of ~320 images holding ~301 distinct
compounds (the 293 TARGET plus the 8 positive controls). Every other plate holds at most
202 images. The gap is clean in all nine public sources, and in the private test the
target plates are *larger* still — 409 images/plate against 45 for POSCON plates and 23
for REST plates. Image counts per plate are readable straight off `test_metadata`, and
the challenge explicitly permits grouping test images by the supplied identifiers at
inference.

A threshold of 240 images per plate reproduces the released `group` column for all
95,215 training images with **zero errors** — in fact `group` turns out to *be* a
function of plate type, not of compound: 227 of the 293 JUMP-Target compounds also
appear on ordinary plates, where they are labelled `rest`. So the candidate sets must be
the label sets observed on each plate type, not a per-compound group.

Learning those sets from the eight training sources and applying them to source 2
contains **100%** of its true labels, while cutting the label space from 2,000 to
**301** on target plates and to 1,934 elsewhere. That is a 6.6x reduction on the 55% of the test set that carries most of the
available headroom, for free, before any model is involved. (`src/plate_prior.py`)

*Measured effect so far: small.* The restriction is lossless, but a softmax model
trained with cross-entropy already assigns the 1,926 REST classes very low prior
probability, so it was rarely making the errors the mask removes (+0.0003 on the
test-mix proxy). It is worth keeping — free and strictly non-harmful — but it is
insurance, not the win I first took it for. It should matter more for any method that
treats classes symmetrically, or if REST recall ever improves.

**2. The negative controls are available at test time.** The submission contract
(`batchbench-baselines/README.md`) passes
`adapt(test_images, test_metadata, negative_controls_images, negative_controls_metadata)`.
So DMSO controls *from the unseen test plates* are in hand at inference. Control-based
per-plate normalisation and per-source whitening are therefore fully reproducible on
the test sources — and the released baselines do not do this at all: their transform is
`ToImage` + `ToDtype(scale=True)` with `statistics=None`, i.e. no normalisation
whatsoever. Negative controls cover 1,530 of 1,534 training plates, median 32 wells
per plate.

*Measured: centring helps a lot, scaling badly hurts, and controls are not needed.*
An ablation over normalisation schemes (`src/norm_ablation.py`), shrinkage LDA on two
transfer tasks trained on the eight training sources and tested on source 2:

| normalisation | POSCON 8-way | TARGET 293-way |
|---|---|---|
| raw (global z) | 0.468 | 0.0329 |
| per-plate **median centring**, all wells | **0.593** | **0.0486** |
| per-plate median centring, controls only | 0.579 | 0.0472 |
| per-plate robust z (centre + MAD), all wells | 0.262 | 0.0016 |
| per-plate robust z (centre + MAD), controls | 0.229 | 0.0026 |
| per-source robust z | 0.142 | 0.0039 |

So subtracting the plate median is the part that matters, and **dividing by the plate
MAD destroys the signal** — it is estimated from ~32 wells per plate and injects more
noise than the scale difference it removes. Fitting on all wells slightly beats fitting
on the DMSO controls, probably because control wells sit in column 02 while the positive
controls sit at columns 01/24, so control statistics are position-mismatched; all-wells
statistics are also computable from the test images alone. Per-source sphering (TVN)
was harmful in every configuration tried (test-mix proxy 0.218 -> 0.049), whether fitted
on controls or on all wells. The leaderboard entry Wim described used per-source
whitening successfully, so this is likely specific to a 323-feature set — whitening
amplifies low-variance directions, which here are mostly noise.

**3. Chemical structure is a weak auxiliary signal; shared protein target is a strong one.**
Over all 1,995,003 compound pairs, only 0.013% exceed Tanimoto 0.5, and just 18% of
compounds have *any* neighbour above 0.5. Broken down by the subset that matters:

| subset | has ECFP neighbour > 0.5 | shares a protein target with another compound |
|---|---|---|
| POSCON (36% of test) | 0% | 0% |
| TARGET (55% of test) | 9.4% | **96%** (mean 4.5 partners) |
| REST (9% of test) | 16.4% | 1% annotated |

JUMP-Target was *designed* to span diverse mechanisms, so its compounds are
deliberately structurally non-redundant — which is exactly why ECFP has little to
work with there. But 276/293 TARGET compounds carry protein-target annotations and
96% of them share a target with another TARGET compound. For tying the label space
together where it pays, **MoA/target annotation is roughly ten times richer than
fingerprint similarity** as *available* structure. (Measured caveat below: that
availability did not translate into model gains.) The 8 POSCON compounds are mutually orthogonal both ways,
so for 36% of the test set label-space structure contributes nothing and the problem
is purely imaging + domain shift.

**4. Well position would be a 36% leak, but it is not exposed.** The 8 POSCON
compounds sit at perfectly deterministic plate-edge wells (e.g. label 1491 at
A01/E24/I01/M24, label 235 at D24/H01/L24/P01) on 1,437 of 1,534 plates. Training
filenames contain the well, so a lookup table would score ~36% — above every
published entry. The evaluation server passes only `(source_id, batch_id, plate_id)`,
so this is closed. Worth knowing for two reasons: do not accidentally build a
validation set that leaks it, and note that POSCON images are all plate-edge wells,
so some of the baselines' POSCON accuracy may come from edge artefacts rather than
compound phenotype.

## Approach

1. **Features.** 323 handcrafted per-image features: per-channel intensity
   distribution, GLCM texture at three distances, a difference-of-Gaussians
   granularity spectrum, Sobel edge statistics, LBP histograms; Otsu-mask object
   morphology for nuclei (DNA) and cell body (AGP); nuclear in/out intensity ratios;
   and all 10 cross-channel correlations.
2. **Transductive plate-type restriction.** Mask the label space per image using the
   plate-size rule above (`src/plate_prior.py`).
3. **Control normalisation.** Robust z-score against same-plate DMSO controls, with a
   plate → batch → source → global fallback chain.
4. **Per-source sphering (TVN).** PCA whitening fitted on each source's normalised
   controls, so directions that vary among *untreated* wells are down-weighted.
5. **Classifier.** Cosine nearest-centroid and shrinkage LDA first, then a
   molecule-conditioned head (below).
6. **Label-space structure.** Rather than a free 2,000-way linear classifier, build the
   class weight matrix as `W = g(molecular features) + free residual`, with
   `g` over ECFP counts, RDKit descriptors and the MoA target multi-hot. This is the
   contrastive image/molecule alignment, framed so that the fixed 2,000-class label
   set is used properly: statistical strength is shared across compounds with a
   common target, while the free residual lets POSCON — where structure is useless —
   fit unconstrained.
7. **CNN path.** A 5-channel ResNet18 over per-plate pixel-normalised images with the
   same molecule-conditioned head (`src/plate_pixel_stats.py`, `src/cnn_data.py`,
   `src/model_cnn.py`, `src/train_cnn.py`), trained with the dihedral group and
   per-channel gain/offset jitter, adapted at test time by re-estimating the trunk's
   BatchNorm statistics on the unlabelled target images.
8. **Ensemble.** Average the two models' log-softmax scores, then apply the plate-type
   mask (`src/ensemble.py`). This is the largest single gain in the project.

## Results

Validation is source 2 held out as an unseen source, with its plate statistics fitted
only on its own wells, as a submission would inside `adapt()`. Because the public and
private splits have very different subset mixes, the headline number is the
**test-mix proxy**: subset accuracies reweighted to the private-test proportions
(0.36 POSCON / 0.55 TARGET / 0.09 REST). It is a proxy, not a leaderboard score —
source 2 is a public source and is probably easier than the four held-out ones.

Pipeline: 323 handcrafted features -> per-plate median centring -> global standardise ->
MLP or molecule-conditioned head, loss reweighted to the test subset mix, plate-type
label mask at inference. Mean ± sd over 3 seeds.

| model | test-mix proxy | POSCON | TARGET | REST |
|---|---|---|---|---|
| cosine nearest-centroid | 0.0095 | 0.0010 | 0.016 | 0.0014 |
| MLP, no normalisation | 0.1771 | 0.4757 | 0.0091 | 0.0003 |
| MLP, plate-centred | 0.2175 | 0.5475 | 0.0349 | 0.0040 |
| molecule-conditioned, `linear` (free weights) | 0.2165 ± 0.0010 | 0.5332 ± 0.0074 | 0.0425 ± 0.0031 | 0.0038 ± 0.0005 |
| molecule-conditioned, `structural` (ECFP+desc+MoA) | 0.2201 ± 0.0029 | 0.5483 ± 0.0056 | 0.0391 ± 0.0020 | 0.0035 ± 0.0002 |
| molecule-conditioned, `structural` (RDKit desc only) | **0.2218 ± 0.0024** | 0.5505 ± 0.0055 | 0.0408 ± 0.0031 | 0.0030 ± 0.0007 |

### CNN path

5-channel ResNet18 (13.3M params) trained from scratch on the raw 200x200 images, same
molecule-conditioned `structural` head, same held-out source and same proxy. Single
seed, so differences under ~0.01 are not meaningful. `variant` is the inference-time
choice that scored best; AdaBN re-estimates the trunk's BatchNorm statistics on the
unlabelled target images, per source or per plate.

| epochs | pixel norm | batching | init | aug | best variant | proxy | POSCON | TARGET | REST |
|---|---|---|---|---|---|---|---|---|---|
| 12 | plate centre+scale | source | scratch | photometric | adabn-plate+mask | **0.2317** | **0.6219** | 0.0121 | 0.0011 |
| 12 | plate centre+scale | source | scratch | — | adabn-plate+mask | 0.2202 | 0.5884 | 0.0134 | 0.0009 |
| 40 | plate centre+scale | source | scratch | — | adabn-plate+mask | 0.2202 (@ep10) | 0.5933 | 0.0101 | 0.0009 |
| 12 | plate centre+scale | random | scratch | — | adabn-source+mask | 0.2118 | 0.5510 | 0.0225 | 0.0014 |
| 12 | plate centre+scale | random | ImageNet | — | +mask | 0.2090 | 0.5445 | 0.0218 | 0.0011 |
| 12 | none | random | scratch | — | adabn-source+mask | 0.2058 | 0.5258 | 0.0280 | 0.0026 |
| 12 | none | random | ImageNet | — | adabn-source+mask | 0.1997 | 0.5042 | 0.0310 | 0.0034 |
| 24 | plate centre+scale | source | scratch | photometric | +mask | 0.1871 | 0.5151 | 0.0013 | 0.0003 |

Before adaptation the plainest configuration — no normalisation, no pretraining, random
batches — scores **0.1820**, against the published ResNet18 baseline of 0.175. That
agreement is the best evidence available that this validation setup is measuring the
same thing the leaderboard measures.

### Ensemble: CNN + handcrafted features

Mean of the two models' log-softmax scores, mask applied afterwards. `w_cnn` is the
weight on the CNN.

| w_cnn | proxy | POSCON | TARGET | REST |
|---|---|---|---|---|
| 0.0 (features only) | 0.2176 | 0.5501 | 0.0336 | 0.0026 |
| 0.4 | 0.2441 | 0.6234 | 0.0336 | 0.0026 |
| **0.7** | **0.2484** | **0.6492** | 0.0244 | 0.0020 |
| 1.0 (CNN only) | 0.2318 | 0.6222 | 0.0121 | 0.0011 |

Published baselines, on the **private test set** (so not directly comparable): ResNet18
0.175, deepCORAL 0.201, AdaBN 0.244, TENT 0.249, ARM-BN 0.260; best POSCON 0.665,
best TARGET 0.035, best REST 0.007.

### What the CNN runs say

- **The ensemble is the biggest lever found so far: +0.027** over the better component
  (0.2484 against 0.2318 and 0.2176). Its POSCON, 0.649, beats *both* components and
  essentially matches the best published POSCON of 0.665. The two models fail
  differently and the failures are close to independent: the CNN reads gross visual
  phenotype, the 323 features read small shifts in measured quantities. The weight
  curve is broad — anything from 0.5 to 0.8 scores ≥0.245 — so the gain is not a
  knife-edge fit, though `w_cnn` was chosen on the validation source and that one
  scalar is mildly optimistic.
- **Per-plate pixel normalisation barely matters for a CNN** (+0.006, against roughly
  +0.04 at the feature level). BatchNorm plus test-time re-estimation already absorbs
  most of what the explicit normalisation removes. This is the one place where the
  feature-path finding did *not* carry over.
- **Making every training batch come from a single source is worth +0.008** and pushes
  POSCON from 0.551 to 0.588. The reasoning: with homogeneous batches the BatchNorm
  statistics seen during training are one source's statistics, which is the condition
  the network meets at test time once AdaBN re-estimates them on the unseen source.
  It is the cheap part of what ARM-BN buys without learning a context encoder, and it
  also flips the best inference variant from per-source to per-plate adaptation.
- **Photometric augmentation is worth +0.0115**: per-image, per-channel multiplicative
  gain and additive offset jitter, plus channel dropout. These are the right
  augmentations because they are the nuisance — what differs between imaging sites is
  staining concentration, exposure and background.
- **ImageNet initialisation does not help** (0.1997 vs 0.2058 unnormalised; 0.2090 vs
  0.2118 normalised). Unsurprising for 5-channel fluorescence at 200x200.
- **Short schedules only.** A 40-epoch run peaks at **epoch 10** and loses 0.025 by
  epoch 20 as training loss falls to 1.6; 24 epochs with augmentation is worse than 12
  (0.1871 vs 0.2317) and its TARGET accuracy collapses to 0.0013. With ~41 images per
  class the network memorises, and neither photometric augmentation nor label smoothing
  bought back the longer schedule.
- **AdaBN is worth much less here than in the paper**: +0.022 (0.1820 -> 0.2045) against
  their +0.069 (0.175 -> 0.244). Part of the explanation is that source 2 has 218 plates
  of median 36 images, so per-plate statistics are noisy; per-source adaptation was
  better than per-plate in every configuration *except* the source-batched ones, where
  the model had been trained to expect narrow statistics.
- **The CNN is actively bad at TARGET** — 0.012 to 0.028, against 0.034 to 0.043 for the
  feature model — and every change that improved its POSCON made its TARGET worse. The
  two subsets are pulling in opposite directions, which is why the ensemble wins.

### The TARGET specialist and the composed predictor

TARGET images sit on JUMP-Target plates, which the plate-size rule identifies from
`test_metadata` alone. Restricting to those plates gives a 301-way problem over 21,112
training images, where POSCON is 3.4% of the images instead of 51%. Trained that way
both model families improve sharply on TARGET:

| model | TARGET accuracy |
|---|---|
| generalist CNN (2000-way) | 0.0121 |
| best published | 0.035 |
| specialist CNN (301-way, 12 epochs, no augmentation) | 0.0437 |
| generalist features (2000-way) | 0.0408 |
| specialist features, free linear head | 0.0547 |
| specialist features, ECFP+desc+MoA head | 0.0528 |
| **specialist features, RDKit-descriptor head** | **0.0573** |

Source 2 holds ~2,343 TARGET-group images, so at p ≈ 0.04 the standard error is about
±0.004. Differences of 0.003 between neighbouring configurations are noise; the ones
called out below are 2.5 standard errors or more.

Specialist CNN, every configuration tried:

| TARGET | schedule | batching | aug | wd | d_emb | best epoch |
|---|---|---|---|---|---|---|
| **0.0437** | 24 | random | no | 0.05 | 256 | 12 |
| 0.0352 | 15 | random | yes | 0.05 | 256 | 15 |
| 0.0349 | 24 | random | yes | 0.2 | 128 | 21 |
| 0.0339 | 24 | random | yes | 0.05 | 256 | 12 |
| 0.0300 | 15 | source | yes | 0.05 | 256 | 15 |
| 0.0251 | 40 | random | no | 0.05 | 256 | 40 |
| 0.0182 | 40 | random | yes | 0.05 | 256 | 40 |
| 0.0137 | 80 | random | yes | 0.05 | 256 | 80 |

`src/compose.py` then routes by plate type: off target plates, the generalist pair over
1,934 candidates; on target plates, generalist and specialist blended inside the
301-candidate space. Weights `a` (CNN vs features), `b` (specialist CNN vs specialist
features) and `c` (specialist weight on target plates) are swept.

| predictor | proxy | POSCON | TARGET | REST |
|---|---|---|---|---|
| generalist pair only | 0.2484 | 0.6492 | 0.0244 | 0.0020 |
| **composed, a=0.8 b=0.5 c=0.8** | **0.2704** | 0.6454 | **0.0671** | 0.0017 |

**+0.022 on the proxy, with TARGET nearly tripled.** POSCON is preserved because the
generalist still carries 20% of the weight on target plates, which is what rescues the
836 POSCON images living there (the specialist alone manages only 0.18 on them). The
top eight weight combinations all score 0.268-0.269, so the optimum is a plateau, not a
spike — but three weights were chosen on the validation source, so read 0.2693 as
mildly optimistic.

Specialist findings that differ from the generalist's:

- **Source-homogeneous batching hurts TARGET in both models** (specialist 0.0352 ->
  0.0300; generalist 0.0225 -> 0.0134). It buys POSCON by making the network lean on
  narrow BatchNorm statistics, and that is the wrong trade for fine discrimination.
- **Longer schedules degrade monotonically**: the optimum is epoch 12, then 0.0251 at
  40 epochs and 0.0137 at 80.
- **Photometric augmentation hurts the specialist**, where it helped the generalist:
  0.0437 without against 0.0339 with, at the same epoch of the same schedule, and
  0.0251 against 0.0182 at 40 epochs. Two independent confirmations with the same sign.
  The mechanism is visible in the asymmetry: per-channel gain and offset jitter destroys
  exactly the small intensity differences that separate 293 structurally-similar
  compounds, while POSCON's gross phenotypes survive it and gain the robustness.
  Heavier weight decay and a smaller embedding did not rescue it (0.0349).
- **ECFP and MoA still add nothing**, even here where TARGET accuracy is 0.057 rather
  than 0.04 (0.0528 with all blocks against 0.0573 with descriptors alone). That is the
  third independent confirmation. Molecular conditioning itself still helps a little
  (0.0573 structural against 0.0547 for a free linear head).

### The 100k-compound extension: the encoder learns, the transfer does not

Done, with the honest split enforced (`src/profiles.py` drops source_2, our
validation source, and sources 4/6/9/13, the challenge's private test):
473,856 wells, 115,731 compounds, consensus profile per compound after per-plate
median centring, PCA to 256 dims keeping 98.6% of the variance. The molecule
encoder (`src/pretrain_molenc.py`) is then trained by symmetric InfoNCE against
those phenotypes, and evaluated by retrieval on 5,000 compounds held out
entirely — chosen to exclude the challenge's 2,000, so the metric is clean while
the challenge compounds stay in the training half.

**Structure predicts phenotype, clearly:**

| schedule | top-1 | top-10 | top-100 | median percentile rank |
|---|---|---|---|---|
| 60 epochs (best at ep 10) | 0.0128 (64x) | 0.0582 | 0.2156 (10.8x) | 10.9 |
| **12 epochs** | **0.0156 (78x)** | 0.0638 | 0.2204 (11.0x) | 10.8 |
| random | 0.0002 | 0.0020 | 0.0200 | 50.0 |

Given a structure it has never seen, the encoder puts the true phenotype in the
top 2% of 5,000 candidates half the time. This is the first point in the project
at which chemistry demonstrably predicts phenotype, and it needed ~58x more
compounds than the challenge supplies.

**Transferring it into the classifier head buys nothing.** Six arms into the
301-way TARGET specialist, with a layout control that separates the pretrained
weights from the ECFP+descriptor input they arrive with:

| arm | molecular input | encoder init | TARGET |
|---|---|---|---|
| pretrained (12-ep encoder) | ECFP + descriptors | pretrained | 0.0587 |
| frozen (12-ep encoder) | ECFP + descriptors | pretrained, frozen | 0.0577 |
| frozen (60-ep encoder) | ECFP + descriptors | pretrained, frozen | 0.0577 |
| baseline | 209 RDKit descriptors | random | 0.0573 |
| pretrained (60-ep encoder) | ECFP + descriptors | pretrained | 0.0564 |
| layout control | ECFP + descriptors | random | 0.0544 |

The whole spread is 0.0042 against a standard error of 0.0047 — **less than one
standard error across every arm**. The best pretrained arm beats the descriptor
baseline by 0.0014, or 0.3 standard errors.

Two reasons this is coherent rather than a bug:

- **The retrieval is an order of magnitude too coarse for the task.** Top-100 of
  5,000 at 11x enrichment localises a compound to roughly 2% of chemical space,
  about 100 compounds. The task is to pick 1 of 301 on a plate. Knowing the
  rough phenotypic neighbourhood does not separate neighbours.
- **The objectives want different things.** Pretraining predicts a *consensus*
  profile, averaged over ~3 wells and several sources — exactly the quantity
  that per-plate centring and source averaging make stable. Classification needs
  to discriminate a *single image* from an unseen source. The class-weight matrix
  only has to be discriminative in the image embedding space, and chemical
  smoothness is not that; the earlier +0.005 from the molecule-conditioned head
  was a parameterisation effect, and a better-informed `g` does not amplify it.

So the molecular side is now closed as a source of gains for this benchmark, not
for want of scale or signal, but because the signal it carries is the wrong
resolution and the wrong quantity. If the 100k set is worth revisiting it is for
the **image** trunk — a 115k-way auxiliary task or self-supervision over the
image shards (`cp-bg-bench-anon/jump-c`, 212 GB) — not for the ligand side.

### Artifacts of the 100k work



The useful artifact is the assembled well-level profile table, not pixels:

| artifact | size |
|---|---|
| `cpg0016-jump/source_all/workspace/profiles_assembled/COMPOUND/v1.0/profiles.parquet` | 10.1 GB |
| the same as learned CPCNN embeddings | 2.4 GB |
| `cp-bg-bench-anon/jump-c` on HuggingFace (images, webdataset) | 212 GB |
| raw cpg0016 images | ~115 TB |

The profile table is 804,844 wells x 3,673 CellProfiler features keyed by
`Metadata_Source / Plate / Well / JCP2022`, covering **115,795 compounds**.

**It contains the challenge's test sources, so it can only be used with a principled
split.** The good news is that the honest split is almost free:

| | wells | compounds |
|---|---|---|
| all of it | 804,844 | 115,795 |
| excluding test sources 6 and 9 and validation source 2 | 473,856 | **115,731** |

Only **64 compounds** are lost. (Sources 4, 13 and 15 contribute no compound profiles to
this file; source 9 alone is 160k wells, so the cut is large in wells and negligible in
chemistry.) All 2,000 challenge compounds are present, and all of them in allowed
sources. `data/jump_meta/cpg0016_compound_profile_index.parquet` holds the metadata
index so the split can be enforced without re-downloading.

`data/mol_bigset.npz` holds ECFP6 counts and RDKit descriptors for all 115,796
compounds (13 unparseable), `data/pheno_consensus.npz` the consensus phenotypes,
`data/molenc_pretrained*.pt` the encoders with the feature spec needed to replay
their input layout (`src/molenc_features.py`), so `--molenc-init` in either
trainer reproduces the transfer arms.

### What the ablations say about the contrastive idea

Conditioning the class weights on molecular features **does help, consistently but
modestly**: all six `structural` runs beat all three `linear` runs, for +0.005 on the
proxy. Two caveats, both against the original rationale:

- **The gain is in POSCON (0.533 -> 0.551), not TARGET (0.0425 -> 0.0408).** POSCON is
  exactly where chemical similarity cannot possibly help — those 8 compounds are
  mutually orthogonal by structure *and* by target. So this is not chemical-neighbour
  information sharing; it is a parameterisation effect. Constraining 2,000 class weight
  vectors to the span of a low-dimensional molecular projection regularises a head that
  otherwise has 2,000 free embeddings fitted from as few as 10 images each.
- **ECFP and the MoA multi-hot add nothing over 209 RDKit descriptors** (0.2201 vs
  0.2218, i.e. descriptors alone are marginally better). The measured richness of
  shared-target structure did not convert into accuracy. The likely reason is that
  TARGET accuracy is only ~4%, so there is almost no correct signal to propagate
  between related compounds — neighbour structure cannot be exploited by a model that
  cannot identify the neighbours.

Practical reading: keep the molecule-conditioned head as a regulariser, use the cheap
descriptor block, and do not expect the chemistry to carry the TARGET subset until the
image representation itself is much stronger.

### Calibration against the live leaderboard (read this before trusting any number above)

The live leaderboard and the top entry's public repo
(<https://github.com/daenuprobst/batchbench-simple>) together make the gap between
this project's internal metric and the leaderboard measurable. Two things follow,
and both are corrections to claims made earlier in this file.

**1. Source-2 validation overstates the leaderboard by 0.07-0.12.** The same models,
measured both ways:

| model | source-2 test mix | leaderboard | gap |
|---|---|---|---|
| ARM-BN ResNet18 | 0.340 | 0.258 | -0.082 |
| CS-ARM-BN ResNet18 | 0.332 | 0.259 | -0.073 |
| Otsu-LDA-Boosting (rank 1) | 0.402 | 0.282 | -0.120 |
| the same entry, leave-one-source-out mean | 0.323 | 0.282 | -0.041 |

Our composed predictor scores 0.2720 on source 2, so its expected leaderboard score
is roughly **0.19-0.21**, which would place it around rank 7 — below every ARM-BN
variant. The earlier claim in this file that the composed predictor "beats the best
published baseline at 0.260" was wrong: it compared our source-2 number against other
people's private-test numbers.

**Superseded in part by [PREREGISTRATION.md](PREREGISTRATION.md)**, which reads the
same gap per subset from the leaderboard's own POSCON/TARGET/REST columns instead of
as one scalar. The -0.041 below is -0.029 on POSCON and -0.056 on TARGET, and the
difference matters because our margin is on TARGET.

**Leave-one-source-out is the internal metric to use.** It tracks the leaderboard to
within 0.04 where source 2 is off by 0.12, because source 2 is the easiest public
source (the rank-1 entry ranges from 0.252 on source 11 to 0.402 on source 2).

**2. POSCON is this project's biggest deficit, not TARGET.** On the same source-2
protocol:

| | POSCON | TARGET | REST | test mix |
|---|---|---|---|---|
| ARM-BN ResNet18 | 0.843 | 0.063 | 0.006 | 0.340 |
| Otsu-LDA-Boosting (rank 1) | 0.815 | **0.195** | 0.000 | 0.402 |
| this project, composed | 0.651 | 0.067 | 0.000 | 0.272 |

Our POSCON is 0.19 below ARM-BN's on identical data, which by itself accounts for
0.069 of the 0.068 test-mix gap. The earlier claim that "POSCON is close to solved,
0.645 against a published ceiling of 0.665" was the same cross-protocol error: 0.665
is a private-test number, and on source 2 the ceiling is above 0.84. Our TARGET
(0.067) is in fact level with ARM-BN's (0.063) and a third of rank 1's (0.195).

**What the rank-1 entry does differently**, in rough order of likely importance:

- **Trains on JUMPCP-2k-500, not 2k-200.** Every leaderboard entry does. We used the
  200x200 set throughout, which is 6x fewer pixels.
- **Tiles each 500x500 image into four 250x250 tiles**, computes features per tile and
  averages, which cuts feature variance about twofold for free.
- **Regularises the MAD** in the per-plate robust z-score: `(F - med) / (mad +
  1e-3*|med| + 1e-6)`, then clips to +-20. Our unregularised MAD division was
  catastrophic (POSCON 0.593 -> 0.262), which now looks like an artifact of the missing
  regulariser rather than a fact about plate scaling.
- **Whitens within (source x plate-layout) groups with 0.2 shrinkage**, and their own
  ablation shows it is worth +0.035 test mix. Our unshrunk per-source TVN whitening
  hurt badly. Same lesson as the MAD: the operation was right, the regularisation was
  missing.
- **Routes to an 8-class model off target plates** rather than masking to 1,934
  candidates. Measured here: worth only +0.0016, because a softmax head already gives
  the rare classes almost no mass. Theirs gains more because LDA does not.
- **Abandons REST deliberately** (REST 0.000). Correct: 9% of the test set at ~0.002.
- 308 features per tile from a richer segmentation (nuclei, cells, cytoplasm, and rings
  around nuclei, band-pass energies, spot counts, LBP, GLCM, cross-channel
  correlations, nucleus count/size/shape/spacing).

**Rank 2 did no training at all**: an ensemble of three released CS-ARM-BN checkpoints
with flip test-time augmentation and per-plate BatchNorm adaptation, 0.269. The
released checkpoints are therefore a strong and freely usable starting point, and they
are strong exactly where we are weak (POSCON) and weak where our specialist is
strongest (TARGET).

### Leave-one-source-out ablation (200px features, shrinkage LDA)

Now that the internal metric is leave-one-source-out, the normalisation choices are
worth re-measuring, with clipping to +-20 as the rank-1 entry does:

| norm | whiten | route | LOSO test mix | POSCON | TARGET | worst source |
|---|---|---|---|---|---|---|
| **centre** | none | 8-class | **0.1910** | 0.475 | 0.035 | 0.112 |
| rz-reg | source x layout | 8-class | 0.1865 | 0.449 | 0.044 | 0.057 |
| rz-reg | none | 8-class | 0.1862 | 0.466 | 0.032 | 0.117 |
| rz-reg | source | 8-class | 0.1847 | 0.451 | 0.039 | 0.040 |
| rz (unregularised) | none | 8-class | 0.1736 | 0.438 | 0.028 | 0.096 |
| rz-reg | source x layout | none | 0.1512 | 0.388 | 0.019 | 0.010 |

Three readings, two of which correct earlier entries in this file:

- **Routing by plate layout is worth +0.035** (0.1512 -> 0.1865), reproducing the
  rank-1 entry's own ablation figure. This is the one piece of their pipeline that
  transfers to our features intact.
- **The earlier "per-plate MAD scaling is catastrophic" result was an artifact of not
  clipping.** `src/normalize.py` divided by the MAD and kept the result unbounded, so
  a near-zero MAD produced enormous values that wrecked the classifier (POSCON 0.593
  -> 0.262). With clipping to +-20 the same operation costs 0.017, and with the
  regulariser `mad + 1e-3*|med| + 1e-6` it costs 0.005. Per-plate centring is still
  the best of the three, so the recommendation does not change -- but the reason does,
  and the effect is a twentieth of what was claimed.
- **Their whitening does not transfer to our features.** All three whitening variants
  sit within 0.002 of no whitening at all, trading POSCON down (0.466 -> 0.449) for
  TARGET up (0.032 -> 0.044), and they make the worst source much worse (0.117 ->
  0.040). Their +0.035 must come from an interaction with their own features.

The last point is the useful one: **the 0.191-to-0.316 gap is not in the
preprocessing.** It is in the features and the resolution, which is what the 500px
work tests.

Our own source-2-to-LOSO ratio confirms the calibration independently: the best
config scores 0.2374 on source 2 against 0.1910 LOSO, a ratio of 0.80, and the rank-1
entry's 0.402 against 0.323 is also 0.80.

### 500px with tiling: the largest single gain in the project

The 200px ablation said the gap to the rank-1 entry was not in the preprocessing, so
the test was resolution. Same 323 features, same shrinkage LDA, same routing, same
leave-one-source-out protocol; the only change is four 250x250 tiles of a 500x500
image, feature vectors averaged over the tiles (`src/extract_features_500.py`,
61 minutes on 19 workers, plus a weak-Otsu guard that blanks tiles whose Otsu split is
under 5 background standard deviations).

| | 200px | 500px tiled | gain |
|---|---|---|---|
| POSCON | 0.475 | 0.613 | +0.138 |
| TARGET | 0.035 | 0.071 | +0.036 |
| LOSO test mix | 0.1910 | **0.2606** | **+0.070** |

Worth stating plainly: this is plain LDA on handcrafted features. It beats everything
else in this project, including the CNN, the molecule-conditioned head and the
composed specialist stack, none of which are in it. The session spent its effort on
modelling when the binding constraint was pixels.

**Per-route preprocessing adds another +0.007.** The 500px ablation shows whitening
lifts TARGET (0.067 -> 0.081) and costs POSCON (0.610 -> 0.573). Since routing already
sends the two plate layouts to different models, each can take the preprocessing that
suits it: per-plate centring for the 8-class control model, regularised robust z plus
shrunk whitening for the 301-class target model (`--split-prep`).

| configuration | LOSO test mix | POSCON | TARGET |
|---|---|---|---|
| **split-prep, shrink 0.05** | **0.2679** | 0.614 | 0.084 |
| split-prep, shrink 0.2 | 0.2665 | 0.614 | 0.081 |
| split-prep, shrink 0.5 | 0.2643 | 0.613 | 0.077 |
| centring only | 0.2606 | 0.613 | 0.071 |
| regularised robust z only | 0.2572 | 0.610 | 0.067 |
| rz-reg + whitening everywhere | 0.2518 | 0.573 | 0.081 |
| centring + whitening everywhere | 0.2468 | 0.577 | 0.070 |
| rz-reg + whitening, **no routing** | 0.2293 | 0.551 | 0.055 |

Routing is worth +0.039 at 500px (0.2293 -> 0.2679), against +0.035 at 200px and the
+0.035 the rank-1 entry reports. It is the one part of their pipeline that transfers
to our features unchanged; their whitening, applied everywhere, does not.

**LOSO 0.2679 at this point in the session**, calibrating to roughly 0.227 on the
leaderboard (the rank-1 entry's LOSO-to-leaderboard gap is -0.041), around rank 5.
The rank-1 entry was at 0.316 LOSO, so 0.048 of their lead remained unexplained by
resolution, tiling, normalisation or routing. The diagnosis in the paragraph that
followed here was that it sat in their richer features -- intensity inside cells,
nuclei, cytoplasm and rings around nuclei -- and in their LDA+boosting ensemble.

That diagnosis turned out to be right about the features and right about the
boosting, and the sections below close the gap and pass it: the compartment block is
worth +0.015 and boosting +0.008. The current best is 0.3317; this 0.2679 is kept
because the ablation above is what the later sections are measured against.

### Rebuilding the stack on the 500px features

`src/stack.py` fits several classifiers per route per held-out source and caches
each one's held-out probabilities under `data/stack/`; `src/blend.py` then weighs
them without refitting anything. Preprocessing is frozen at the best 500px
configuration (per-plate centring for the control route, regularised robust z plus
shrunk per-(source, layout) whitening for the target route).

Two facts make this cheap. Every image is routed to exactly one of the two models,
and the private-test mix is a weighted sum over subsets of a mean over sources of a
ratio of correct images to images -- so the score splits exactly into a target-route
term plus a control-route term, and each route's weights can be searched alone. The
split is verified: the 0.2679 baseline decomposes into 0.0476 from the target route
and 0.2203 from the control route.

**Ensemble weights fitted on the reported folds are not a measurement.** Blending
the whitened and the unwhitened LDA (the two preprocessings, same classifier) gives:

| selection of the two blend weights | LOSO test mix |
|---|---|
| none -- whitened only, as before | 0.2679 |
| none -- fixed 50/50 | 0.2613 |
| best grid point on the nine reported folds | **0.2726** |
| chosen per fold on the other eight folds (`--nested`, step 0.25) | 0.2537 |
| chosen per fold on the other eight folds (`--nested`, step 0.05) | 0.2494 |

The tuned 0.2726 is worth nothing: the weight that wins on one source loses on the
next, and an honest selection scores *below* the single model. An untuned 50/50
blend is also below it. So blending the two preprocessings does not work, and every
later ensemble number here is the nested one.

This is the same error that inflated every earlier number in this file, in a new
place. It is cheap to make and cheap to check.

#### The MLP is the first model in this project to beat LDA

A three-layer MLP (1024-512, BatchNorm, GELU, dropout 0.3, label smoothing 0.05,
one-cycle AdamW) on the same per-route features. Its epoch is chosen on an inner
validation source -- the smallest training source that has target plates -- which
is **excluded from fitting**, so the MLP trains on seven sources where the LDA
trains on eight, and the held-out source is touched by nothing.

Route accuracy per held-out source (all groups on that route's plates):

| held out | target: LDA | target: MLP | control: LDA | control: MLP |
|---|---|---|---|---|
| source_1 | - | - | 0.349 | 0.379 |
| source_10 | 0.094 | 0.103 | 0.651 | 0.640 |
| source_11 | 0.083 | 0.090 | 0.506 | 0.512 |
| source_15 | - | - | 0.292 | 0.301 |
| source_2 | 0.146 | 0.160 | 0.507 | 0.503 |
| source_3 | 0.093 | 0.093 | 0.431 | 0.423 |
| source_5 | 0.097 | 0.107 | 0.586 | 0.583 |
| source_7 | 0.113 | 0.102 | 0.173 | 0.181 |
| source_8 | **0.004** | **0.116** | 0.558 | 0.543 |
| mean | 0.090 | **0.110** | 0.450 | 0.452 |

On the control route it is a tie. On the target route it wins on six of seven
sources, and on source 8 it simply does not have the failure mode: the LDA on
whitened features scores 0.004 there and the MLP scores 0.116 on exactly the same
input. A linear discriminant has to use the whitened axes as given; a network can
learn to ignore the ones whitening has blown up.

#### Tuning the MLP, and why the best member is not the best stack

The MLP's architecture had never been tuned. Each variant below is one seed, scored
alone across all nine folds:

| variant | POSCON | TARGET | LOSO |
|---|---|---|---|
| 1024-512, dropout 0.3 (the original) | 0.614 | 0.107 | 0.2806 |
| 2048-1024 | 0.607 | 0.100 | 0.2743 |
| 1024-512-256 | 0.604 | 0.106 | 0.2769 |
| + Gaussian input noise 0.1 | 0.614 | 0.106 | 0.2805 |
| + Gaussian input noise 0.2 | 0.613 | 0.107 | 0.2801 |
| + mixup 0.2 | 0.614 | 0.105 | 0.2798 |
| dropout 0.5 | 0.618 | 0.113 | 0.2853 |
| dropout 0.6 | 0.618 | 0.117 | 0.2879 |
| **dropout 0.7** | 0.619 | 0.118 | **0.2887** |
| dropout 0.7, 30 epochs | 0.619 | 0.119 | 0.2890 |
| dropout 0.8 | 0.619 | 0.102 | 0.2798 |
| dropout 0.85 | 0.613 | 0.088 | 0.2703 |

It was under-regularised, not under-sized. Wider and deeper are both worse, input
noise and mixup do nothing, and dropout climbs to a clear peak at 0.7 then falls off
hard. One MLP at dropout 0.7 (0.2887) matches the whole three-member stack built
before the sweep.

**But the tuned member makes a worse stack.** Seven seeds of the dropout-0.7 MLP on
both matrices, with LDA and boosting, score 0.3055 -- below the 0.3078 of the same
stack built from the *untuned* dropout-0.3 MLP. Adding the dropout-0.3 member back
alongside recovers 0.3074. Two dropout levels are more diverse than seven seeds of
one, and in a blend diversity is worth more than the members' own accuracy. Both
levels are kept.

#### The stack so far

Weights chosen per fold on the other eight folds throughout:

| | POSCON | TARGET | LOSO test mix |
|---|---|---|---|
| LDA only (the previous best in this file) | 0.614 | 0.084 | 0.2679 |
| boosting only (LDA still on the target route) | - | - | 0.2665 |
| LDA + boosting on the control route | 0.635 | 0.084 | 0.2756 |
| MLP only, one seed | 0.614 | 0.107 | 0.2806 |
| MLP only, three seeds averaged | 0.617 | 0.118 | 0.2876 |
| LDA + MLP, one seed | 0.625 | 0.110 | 0.2862 |
| LDA + MLP, three seeds | 0.626 | 0.115 | 0.2898 |
| LDA + boosting + MLP, three seeds | 0.639 | 0.118 | 0.2957 |
| the same plus the molecule-conditioned head | 0.641 | 0.117 | 0.2961 |
| MLP on the other matrix, alone | 0.619 | 0.069 | 0.2618 |
| + the MLP on the other matrix (four members) | 0.661 | 0.120 | 0.3049 |
| the same plus unwhitened LDA (five members) | 0.649 | 0.120 | 0.3003 |
| **four members, seven seeds of each MLP** | **0.666** | **0.122** | **0.3078** |
| rank-1 entry, same protocol | 0.698 | 0.129 | 0.323 |

**0.2679 -> 0.3078, +0.040.** Five things are worth stating separately.

The MLP alone, one seed, beats everything the project had before it, including the
LDA-plus-boosting blend. TARGET goes from 0.084 to 0.107 on nothing but swapping the
classifier.

The schedule matters more than the architecture: the same MLP scores a target-route
mean of 0.110 at 80 epochs, 0.114 at 15 and 0.102 at 30 (the 80-epoch runs all
stopped on the inner validation source between epoch 4 and 12, so their one-cycle
schedule never decayed). 15 epochs is used throughout.

**Seed averaging cannot be an artefact**, because equal weights over seed replicas
need no selection at all -- the one kind of ensembling with nothing to overfit. In
`src/blend.py` a member written `a+b+c` is their equal average and occupies one grid
point rather than three. It keeps paying well past the usual two or three:

| seeds of the MLP member | three-member stack | four-member stack |
|---|---|---|
| 1 | 0.2888 | 0.2958 |
| 3 | 0.2957 | 0.3049 |
| 4 | 0.2962 | - |
| 5 | 0.2977 | 0.3058 |
| 7 | 0.2989 | 0.3066 |
| 7, and seven on the second MLP member too | - | **0.3078** |

Monotone in both columns, +0.012 on the four-member stack from one seed to seven,
and the second MLP member's own seeds are worth another 0.0012. Each MLP fit takes
three to ten seconds, so fourteen of them cost about two minutes.

It does saturate, and on the 438-feature set it saturates by seven: the six-member
stack scores 0.3252 at seven seeds, 0.3246 at nine and 0.3248 at twelve. Seven is
what the submission uses.

The molecule-conditioned head adds 0.0004, which is noise. Its own run is a third
independent null for the molecular side (below).

The best control-route member is the MLP on the *whitened* features, which is the
worst target-route member. On target plates it scores 0.069 against 0.120 for the
blend, so the whitening really does carry signal and the MLP's advantage over LDA
is that it copes with the per-group variation rather than that it ignores it. On
control plates the ordering flips for the two sources that have no target plates --
source 15 goes 0.242 to 0.354 -- and because the two routes are searched
independently, the same cached model can be weighted 0 on one route and heavily on
the other. Adding it is worth +0.009, the second largest single step here.

More members then stop helping: a fifth (unwhitened LDA) drops it to 0.3003.

Nested selection is free on this stack: 0.3078 either way, to four decimals. Unlike
the two-preprocessing blend, these weights transfer across sources. Subtracting the
0.041 by which LOSO overstated the leaderboard for the rank-1 entry, the stack
projects to roughly **0.267 on the leaderboard**, against 0.227 before -- level with
the rank-2 entry, and 0.015 of LOSO behind rank 1 (0.323, POSCON 0.698, TARGET
0.129). The remaining gap is now almost entirely POSCON: 0.666 against their 0.698
is worth 0.012 test mix, and TARGET 0.122 against 0.129 is worth 0.004.

#### Boosting on the control route: the one ensemble that transfers

Histogram gradient boosting on the centred features, averaged 50/50 with the LDA
probabilities on the control route only -- 301 classes would cost 301 trees per
boosting round, which is why the rank-1 entry also restricts it to the controls.
Per held-out source, control-route accuracy:

| held out | LDA | boosting | 50/50 |
|---|---|---|---|
| source_1 | 0.349 | 0.435 | |
| source_10 | 0.651 | 0.616 | |
| source_11 | 0.506 | 0.470 | |
| source_15 | 0.292 | 0.315 | |
| source_2 | 0.507 | 0.476 | |
| source_3 | 0.431 | 0.439 | |
| source_5 | 0.586 | 0.558 | |
| source_7 | 0.173 | 0.173 | |
| source_8 | 0.558 | 0.543 | |
| mean | 0.450 | 0.447 | |

The two are equally accurate on average and disagree about where, which is the
only situation in which averaging pays. It does:

| | control share | LOSO test mix |
|---|---|---|
| LDA alone | 0.2203 | 0.2679 |
| boosting alone (LDA still on the target route) | 0.2189 | 0.2665 |
| 50/50, no tuning at all | 0.2279 | **0.2755** |
| best grid point on the reported folds | 0.2287 | 0.2763 |
| weights chosen per fold on the other eight | 0.2279 | 0.2756 |

**+0.0076 for free.** Nested selection picks exactly 50/50 for all nine folds, so
the fixed weight and the fitted weight agree -- the opposite of what happened when
the two ensemble members were the same classifier on two preprocessings. It also
reproduces the rank-1 entry's own measurement of its boosting step (+0.007) to the
third decimal, which is some evidence that both are measuring something real.

#### Why whitening helps on average and destroys some groups

The per-group whitening that lifts TARGET by 0.014 overall also collapses two
groups completely: source 8 scores 0.004 on its target plates whitened against
0.093 unwhitened, and source 3 scores 0.082 on its control images against 0.431.
Three explanations were tested and two are wrong.

Not singularity. Every (source, layout) group has 3 to 66 exactly constant features
-- 66 in source 15, which has no RNA channel -- so every group covariance is
singular and its condition number is about 1e34. Clamping the whitening eigenvalues
at a fraction of the group mean does nothing, because `shrink` already floors them
at `shrink * mean`: at floors of 0.01, 0.03 and 0.1 the LOSO test mix goes 0.2679,
0.2679, 0.2677. `--eig-floor` is kept in `src/loso.py` only to record that.

Not blow-up. The whitened features are well behaved in every group: rms 0.56 to
0.67 and 99.9th percentile 4.6 to 5.9 throughout, with no group an outlier.

What actually happens is that whitening divides by the *total* within-group
covariance, and that total contains the between-compound variance, which is the
signal. A group whose compounds separate well has its separation scaled away. No
label-free covariance estimate avoids this, which is why the fix had to be an
ensemble -- and the ensemble does not transfer either.

#### Compartment features: +0.015, and the rank-1 normalisation order is worth nothing

Reading the rank-1 entry's feature list against `src/features.py` line by line, the
one structural difference was compartments. They measure intensity inside cells,
nuclei, cytoplasm **and rings around the nuclei**; this project had only
inside-versus-outside the nuclear mask. That is the thing Cell Painting is for -- a
compound shows up as a stain redistributing between compartments, and whole-image
moments cannot see redistribution at all.

`src/features.py` gained 115 features, bringing it to 438. The cell body is Otsu on
the sum of the four non-DNA channels, cytoplasm is cell minus nuclei, and the ring
is a 4-pixel dilation of the nuclei outside them. For each of the four compartments
and each of the five channels: mean, median, 90th percentile, and **the share of
that channel's whole integrated intensity that falls inside the compartment**,
which is a redistribution measure rather than another brightness measure. Plus
cell-mask morphology, nuclei nearest-neighbour spacing, and per-channel punctate
spot counts from a difference-of-Gaussians map. It costs nothing per tile -- GLCM
and LBP already dominate -- so re-extraction was the same 79 minutes.

The same run also stored the four tiles separately, which makes the rank-1
normalisation order testable: they z-score each tile within its plate and only then
average, so the plate median and MAD are estimated on four times the rows and a
tile with an artefact is clipped before it can move the image's profile. This
project averages first. Shrinkage LDA, same split preprocessing, same routing:

| | average, then normalise | normalise each tile, then average |
|---|---|---|
| **323 features** | 0.2681 | 0.2665 |
| **438 features** | **0.2830** | 0.2828 |

Two clean readings. The compartment block is worth **+0.015** on plain LDA -- POSCON
0.614 to 0.636, TARGET 0.084 to 0.096 -- the second largest feature-side gain in the
project after the move to 500px itself. And the per-tile normalisation order is
worth nothing at all: -0.002 at 323 features, -0.000 at 438. That is the third piece
of the rank-1 recipe measured here to not transfer, after global whitening and the
two-preprocessing blend. The simpler order is kept.

(The 323-feature arm reproduces the earlier 0.2679 at 0.2681; the 0.0002 is float32
rounding, since the refactor casts each tile's vector before averaging.)

#### The stack on the 438 features

Everything above was measured on the 323-feature set. Rebuilt on the 438-feature
set, same routing, same per-route preprocessing, weights nested throughout:

| members | POSCON | TARGET | LOSO test mix |
|---|---|---|---|
| LDA | 0.636 | 0.097 | 0.2835 |
| MLP d0.7, seven seeds | 0.644 | 0.135 | 0.3069 |
| + LDA | 0.650 | 0.135 | 0.3092 |
| + boosting | 0.666 | 0.135 | 0.3151 |
| + the MLP on the other matrix | 0.685 | 0.134 | 0.3213 |
| + unwhitened LDA (no change) | 0.685 | 0.134 | 0.3213 |
| LDA, boosting, both MLP d0.3 members | 0.687 | 0.138 | 0.3244 |
| **LDA, boosting, both members at both dropout levels** | **0.687** | **0.140** | **0.3252** |
| rank-1 entry, same protocol | 0.698 | 0.129 | 0.323 |

Six members: shrinkage LDA, histogram boosting on the control route, and the MLP at
dropout 0.3 and 0.7 on each of the two matrices, seven seeds each -- 28 MLP fits,
about four minutes of GPU in total.

**LOSO 0.3252**, which is level with the rank-1 entry's 0.323 and ahead of it on
TARGET (0.140 against 0.129) while behind on POSCON (0.687 against 0.698).
Subtracting the 0.041 by which LOSO overstated the leaderboard for them, it projects
to roughly **0.284**.

#### How much of 0.3252 is selection, measured rather than argued

Nested weight selection protects the blend *weights* and nothing else. The dropout
levels, the epoch budget and the member set were all picked by reading LOSO numbers
off these same nine folds. Rather than wave at that, here is the ladder, each rung
removing one thing that was chosen on the evaluation folds:

| | POSCON | TARGET | LOSO |
|---|---|---|---|
| every member, equal weights -- no selection of any kind | 0.683 | 0.119 | **0.3125** |
| the four MLP members only, equal weights | 0.678 | 0.131 | 0.3171 |
| the selected members, equal weights -- member set chosen, weights not | 0.687 | 0.138 | **0.3244** |
| weights chosen per fold on the other eight (nested) | 0.687 | 0.140 | 0.3252 |
| weights fitted on all nine folds | 0.687 | 0.140 | 0.3255 |

So the member set is worth 0.012 and the weights are worth 0.001. The weight search
is nearly free because the winning weights are almost uniform anyway -- 0.25 each on
the control route, (0.25, 0.25, 0.50) on the target route -- and the member set is
where the selection actually sits.

**The configuration to submit is the third row**: equal weights, member set chosen.
Its honest range on the leaderboard is 0.272 (if the member selection does not
transfer at all) to 0.283 (if it transfers fully), against the current top entry's
0.282. The rank-1 entry's own README makes the same admission about itself --
features, pooling, whitening, classifiers and the 250-image rule all chosen on the
public sources including source 2 -- so neither number is a held-out measurement and
the leaderboard is the only thing that will settle it.

The selected members, and what each route wants:

| route | members, equal weights | input |
|---|---|---|
| control (8 classes) | shrinkage LDA | per-plate centred |
| | histogram boosting | per-plate centred |
| | MLP dropout 0.7, 7 seeds | regularised robust z + whitening |
| | MLP dropout 0.3, 7 seeds | regularised robust z + whitening |
| target (301 classes) | MLP dropout 0.7, 7 seeds | regularised robust z + whitening |
| | MLP dropout 0.7, 7 seeds | per-plate centred |
| | MLP dropout 0.3, 7 seeds | regularised robust z + whitening |

Note what the search found on its own: on the control route the two tree/linear
members want the centred features and both MLPs want the whitened ones, and no LDA
or boosting survives on the target route at all. The per-route split preprocessing
that was hand-reasoned earlier turns out to be per-route *and* per-member.

#### A content-based plate router, for the plate sizes nobody has seen

Routing is worth +0.039 LOSO at 500px and rests entirely on one number: plates with
fewer than 250 images are compound plates. That holds in the public data because
public compound plates have at most 202 images and public target plates at least
314, so nothing falls in between. The private sources' plate sizes have never been
seen, and this is the rank-1 entry's own first listed weakness. A compound plate
sent to the 301-class model loses nearly everything.

`src/router.py` adds their second, content-based check. Run the 301-class model on
a large plate and ask it, by EM on its own posteriors and with no labels, what
share of the plate is positive controls:

    a = P(control classes) / prior,  b = P(rest) / (1 - prior)
    share <- mean over images of  share*a / (share*a + (1-share)*b)

A target plate should come out near 8/301 = 0.027 and a compound plate near 0.8.
`src/router_test.py` measures it on the 76 real public target plates and on 141
simulated large control plates, each ten public compound plates pooled into one:

| | estimated control share | sent to the 8-class model |
|---|---|---|
| real target plates (n=76) | min 0.000, median 0.039, **max 0.077** | 0 |
| simulated control plates (n=141) | min 0.000, median 0.261, max 0.563 | 103 at >0.2, 111 at >0.15 |

So the threshold can sit at 0.15 rather than 0.2: double the margin against the
error that actually costs something, and 79% of simulated plates caught instead of
73%.

**The first version of this test said 15 of 141, and the estimator looked
worthless.** It whitened each pooled plate in its source's *control*-layout group,
but a plate the router sends to the 301-class model is also whitened with that
source's target-layout group, which is the input the model was fitted for. One
wrong group made a working check look broken -- the same class of mistake as
comparing a source-2 number to a leaderboard number, and just as invisible until
the two numbers are put side by side.

The 38 misses are not spread out. They are all of source 1 (0 of 5), all of source
15 (0 of 14) and all of source 7 (0 of 11) -- the three sources where the control
model is weakest anyway (route accuracy 0.39, 0.24 and 0.18 against 0.50 to 0.64
elsewhere), and the two that have no target plates at all, so a pooled plate there
is whitened against nothing but itself. The estimator fails where the model has no
idea what it is looking at, which is the honest limit of a posterior-based check.

### The CNN on 250px native tiles

The 119 GB 500px image array sits on a 4 TB spinning disk that does 215 MB/s
sequentially and a few hundred seeks a second, so a CNN cannot read it in random
order at all. `src/make_tiles250.py` caches **one deterministic native-resolution
250x250 quadrant per image**: 29.8 GB, which fits in the 94 GB of RAM, so after a
single 13-minute sequential pass every epoch is served from page cache and training
runs at 550 to 720 images a second. Native pixels rather than a 2x2 pooling of the
full field, because the 500px gain came from resolving nuclei and the rank-1 entry
tiles rather than downsamples for the same reason.

`src/stack_cnn.py` trains a 5-channel ResNet18 per route per held-out source, with
source-homogeneous batches, dihedral and photometric augmentation, and per-plate
AdaBN at prediction time. Budget fixed in advance from the 200px runs (10 epochs on
the control route, 16 on the target route), so no held-out source influences it.
Sixteen route-folds, about two and a half hours.

| held out | CNN control | best feature member | CNN target | feature blend target |
|---|---|---|---|---|
| source_1 | **0.441** | 0.435 | - | - |
| source_10 | 0.622 | 0.651 | 0.032 | 0.129 |
| source_11 | 0.508 | 0.506 | 0.047 | 0.115 |
| source_15 | **0.458** | 0.354 | - | - |
| source_2 | 0.448 | 0.507 | 0.039 | 0.193 |
| source_3 | 0.407 | 0.437 | 0.029 | 0.121 |
| source_5 | 0.551 | 0.590 | 0.034 | 0.121 |
| source_7 | 0.161 | 0.189 | 0.040 | 0.140 |
| source_8 | 0.515 | 0.559 | 0.045 | 0.146 |
| mean | 0.457 | - | 0.038 | - |

Alone it scores LOSO 0.2417 (POSCON 0.615, TARGET 0.035). The target route is simply
beyond it -- 301 classes with about 70 images each is not enough to train a ResNet18
from scratch, and it loses to the feature blend by a factor of four there.

**But it wins on exactly the two sources the feature path is worst at.** Source 1 and
source 15 have no target plates and the lowest control accuracy of the nine, and
source 15 has no RNA channel at all; on source 15 the CNN scores 0.458 against 0.354
for the best feature member. That is what an ensemble member is for.

| | POSCON | TARGET | LOSO |
|---|---|---|---|
| six feature members, equal weights | 0.687 | 0.138 | 0.3244 |
| + CNN on the control route, one quadrant | 0.704 | 0.138 | 0.3304 |
| + CNN on the control route, four quadrants | **0.708** | 0.138 | **0.3317** |
| + CNN on both routes | 0.704 | 0.139 | 0.3309 |
| the same, weights searched per fold (nested) | 0.694 | 0.141 | 0.3286 |
| rank-1 entry | 0.698 | 0.129 | 0.323 |

The CNN is worth **+0.007** at equal weights, and it takes POSCON to 0.708, past the
rank-1 entry's 0.698, while TARGET was already ahead. Note that the nested weight
search *loses* to equal weights here (0.3286 against 0.3304): with seven members and
nine folds it has started overfitting its own selection, which is the same lesson as
every other selection result in this file. Equal weights it is.

Adding the CNN on the target route as well is worth 0.0005, which is noise, so it
goes on the control route only -- one fewer thing to be wrong about.

### Four quadrants at inference, and why a +0.07 member gain is worth +0.001

The tile cache holds one native 250px quadrant per image -- that is what made the CNN
affordable at all -- so every LOSO number above was measured reading that one
quadrant. The container does not have the cache. It has the full 500px field, so it
crops all four native quadrants and averages the logits, which is free: the four
crops are one batch, and BatchNorm is adapted on one quadrant per plate because
adapting on all four is worth +0.0019 for four times the passes.

This is a real gain on the member. On held-out source 2 the CNN goes 0.4480 -> 0.4923
-> 0.5167 for one, two and four quadrants, and the two things that could have
confounded it are both flat: cropping quadrant 0 from the field instead of reading it
from the cache scores 0.4487 against 0.4480, and recomputing the per-plate pixel
statistics from the 500px field rather than the stored 250px ones moves nothing,
despite the statistics themselves differing by up to 21 and 58 counts.

Because the submitted configuration had no LOSO number of its own, `src/stack_cnn4.py`
refits all nine control folds and re-predicts with four quadrants. The refits
reproduce the originals where they overlap (source_1 0.4391 vs 0.4407, source_2
0.4492 vs 0.4476), so the comparison is clean, and the gain is on every fold:
+0.025 (source_7) to +0.106 (source_11), median +0.063.

| | POSCON | TARGET | LOSO test mix |
|---|---|---|---|
| one quadrant | 0.7040 | 0.1379 | 0.3304 |
| four quadrants | 0.7076 | 0.1379 | **0.3317** |

**+0.0013**, from a member gain of +0.063. The arithmetic is worth internalising,
because it is the same arithmetic that holds for every remaining idea in this file:
the CNN is one of five equally weighted members, so a member gain is divided by five;
it sits on the control route, which is 36% of the test mix; and POSCON was already at
0.70, so the ensemble was mostly getting these images right without it. 0.063 / 5 x
0.36 = 0.0045 is the naive estimate, and the measured 0.0013 is smaller still,
because the images the extra quadrants fix are largely ones the other four members
already had. Nothing on the control route can be worth much from here. The 55% of the
mix sitting on TARGET at 0.138 is where the headroom is.

### How small can this get: a half-megabyte linear surrogate reaches 0.2996

The submitted bundle is 188 MB and 97% of that is weights that barely matter per
byte: five MLP groups at 27-32 MB each (seven seeds apiece) and a 45 MB ResNet18.
The rank-1 entry is 6.9 MB. A linear model over the same 438 features is
438 x 301 + 438 x 8 weights, so the interesting question is how much of the stack
survives being flattened into half a megabyte. `src/linear_probe.py`.

| config | params | fp32 | LOSO test mix | POSCON | TARGET | projected LB |
|---|---|---|---|---|---|---|
| LDA, as cached | - | 3.1 MB stored | 0.2835 | 0.6362 | 0.0972 | 0.241 |
| linear softmax, hard labels (`lin`) | 137k | 0.55 MB | 0.2916 | 0.6324 | 0.1144 | - |
| distilled from one MLP (`linkd`) | 137k | 0.55 MB | 0.2918 | 0.6223 | 0.1214 | - |
| **distilled from four (`linkd4`)** | **137k** | **0.55 MB** | **0.2996** | 0.6373 | 0.1257 | **0.249** |
| three linear members | 409k | 1.63 MB | **0.3021** | 0.6370 | 0.1306 | 0.251 |
| LDA + HGB + linear | - | ~10 MB | 0.2935 | 0.6622 | 0.0983 | - |
| the submitted stack | ~48M | 188.49 MB | 0.3317 | 0.7076 | 0.1379 | 0.276 |

**A single linear model gets to 0.2996, which is 90% of the stack at 0.3% of the
size.** It also beats the LDA + histogram-boosting combination at 0.2935, so on this
feature set the best sub-megabyte model is better than the best few-megabyte one, and
the trees buy POSCON (0.6622) at the cost of TARGET (0.0983).

Three things are worth separating out.

**Replacing LDA with a plain linear softmax is worth +0.008 on its own**, nearly all
of it on TARGET (0.0972 -> 0.1144). LDA's shrunk shared covariance is the wrong prior
for 301 classes with 76 rows each; a discriminatively fitted linear map with weight
decay is simply better, and weight decay is not what carries it -- sweeping it over
four orders of magnitude moves the held-out folds by under 0.005 until 10, where
everything collapses.

**Distillation adds another +0.008, but only from an ensemble of teachers.** One
teacher is worth +0.0002 overall (it trades POSCON for TARGET); four -- dropout 0.3
and 0.7, each on both the whitened and the centred matrix -- is worth +0.008. A
teacher may read features the student cannot, which is the whole point: the student is
the thing that has to stay small.

The leave-one-source-out boundary is the subtle part of distilling here. A student
needs teacher soft labels on its *training* rows, and the cached members hold only
held-out predictions, so the teachers are refit per fold and asked for their
predictions on the rows they were just fitted on. Those labels are in-sample and
therefore overconfident, which costs some of the usual benefit. Reaching for another
fold's cached predictions would have been cheaper and would have leaked: the model
that predicts source o was trained on every other source, the held-out one included.

**Seed averaging, which bought +0.012 on the MLPs, buys +0.001 here** (0.2996 ->
0.3007 over three seeds). A linear softmax under weight decay has essentially one
solution, so the seeds agree and there is nothing to average. The three-member gain
at 0.3021 comes from members with *different objectives* -- hard labels, one teacher,
four teachers -- not from replicas.

**What a tiny entry would actually look like.** 0.27 MB in fp16, and no torch at
inference at all: a standardise, a matmul and a softmax in numpy. That drops the image
from 1.6 GB back to ~710 MB, removes the CNN's five passes over the 500px fields, and
brings runtime down to roughly feature extraction alone -- about 40 minutes instead of
65-100, which also retires the unpublished-time-limit risk. The cost is 0.027 of
projected leaderboard score: 0.249 against 0.276, which is about rank 4 rather than
contending for rank 1.

### A tabular foundation model on the target route is a null result

TabICL (2.2.0, BSD-3, Inria Soda) is an in-context tabular model: the training rows
are the context at prediction time. On paper the target route is its ideal case --
301 classes with a median of 76 training rows each, 438 numeric columns, no semantics
to exploit -- and that is the regime where tabular foundation models beat gradient
boosting and MLPs on published benchmarks.

The question worth asking is not whether it beats one MLP. A fourth member gaining
+0.02 over three equal members, weighted by TARGET's 0.549 share of the mix and then
discounted by its ~0.57 transfer ratio, is +0.002 on the board -- below the counting
noise. So the bar was the **blend**: TabICL had to beat the equal-weight average of
m7 + m7a + m3, seven seeds each, on the same held-out source and the same rows.
`src/probe_tabicl.py` builds the fold with `stack.load_all` and reads the baseline out
of `data/stack/*.npz` rather than retyping it.

| held out | blend of 3 | TabICL alone | blend of 4 | delta |
|---|---|---|---|---|
| source_2 (easiest) | 0.2010 | 0.1633 | 0.2032 | +0.0022 |
| source_7 (median) | 0.1437 | 0.1170 | 0.1446 | +0.0009 |
| source_11 (hardest) | 0.1208 | 0.0926 | 0.1234 | +0.0027 |
| **mean** | **0.1552** | 0.1243 | 0.1571 | **+0.0019** |

It loses to the blend on all three folds by 0.027 to 0.038, and loses to the best
*single* member too. As a fourth member it adds +0.0019 on the TARGET subset, which is
**+0.0011 on the LOSO test mix and +0.0006 projected on the leaderboard** -- four
images on a 2,240-row fold. Not shipped.

Three things rule out the obvious objections:

- **Not the feature count.** TabICL was pretrained on <=100 columns and ours is 438,
  so PCA first looks like the fix. It is the opposite: 438 scores 0.1170, PCA-100
  0.0982, PCA-50 0.0866. More columns is strictly better, so the width is not binding.
- **Not the ensemble size.** `n_estimators` 1 / 8 / 32 gives 0.0848 / 0.1170 / 0.1286,
  clearly flattening and still short of 0.1437 at 32. The 32-member run wanted 42 GB
  of CPU memory and 361 s on a GPU for 2,240 rows.
- **Not decorrelation.** The CNN earned its place on the control route by being right
  where the feature path was structurally blind -- source 15 has no RNA channel at
  all. TabICL is right on a flat 2.9-3.5% of the blend's errors on all three folds,
  which is what an undifferentiated model looks like.

**Why the regime argument fails here.** Benchmarks that favour tabular foundation
models measure i.i.d. generalisation. Our metric is a source shift, and everything
that has moved it in this project changed what the features *see* -- resolution
(+0.070), compartment segmentation (+0.015) -- or how they are normalised per plate.
TabICL is another head on the same 438 columns, and the shift has already been
handled before any head reads them. A head swap was worth something exactly once, when
the MLP replaced LDA on 301 classes, and that was a capacity argument, not a
foundation-model one.

**And it could not ship anyway.** Runtime has no network, so the checkpoint would need
baking in at build time -- legal, since the build does have network. But the context
*is* the model: 22k rows x 438 columns of attention per prediction batch, 98 s on an
RTX 3070 Ti for 2,240 rows at `n_estimators=8`. For 46,150 test images on an unknown
CPU, against an entry already at 65-100 minutes with no published time limit, that is
not a trade worth making for +0.0006.

### The submission, and what verifying it caught

`submission/submission.py` plus `src/infer.py` are the inference path;
`src/train_final.py` fits the feature members on all nine public sources and, with
`--cnn`, embeds the ResNet18's weights beside them, writing one 188 MB bundle. The Dockerfile copies the *same* `src/` modules the
leave-one-source-out numbers were measured with -- `features.py`, `loso.py`,
`router.py`, `stack.py` -- rather than a reimplementation of them, because the two
bugs below were both reimplementation drift and neither had a local symptom.

**No torch at inference.** The 35 MLPs are exported as numpy arrays: weights,
BatchNorm statistics folded into a scale and a shift, and the standardiser.
`stack.mlp_forward` runs them. The image needs numpy, scipy, scikit-image,
scikit-learn, pandas and joblib, and no GPU.

Two tests, in `src/verify_submission.py`.

**A. Feature extraction** must reproduce `data/feat_c438_avg.npz`, the file every
number here was computed from. Max relative error over 24 images and 438 columns:
1.5e-7, with zero columns differing by more than 1e-4.

**B. The whole path.** Fit the bundle *without* source 2, hand `infer.predict`
source 2's features and its (source, plate) ids and nothing else, and compare
against what `src/stack.py` measured for the held-out source 2 fold:

| | POSCON | TARGET | test mix on source 2 |
|---|---|---|---|
| measured by the research harness | 0.7996 | 0.1926 | 0.3950 |
| produced by the submission path | 0.7996 | 0.1926 | 0.3950 |

Identical to four decimals, on 13,335 images of a source the models never saw, in
10 seconds of prediction.

**C. In the container.** `docker build -f submission/Dockerfile -t jumpcp-submission .`
gives a 710 MB image on `python:3.11-slim`, and the `Submission` class runs inside
it on 554 real 500px images spanning one target plate and three compound plates, so
both routes are exercised through the real interface:

```
554 images (500, 500, 5), 4 plates
adapt 28s (19.4 img/s), predict 3.9s
```

At 19.4 images a second that is about **40 minutes of feature extraction and 6
minutes of prediction for the 46,150 test images**, comfortably inside a normal
budget, on CPU, with no GPU anywhere in the submission.

#### Both bugs the verification caught

**The GELU.** The numpy MLP forward used the tanh approximation; `nn.GELU()`
defaults to the exact erf form. The round-trip check -- a few training rows passed
through as a probe set so each fit returns torch's own probabilities for them --
failed at 3.4e-4 in output probability. With `erf` it passes at 2e-7. A 3.4e-4
drift per layer would have cost accuracy on the leaderboard with nothing locally
to point at it.

**The router threshold was calibrated for the wrong model.** `src/router_test.py`
measures the EM control-share check against a single shrinkage LDA and concludes
that 0.15 is right, with real target plates estimating at most 0.077. The
submission does not use a single LDA, it uses the three-member target blend, whose
posteriors are much better calibrated -- and the EM reads posteriors. Measured
out-of-sample on all 76 public target plates under the blend:

| | control-share estimate |
|---|---|
| 76 real public target plates | 0.000 to **0.205**, 99th percentile 0.132 |
| 20 pooled compound plates (source 2) | **0.736** to 0.920 |

So under the blend the gap is wide and the threshold belongs at 0.45, not 0.15. At
0.15 the recheck moved one real source-2 target plate to the 8-class model and cost
that source 0.011 test mix: a guard against an error that does not occur in the
public data, doing net harm instead. The threshold lives in `src/infer.py` with
that measurement next to it, and `src/router.py` keeps the LDA-calibrated value
with a note that it is not the submitted one.

The general lesson, which this project has now paid for three times: a number
measured with one model does not carry over to another model, and the only way to
know is to put the two numbers side by side.

### Where the remaining headroom is

Current best: **LOSO test mix 0.3317**, POSCON 0.708, TARGET 0.138, from 438
compartment-resolved features on 500px tiles with per-route preprocessing, routing,
and an equal-weight blend of shrinkage LDA, histogram boosting, four MLP members at
two dropout levels on two matrices (seven seeds each) and a 250px ResNet18 on the
control route. Projecting that onto the leaderboard is not a matter of subtracting a
constant -- see PREREGISTRATION.md, which reads rank 1's own LOSO-to-leaderboard
shift per subset and lands on **0.276**, a tie with the current top entry's 0.282
rather than a win.

The arc of this session, for the record: 0.2679 (500px LDA) -> 0.2755 (boosting)
-> 0.2806 (MLP) -> 0.3078 (seeds and a second matrix) -> 0.3244 (compartment
features) -> 0.3304 (CNN) -> 0.3317 (four-quadrant CNN inference).

What is left, in order of expected value:

1. **The image trunk, not the molecular side.** The 100k-compound pretraining has
   been done and measured: the encoder learns structure-to-phenotype at 78x
   enrichment and transfers nothing (section above). What is left on the image side
   is a trunk pretrained on far more images than the challenge's 95k — the 212 GB
   webdataset shards, as a 115k-way auxiliary task or self-supervision.
2. **REST is untouched at 0.002**, against a published best of 0.007. It is only 9% of
   the test set, so it is worth about +0.0005 — genuinely not worth optimising, but
   worth knowing it is the floor rather than a bug.
3. **A REST-plate-aware variant of the specialist trick.** The same logic that worked
   for target plates — restrict the label space, drop the dominating subset — has not
   been tried for the 1,934-compound off-target space, where POSCON is 68% of the
   images.
4. **The CNN is single-seed.** Seven seeds of the MLP were worth +0.012; the CNN has
   one, and each seed costs two and a half hours rather than ten seconds. Two or
   three seeds of the control-route CNN is the largest remaining free gain.
5. ~~**Multi-tile inference for the CNN.**~~ Done, and measured: +0.063 on the member
   and +0.0013 on the stack. The section above has the dilution arithmetic, which is
   the reason items 1 and 3 are above items 4 and 5 in this list.
6. **POSCON is no longer the deficit.** At 0.708 it is past the rank-1 entry's 0.698.
   TARGET at 0.138 against their 0.129 is also ahead. There is no obvious remaining
   asymmetry to exploit, which is itself worth knowing.
7. ~~**A tabular foundation model on the 438 features.**~~ Closed: TabICL loses to the
   target route's three-MLP blend on all three folds tried and is worth +0.0006
   projected as a fourth member. The section above has the numbers and why the usual
   escape hatches (PCA to the pretraining width, more estimators) make it worse rather
   than better. The remaining headroom is in what the features see, not in the head
   that reads them.

## Validation protocol

Source 2 is treated as an unseen source. Its normaliser and sphering are fitted
**only on source-2 negative controls**, exactly as a submission would fit them on the
test sources' controls inside `adapt()`. No source-2 labels are used at any point.

Because the public and private splits have very different subset mixes, raw source-2
accuracy is not comparable to the leaderboard. Results therefore also report a
**test-mix proxy**, the subset accuracies reweighted to the private-test proportions
(0.36 / 0.55 / 0.09).

