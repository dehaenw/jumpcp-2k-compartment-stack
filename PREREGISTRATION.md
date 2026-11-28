# Preregistration — what we expect on the public leaderboard

**Written 28 November 2026, before any submission.** Nothing in this repository has
been published, and no prediction file has been uploaded to the challenge. The point
of writing this first is that the leaderboard can be probed only a few times before
it stops being a held-out set, so the one thing worth more than a good score is
knowing in advance which score would mean the method works.

Frozen at the time of writing:

| | |
|---|---|
| bundle | `models/final_bundle.joblib`, 146,293,856 bytes |
| sha256 | `8bf92f406f6d5c3f982c84ba18461579623f90c6568700136de42274ed1e9e83` |
| image | `jumpcp-submission:latest`, 710 MB, `python:3.11-slim`, CPU only, no torch |
| members | control: LDA + histogram boosting + MLP d0.7 + MLP d0.3 (7 seeds each) · target: MLP d0.7 on both matrices + MLP d0.3 (7 seeds each) |
| LOSO test mix | **0.3244** (POSCON 0.6874, TARGET 0.1379, REST 0.0000) |
| verification | `src/verify_submission.py` reproduces held-out source 2 to four decimals |

A second variant adds a 250px ResNet18 to the control route and is worth +0.0060
LOSO (0.3304). It is **not** in the frozen bundle; it needs torch in the container
and a final CNN fit. Both variants are predicted below, because which one we submit
is still open and a prediction made after that choice is worth nothing.

Reproduce every number here with `python src/calibrate_lb.py` and
`python src/per_source.py`.

## 1. The board we are shooting at

The live leaderboard, read 28 November 2026. The challenge metric is a weighted mean
of three subset accuracies, 36.17% POSCON, 54.93% TARGET, 8.90% REST.

| rank | entry | team | POSCON | TARGET | REST | **total** |
|---|---|---|---|---|---|---|
| 1 | Otsu-LDA-Boosting | Probstlab | 0.669 | 0.073 | 0.000 | **0.282** |
| 2 | CS-ARM-BN-Ens-TTA | Mohamednajdawi | **0.694** | 0.033 | 0.003 | 0.269 |
| 3 | CS-ARM-BN | JKU | 0.663 | 0.035 | 0.005 | 0.259 |
| 4 | ARM-BN | JKU | 0.662 | 0.034 | 0.003 | 0.258 |
| 5 | TENT | JKU | 0.649 | 0.012 | 0.001 | 0.241 |
| 6 | AdaBN | JKU | 0.641 | 0.013 | 0.001 | 0.239 |
| 7 | MAE-TTT | JKU | 0.578 | 0.016 | 0.002 | 0.218 |
| 8 | CORAL | JKU | 0.482 | 0.036 | 0.009 | 0.195 |
| 9 | ViT-Small | JKU | 0.470 | 0.016 | 0.002 | 0.179 |
| 10 | DANN | JKU | 0.462 | 0.001 | 0.000 | 0.168 |
| 11 | ResNet18 | JKU | 0.429 | 0.009 | 0.002 | 0.160 |
| 12 | Claude-Opus-5.5 | JKU | 0.000 | 0.001 | 0.000 | 0.001 |

Three things stand out, and all three matter for what we submit.

**Only one entry has solved anything on TARGET.** Rank 1 scores 0.073 where every
neural entry is at 0.001-0.036, which is at or barely above the 1/301 a target plate
gives for free. TARGET carries 54.93% of the metric, so the whole 0.023 gap between
rank 1 and rank 2 is that one subset. Our stack is the second method to get TARGET
off the floor, and it is the only other one not built on LDA.

**POSCON is nearly saturated at the top, and rank 2 holds the record, not rank 1.**
0.694 from three released checkpoints with flip TTA and per-plate BatchNorm, no
training at all. Ranks 1-6 sit in a 0.641-0.694 band. There is little left to win
here, which is worth knowing because POSCON is where our CNN helps.

**Everything above rank 8 adapts per plate or per source at test time.** That is not
cheating under the rules -- the test images are given unlabelled, in plates -- but it
means the leaderboard measures a particular thing: how well a method exploits the
unlabelled test plate it is handed. Our per-plate centring, per-(source, layout)
whitening and transductive routing are the same move. The `DOMAIN ADAPTATION` column
is self-declared and rank 1 answers "No" while whitening per source on test data; we
should answer **Yes**, and say which operations, rather than match their answer.

## 2. How this submission differs from the two entries above it

| | rank 1, Otsu-LDA-Boosting | rank 2, CS-ARM-BN-Ens-TTA | this stack |
|---|---|---|---|
| input | 4 x 250px tiles of the 500px field | 500px field | 4 x 250px tiles, plus one native 250px tile for the CNN |
| features | 308 hand-written per tile | learned, frozen checkpoints | **438** hand-written per tile |
| compartments | cell, nucleus, cytoplasm, perinuclear ring | — | same four, plus spot counts and nearest-neighbour spacing |
| normalisation | per-plate regularised robust z, then whiten per source | per-plate BatchNorm re-estimation | **per-route**: per-plate median centring for controls, regularised robust z + shrunk per-(source, layout) whitening for targets |
| classifier, controls | LDA + gradient boosting | ResNet18 x 3, flip TTA | LDA + histogram boosting + 2 MLPs x 7 seeds (+ ResNet18 in the other variant) |
| classifier, targets | LDA | the same ResNet18s | **MLPs**, 2 dropout levels x 7 seeds, on two preprocessings |
| routing | <250 images to 8 classes, else 301; recheck at 20% control share | none | same rule; **EM recheck at 45%**, recalibrated against the blend's own posteriors |
| ensembling | fixed | fixed | **equal weights**, chosen because a nested weight search scored worse |
| training | none from sources 4/6/9/13 | none at all | none from sources 4/6/9/13 |
| compute | CPU | GPU inference | CPU, no torch |

The substantive differences are three: 130 extra features, mostly compartment-resolved
intensity and spot statistics (+0.015 of test mix); an MLP rather than LDA on the
301-class route (+0.023); and splitting the normalisation by route instead of using
one pipeline for both (+0.007). Routing itself, worth +0.039 and the largest single
item in this pipeline, is theirs -- we adopted it from their repo and it is the one
part of their recipe that transferred to our features unchanged.

Three pieces of rank 1's recipe were measured here **not** to transfer and are
deliberately absent: whitening globally per source rather than per (source, layout),
normalising per tile before averaging rather than after, and blending two
preprocessings of the same classifier.

## 3. The calibration, and why it is worse news than we thought

Rank 1 is the only entry that publishes both its internal leave-one-source-out
numbers and a leaderboard score, so it is the only available measurement of the gap
between the two. Until today that gap was treated here as one number, -0.041. The
leaderboard publishes per-subset accuracies, so it can be read per subset instead:

| | rank 1 LOSO | rank 1 leaderboard | delta | ratio |
|---|---|---|---|---|
| POSCON | 0.698 | 0.669 | -0.029 | **0.958** |
| TARGET | 0.129 | 0.073 | -0.056 | **0.566** |
| REST | 0.000 | 0.000 | 0 | — |
| total | 0.323 | 0.282 | -0.041 | 0.873 |

Both columns reconstruct the published totals to four decimals, so this is a read,
not a fit. **The shift is almost entirely on TARGET: POSCON loses 4% of its accuracy
on four unseen sources, TARGET loses 43%.**

That is mechanically unsurprising. The control model has 8 classes with thousands of
images each and its decision boundary is a coarse, well-sampled thing. The target
model has 301 classes with about 70 images each; its boundary is fitted from so
little data per class that whatever part of it is source-specific is a large part.

And it is bad news for us specifically, because our margin over rank 1 is +0.006 on
POSCON, which survives the shift, and +0.009 on TARGET, which is the half that is
cut by 43%. A flat -0.041 credits us with keeping our TARGET advantage whole. The
per-subset read does not. For the frozen bundle:

| | LOSO | x rank-1 ratios | contribution |
|---|---|---|---|
| POSCON | 0.6874 | 0.6585 | 0.2382 |
| TARGET | 0.1379 | 0.0781 | 0.0429 |
| total | 0.3244 | | **0.2811** |

0.2811 against rank 1's 0.282. The honest central estimate under rank 1's own
measured shift is a **tie**, not the +0.008 the flat subtraction suggested. With the
CNN it is 0.2870.

Put as a break-even, with the CNN variant and rank 1's POSCON ratio: we need our
TARGET to retain a ratio of **0.503**, which is 0.89x as well as theirs retained.
Without the CNN we need 0.578, or 1.02x -- strictly better transfer than the entry
we are trying to beat. The CNN is the difference between needing to match them and
needing to beat them, which is a stronger argument for it than its +0.006 of LOSO.

## 4. What a pessimistic reading changes, and the one thing it does not

Two levers, both of which we have reason to pull.

**Our TARGET may transfer worse than theirs.** Their 301-class model is LDA; ours is
an ensemble of MLPs with 1.1M parameters each (438 -> 1024 -> 512 -> 301), fitted on
24,291 images. A model with
more capacity has more room to encode source-specific structure. The pessimistic
case below uses a TARGET ratio of 0.45 against their 0.566, and POSCON 0.93 against
their 0.958.

**The member set was chosen on the same nine folds the mean is read from.** The
measured selection ladder in NOTES.md puts that choice at 0.012 of LOSO: every
cached member at equal weight scores 0.3125, the selected set 0.3244. That is not
weight tuning, which is nested and protected, but it is still a choice made on the
evaluation folds, and the pessimistic case assumes none of it transfers.

**The one thing that is *not* a pessimistic worry: the MLP's advantage is not an
easy-source artifact.** Per-source TARGET accuracy, LDA against the submitted
3-member MLP blend on identical features and preprocessing:

| source | LDA | MLP blend | gain |
|---|---|---|---|
| source_2 | 0.1623 | 0.1926 | +0.030 |
| source_3 | 0.1027 | 0.1214 | +0.019 |
| source_5 | 0.0897 | 0.1213 | +0.032 |
| source_7 | 0.1294 | 0.1401 | +0.011 |
| source_8 | **0.0040** | 0.1456 | +0.142 |
| source_10 | 0.0988 | 0.1290 | +0.030 |
| source_11 | 0.0936 | 0.1153 | +0.022 |

Seven sources, seven wins, median +0.030, and the smallest gain is +0.011. If the
MLP were winning by memorising source-specific structure we would expect its margin
to shrink on the folds it finds hard; it does not. The same holds for the stack as a
whole: on the two sources rank 1 names, we are **+0.027 on source 11, its worst
fold** (0.279 against 0.252) and **-0.006 on source 2, its best** (0.396 against
0.402). Our advantage sits on the hard end of the public spread, which is the end the
private test is drawn from.

Note also that our LDA on the target route (0.0972) is *worse* than rank 1's (0.129),
almost entirely because of the source-8 collapse above, where shrunk whitening scales
away the between-compound variance. They whiten with 0.2 shrinkage and we use 0.05.
That was swept once, at 323 features with LDA alone, on the pooled mix, where 0.05
won (0.2679 against 0.2665). It has not been swept per route since, and the target
route is where the collapse happens. It is the best-identified unexploited lever and
it is cheap; it is not in this submission.

## 5. The predictions

Combining the two levers with the question of which four sources the private test
contains, each scenario weighted as in `SCENARIOS` in `src/calibrate_lb.py`, and
resampling four sources from our nine with replacement. Counting noise on 46,150
images is +-0.0032 at two sigma and is negligible next to source heterogeneity, which
contributes about +-0.04.

| | frozen bundle | + CNN on controls |
|---|---|---|
| LOSO test mix | 0.3244 | 0.3304 |
| flat -0.041, the old estimate | 0.283 | 0.289 |
| rank 1's per-subset ratios | 0.281 | 0.287 |
| **predicted median** | **0.270** | **0.275** |
| 50% interval | 0.255 - 0.284 | 0.262 - 0.289 |
| 80% interval | 0.242 - 0.297 | 0.250 - 0.300 |
| pessimistic ratios, selection kept | 0.266 | 0.272 |
| pessimistic ratios, selection lost | 0.255 | 0.261 |
| P(beat rank 1, 0.282) | 0.28 | **0.37** |
| P(beat rank 2, 0.269) | 0.51 | 0.62 |
| P(top 3, beat 0.259) | 0.69 | 0.79 |

So, committed in advance:

1. **Point prediction, the variant we submit: 0.275 if it includes the CNN, 0.270 if
   it does not.** 80% of the predictive mass is within 0.250-0.300.
2. **Rank 1 is roughly a one-in-three shot, not the likely outcome.** Top three is
   the likely outcome. If we want to be favourites rather than underdogs, the thing
   to fix is TARGET transfer, not the LOSO mean.
3. **Per subset, with the CNN: POSCON 0.65-0.69, TARGET 0.055-0.090, REST 0.000.**
   REST is predicted at exactly 0.000 because the stack never predicts a rare
   compound on a compound plate, exactly as rank 1 does not.
4. **POSCON will not set a record.** We predict below rank 2's 0.694 even in the good
   scenarios, because 0.704 x 0.958 is 0.674.
5. **Our TARGET will beat rank 1's 0.073.** This is the prediction the whole method
   rests on, and the one most worth being wrong about.

## 6. What each outcome means, decided now rather than afterwards

Read the per-subset columns, not the total.

- **Total >= 0.290.** Better than our median. The per-subset read of the shift was too
  harsh, the member selection transferred, and the remaining levers (CNN seeds,
  per-route shrinkage, multi-tile CNN inference) are worth chasing on the same plan.
- **Total 0.275-0.290, TARGET >= 0.085.** The good half of the central case. The MLP transferred and the
  method is sound. Next lever: TARGET, since each 0.01 there is 0.0055 of total.
- **Total 0.275-0.290, TARGET 0.073-0.085, POSCON >= 0.68.** Same score reached the
  other way: our TARGET edge largely evaporated and POSCON carried us. That would say
  the 301-class MLP is not the advance it looks like on public folds, and that the
  compartment features and routing are doing the work.
- **Total 0.259-0.275.** The pessimistic case happened. Before touching the model,
  check routing: count how many private plates fell in the 203-313 image band and how
  many the EM recheck moved. A routing failure and a generalisation failure look
  identical in the total and completely different in that count.
- **TARGET <= 0.055 with POSCON >= 0.66.** Not domain shift. That is the target route
  mostly not running -- misrouted plates, or whitening groups with too few images to
  estimate a covariance. Diagnosable from the plate-size histogram alone.
- **POSCON <= 0.60.** Something is wrong with feature extraction on the private
  images, not with the models. `src/verify_submission.py` only ever saw public
  images; blank channels, different bit depth or different focus would show here
  first. Check that the extracted feature matrix is finite and that its per-plate
  medians are in the range the public plates spanned.
- **Total <= 0.24.** A pipeline bug, not a modelling result. Nothing in the analysis
  above produces a number that low.

## 7. Risks this prediction does not model

Honest list of what is outside the arithmetic above.

- **Unseen plate sizes.** The 250-image routing rule comes from public plates, where
  compound plates have at most 202 images and target plates at least 314. Private
  plate sizes are unknown. This is rank 1's own first listed weakness and we inherit
  it; the EM recheck covers one direction (a large plate that is really controls) and
  not the other (a target plate under 250 images). A systematic misroute would cost
  far more than the 0.04 interval above.
- **The EM threshold of 0.45** was calibrated on 141 simulated pooled plates and 76
  real public target plates. It has never seen a real plate of an unseen geometry.
- **Blank channels.** Source 15 has no RNA channel and is handled by nothing special.
  If a private source has a blank or saturated channel, the whitening groups built
  for it are estimated on degenerate features.
- **Feature extraction at scale.** Verified on 24 images against the research matrix
  and on 554 in the container. 46,150 images on unseen intensity distributions can
  hit Otsu failures and segmentation edge cases that 578 did not.
- **The private subset sizes are known** (16,691 / 25,352 / 4,107) **but their split
  across the four sources is not**, so the source-resampling interval assumes four
  equally weighted sources.
- **Everything about this submission was chosen on nine public sources**, features,
  routing rule, member set, thresholds and all. The 0.012 selection premium is the
  part that was measured; it is a lower bound on the part that exists.

---

## Addendum, 29 November 2026 — four-quadrant inference, measured

Written after the original seven sections and before any leaderboard probe. The
predictions in section 5 stand; this records what changed between writing them and
freezing the bundle, and re-states the numbers those predictions were computed from.

**What changed.** The CNN member was *measured* reading one cached 250px quadrant per
image, because that is all the tile cache holds. The container has the full 500px
field, so it crops all four native quadrants and averages the logits. On held-out
source 2 that is worth +0.069 **on the CNN member alone** (0.4480 -> 0.5167), with the
choice of quadrant and the recomputed per-plate pixel statistics both neutral
(0.4487). The submission therefore ran a configuration that had never had a LOSO
number of its own, so all nine control folds were refit and re-predicted with four
quadrants (`src/stack_cnn4.py`, `logs/cnn4.log`). The CNN member gains on every fold:

| source | 1 quadrant | 4 quadrants | gain |
|---|---|---|---|
| source_1 | 0.4391 | 0.5020 | +0.063 |
| source_2 | 0.4492 | 0.5157 | +0.067 |
| source_3 | 0.4078 | 0.4816 | +0.074 |
| source_5 | 0.5607 | 0.6161 | +0.055 |
| source_7 | 0.1621 | 0.1873 | +0.025 |
| source_8 | 0.5156 | 0.5682 | +0.053 |
| source_10 | 0.6186 | 0.7086 | +0.090 |
| source_11 | 0.5014 | 0.6075 | +0.106 |
| source_15 | 0.4475 | 0.5104 | +0.063 |

After dilution in a five-member equal-weight control blend, the stack moves far less:

| | POSCON | TARGET | LOSO test mix |
|---|---|---|---|
| single-quadrant CNN, what section 5 used | 0.7040 | 0.1379 | 0.3304 |
| four-quadrant CNN, what the container runs | 0.7076 | 0.1379 | **0.3317** |

**+0.0013.** A +0.07 gain on one of five equally weighted members, on the route that
carries 36% of the test mix, is +0.001 overall. This is the same arithmetic that made
the CNN worth +0.007 instead of its standalone accuracy, and it is why the predictions
barely move: the predictive median goes 0.275 -> **0.276**, P(beat rank 1) 0.37 ->
**0.39**, P(top 3) 0.79 -> **0.81**. Section 5's numbers are the ones to judge; if a
reader prefers one figure, use 0.276. Nothing in section 6's decision rules changes.

**Which variant we submit, and the header table.** Section 5 priced two variants
because the choice was still open when it was written. It is now closed: we submit
**the CNN variant**. The header table at the top of this file therefore describes
the bundle we are *not* submitting -- its byte count, its sha256, its "no torch"
image, its six members and its 0.3244 all belong to the no-CNN variant, and are
left as written because that is what a preregistration is for. The frozen bundle
is:

| sha256 | `505c2abaa32e967a7d43557323a63db275b995a1b0bf4b5b4ec044fa98abb72f` |
|---|---|
| bytes | 188,494,113 |
| written | 28 November 2026 21:12 |
| members | control route 5 (4 feature + 1 CNN), target route 3 |

**One metric subtlety, stated now.** Our LOSO test mix takes a mean over sources
within each subset and then weights the subsets; the leaderboard pools images across
the four private sources. Those differ whenever the four sources have unequal image
counts and unequal accuracy, and the two are correlated here, so the pooled figure is
the one that will be published and ours is not an unbiased estimate of it. The
source-resampling interval in section 5 covers which four sources, not this.

**One risk section 7 does not list.** Runtime. 46,150 images at the container's
measured CPU throughput is ~65-100 minutes depending on the host, the CNN's five
passes included. No time limit is published anywhere we could find. If the evaluation
server has one and it is under an hour, this entry fails to produce output at all,
which is a different failure mode from scoring badly, and it would not be visible in
any of the distributions above.
