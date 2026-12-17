# Automatic soma outlining in MMPS — methods

Reference for the machine-learning outliner: what it computes, the maths behind
each step, how it was validated, and what did not work. Written so the method
can be reproduced or written up without reading the code.

Two things to be clear about at the start, because they shape everything else:

* **There are no layers.** This is not a neural network. There is no
  backpropagation, no learned weights, no architecture. It is a **random forest
  over hand-designed image filters**. The maths is Gaussian derivatives,
  Hessian eigenvalues, and Gini impurity.
* **The model reproduces a judgement, not a measurement.** It is trained on
  soma outlines a human drew and accepted. Where those outlines disagree with
  each other, the model cannot do better than the disagreement.

Implementation: `train_soma_model.py` (training and validation) and the
`_ml_*` functions plus `_MLSomaOutliner` in `MMPSv2.12.py` (inference). The two
copies of the feature code are byte-identical and `tools/test_ml_parity.py`
fails the build if they drift.

---

## 1. The problem

Microglial somas sit in dense tissue with processes radiating from them. Every
threshold-based detector tried before this failed the same way: in these
max-projected images the soma is often no brighter than its own processes, so
no intensity cut separates them. Measured on the real data, accuracy collapsed
to ~14% once the soma/process contrast ratio approached 1.0, which is the
regime these images live in.

The accepted outlines, however, *define* the boundary. So the question changes
from "where is the detectable edge" to "where would this person draw it",
which is answerable by supervised learning because the answer already exists
~1,500 times over.

---

## 2. Data

| | |
|---|---|
| accepted outlines | 1,508 somas across 106 images |
| source | `<timepoint>/Output/somas/<image>_soma_<row>_<col>_soma.tif` |
| paired image | `<timepoint>/Image Directory/<image>.tif`, 1440x1920x3 uint8 |
| microglia channel | 1 (red) |
| pixel size | 0.1046 um/px |
| typical soma | ~5,110 px, equivalent radius ~40 px (~4.2 um) |

Masks are full-frame binary TIFFs. The filename carries the recorded soma
position, which is the point the user clicked, snapped to the nearest local
brightness peak.

### Train/test split

Split **by image**, never by soma, using `GroupShuffleSplit(test_size=0.25)`:
79 images (1,137 somas) for training, 27 images (371 somas) held out.

This matters more than any other choice in the pipeline. Somas from one image
share illumination, staining intensity, noise and background. Splitting by soma
lets the forest memorise an image's appearance and score well on its siblings
while having learned nothing transferable — a good number attached to a useless
model.

---

## 3. Features

Each pixel becomes a row of numbers. The implementation computes whole filtered
copies of the patch and reads down through the stack, so all pixels are done at
once; conceptually each pixel carries the vector below.

### 3.1 Patch and normalisation

A patch of half-width `h = round(8.0 um / pixel_size) = 76 px` is cropped
around the recorded click, giving 152x152 px — about twice the soma radius, so
surrounding processes are included as context.

Intensities are normalised per patch by percentiles rather than min/max, so one
hot pixel cannot crush the range:

```
p = (I - P1) / (P99.5 - P1)
```

where `P1`, `P99.5` are the 1st and 99.5th percentiles of the patch.

### 3.2 Anchor features (4)

The click point is known at training and at use, so it is given to the model
directly. Without it, every feature is a local texture filter and a bright
process 60 px away is indistinguishable from the soma edge — which showed up
exactly as predicting the right *amount* of soma in the wrong *place*.

| feature | definition |
|---|---|
| raw intensity | `p` |
| radial distance | `rho = 2 * sqrt((y-c_y)^2 + (x-c_x)^2) / max(H,W)` |
| core-relative | `p - m`, where `m = median(p)` over a 7x7 window at the click |
| core-ratio | `p / (m + 1e-3)` |

Difference and ratio both appear because they respond differently to additive
drift (background offset) and multiplicative drift (exposure); the forest uses
whichever splits better. The core reference is also what makes brightness
comparable *between* images.

### 3.3 Multi-scale features (6 per scale)

At each scale `s` in {1, 2, 4, 8, 16, 24} px:

**Gaussian smoothing.** `g_s = G_s * p`, the intensity at that scale.

**Gradient magnitude.** `|grad g_s| = sqrt((dg/dy)^2 + (dg/dx)^2)` — edge strength.

**Hessian eigenvalues.** The Hessian is the matrix of second derivatives,
computed as Gaussian derivatives at scale `s`:

```
H = [ p_yy  p_xy ]      p_yy = d^2/dy^2 (G_s * p),  etc.
    [ p_xy  p_xx ]
```

For a symmetric 2x2 matrix the eigenvalues are closed-form:

```
tr  = p_xx + p_yy
det = p_xx * p_yy - p_xy^2
lambda_{1,2} = tr/2 +/- sqrt( (tr/2)^2 - det )
```

The eigenvalues describe how the intensity surface curves:

* **blob** (a soma): intensity falls away in *every* direction, so both
  eigenvalues are large and similar, and `||l1| - |l2||` is small.
* **tube** (a process): intensity falls sharply across it and barely along it,
  so one eigenvalue is large and one near zero, and `||l1| - |l2||` is large.

So `|l1| - |l2|` is a **blob-versus-tube score**, and it is supplied as its own
feature. This is the "prefer round somas, penalise branching" prior — learned
from the outlines rather than imposed as a cutoff. An earlier hand-tuned
solidity threshold behaved as a knife edge, where 0.92 vs 0.95 flipped the
result from 1.78x too large to 0.83x too small; this does not, because the
forest decides how much to weigh it, at which scale, in combination with
everything else, including when to ignore it.

**Difference of Gaussians.** `g_s - g_2s`, a band-pass filter responding to
structures of size ~`s`. The classic blob detector.

### 3.4 Extra stains (8 per channel)

Any other channel can be added. Per channel, normalised the same way:

* six Gaussians, one per scale
* **distance to the stained structure**: threshold the channel by Otsu, then
  `distance_transform_edt` of the complement, normalised by patch size
* brightness relative to that cell's core

The distance feature is the important one for DAPI. Seeding outlines *from*
DAPI failed because it required **assigning** a nucleus to a soma, and among
many nuclei a wrong pick is a hard error. As a feature there is no assignment:
the forest receives "how far is the nearest nucleus" and learns what that is
worth, so a nearby wrong nucleus is a weak signal it can discount. And since a
microglial soma is largely nucleus, DAPI gives a compact high-contrast estimate
of soma extent from a channel that does not suffer the diffuse-edge problem.

Otsu's threshold maximises between-class variance
`sigma_b^2(t) = w_0(t) w_1(t) [mu_0(t) - mu_1(t)]^2` over the histogram.

### 3.5 Feature count

```
1 (raw) + 3 (anchors) + 6 * |scales| + n_extra * (|scales| + 2)
```

With 6 scales: **40** features; +DAPI: **48**; +DAPI+green: **56**.

---

## 4. Training-pixel sampling

Not every pixel is used. Per soma, equal numbers of soma and non-soma pixels
are drawn (default 1,500 total).

Which non-soma pixels matters. **65% are drawn from a band hugging the outline**
— `binary_dilation(mask, iterations=h/6)` minus the mask — and 35% from farther
away. Sampling uniformly instead fills the set with trivially-separable far
background and leaves the decision boundary untrained exactly where it has to
be sharp. The hard cases are the emerging processes right at the edge, which is
the question the human was answering when they drew the outline.

---

## 5. The classifier

`sklearn.ensemble.RandomForestClassifier`, 300 trees, `min_samples_leaf=100`,
`bootstrap=True`, `class_weight='balanced'`.

A decision tree asks threshold questions about single features and splits to
minimise **Gini impurity** `G = 1 - sum_k p_k^2`, where `p_k` is the class
fraction in a node. Each tree is grown on a bootstrap resample, and at each
split only `sqrt(n_features)` randomly chosen features are considered. The
forest's output is the mean over trees of the class fraction in the leaf each
tree drops the pixel into, giving a probability in [0, 1].

The averaging is why it generalises: individual deep trees overfit, but their
errors are decorrelated by the bootstrap and the feature subsampling.

**Leaf size trades accuracy against model size.** Measured:

| leaf | held-out IoU | train IoU | gap | IoU>0.7 | forest |
|---|---|---|---|---|---|
| 2 | 0.696 | 0.743 | +0.047 | 50% | 1380 MB |
| 20 | 0.692 | 0.716 | +0.024 | 48% | 640 MB |
| 100 | 0.691 | 0.700 | +0.009 | 48% | 344 MB |

Leaf 100 gives up 0.005 IoU — a fifth of the measurement noise — for a quarter
of the size, and is the shipped setting. The gap column shows the extra
capacity at leaf 2 going into memorising images, not into the boundary.

---

## 6. From probability map to outline

The forest emits a ragged per-pixel probability map; an accepted outline is a
smooth closed contour. Two ways to bridge that, swept head to head:

**Connected component (`cc`).** Threshold, optionally apply a morphological
opening (erode then dilate with a disk, severing anything narrower than
~2*radius while leaving a 40 px-radius soma intact), keep the component
containing the click, fill holes. The opening runs *before* component selection
so a process still attached to the soma is cut off rather than dragged along.

**Radial contour (`radial`, the shipped mode).** Cast a ray at each of 180
angles from the click; take the first radius where probability drops below the
cut; median-filter the resulting radius profile circularly over +/-8 degrees;
fill the polygon. The **median** is the point — one ray running off down a
bright process is rejected as an outlier rather than averaged in. This
structurally guarantees what a hand-drawn outline always has: one blob, no
holes, no spurs, smooth edge. Its restriction is star-convexity, which for
somas is rarely binding.

**Shape prior (`radial_h<N>`).** The radius profile `r(theta)` *is* the shape.
Its Fourier series has harmonic 0 = circle, through harmonic 2 = the
round-to-rod family, and higher terms carrying exactly the spikes and notches a
soma should not have. Truncating to N harmonics is therefore a tunable shape
constraint. **It did not help** (see section 9).

---

## 7. Confidence

No ground truth is available at outlining time, so confidence is derived from
the probability map alone:

```
confidence = IoU( mask at cut 0.35 , mask at cut 0.65 )
```

A sharp boundary barely moves between a loose and a strict cut; a diffuse one
balloons. It is computable on any unlabelled image, and it predicts accuracy
well:

| confidence quartile | median IoU | IoU>0.7 |
|---|---|---|
| most confident | 0.794 | **86%** |
| 2nd | 0.728 | 57% |
| 3rd | 0.638 | 34% |
| least confident | 0.558 | 18% |

The threshold for "high confidence" is calibrated on held-out cells at training
time and stored **in the model** as an absolute value. Ranking a batch and
taking its top half would accept half of any batch however badly it went; an
absolute cut-off accepts most of a good image and little of a bad one.

---

## 8. Validation and results

Metric is **Intersection over Union** against the accepted outline,
`IoU = |A ∩ B| / |A ∪ B|`, always on images held out of training.

IoU is harsh at this object size. For a 40 px-radius soma, a *uniform* boundary
error of 3 px caps IoU at 0.87 and 5 px at 0.79. Re-outlining by hand would
differ from the original by a few pixels, so **human repeatability is roughly
0.80-0.85, not 1.0** — that is the ceiling, not perfection.

The operational metric is **IoU>0.7**, the fraction of somas needing no work.

### Final results (371 held-out somas, +/-2.6 points noise on a proportion)

| model | features | IoU | IoU>0.7 | top quartile |
|---|---|---|---|---|
| channel 1 only | 40 | 0.691 | 48% | 86% |
| + DAPI | 48 | 0.713 | 52% | 87% |
| **+ DAPI + green** | **56** | **0.714** | **54%** | 85% |

Adding channels is worth +6 points (2.3 SE, real). DAPI versus full colour is
+2 points (0.8 SE, indistinguishable).

### Why this is worth using

In a propose-and-review workflow a good proposal is accepted in a second or
two; a bad one is rejected and drawn by hand, costing only slightly more than
drawing it would have. So with `accept ~1.5 s`, `reject+draw ~32 s`,
`draw ~30 s`, break-even is at about **6% acceptance**, not the 75% one would
demand of unattended automation. At 54%, outlining 2,845 somas drops from
~23.7 h to ~12.3 h.

---

## 9. What did not work

Recorded because negative results save the next person the time.

**Otsu on the probability map** (per-cell threshold): 48% vs 48%. Flat.

**Maximally-stable-region selection** (per-cell threshold at the flattest point
of the area-vs-cut curve): 48%. Flat.

**Fourier shape priors.** h6 49%, h4 46%, h2 42%, against 48% unconstrained.
Within noise at best; the strict round-to-rod constraint actively hurts. The
model's errors are not spiky-boundary errors — they are about *where the
boundary sits*, which no shape smoothing fixes.

**Training on MMPS-processed images.** 40% versus 48% for raw. This was
predicted to *help*, since the outlines were drawn on processed images and the
app has them at outlining time. It measurably hurt. The likely reason:
rolling-ball background subtraction removes the low-frequency halo around a
soma along with the background, and clips values below the estimated
background to zero — in a simulated boundary zone, 49% of pixels were crushed
to 0 and the number of distinct levels fell even as the visible contrast
doubled. Processing improves what a contrast-limited eye can see and destroys
what a classifier was reading.

**A per-cell threshold remains the largest known gap.** Scoring each held-out
cell at its own best threshold reaches 67-73% IoU>0.7, against 48-54% for one
global cut, with the ideal cut spanning 0.20-0.70 between cells. That gap is
real but no rule tried so far recovers any of it.

---

## 9a. Automatic soma SELECTION — attempted, not adopted

Outlining and sizing both pay for themselves. Choosing *which* cells to
analyse does not, and the attempt is recorded here so the next person can
decide whether to start from it or leave it alone.

**The shape of it.** Propose candidate locations, then classify each as one
the user would have picked. Labels come free: every soma ever picked has its
coordinates in its filename, 2767 of them across 184 images.

**Proposing is solved.** A difference-of-Gaussians detector puts a candidate
within two thirds of a soma of 91-94% of real picks. Three things were tried
to make it propose *less* junk, and none worked:

- *A nucleus sitting on stain*, instead of bright blobs. Biologically the
  right question -- a soma has a nucleus, a process crossing does not -- and
  it proposed 3.1 candidates per pick against 13.9. But recall was 36.5%.
  Otsu is unstable across these images: on one, 0.0% of pixels cleared the
  stain threshold and nothing was proposed at all; on another, 37% cleared the
  nuclear threshold and 339 "nuclei" were found in the background. Adaptive
  thresholding might rescue it; a global one cannot. See 9b: the question was
  right and the two implementation choices around it were wrong.
- *Merging nearby candidates*, on the theory that one soma answers at several
  scales. 16.0 candidates per pick became 15.2. `blob_dog` already
  deduplicates across scales; there was nothing to collapse.
- *Processed images rather than raw*, since the picking was done against the
  processed view. 91.3% at 10.5 per pick against 92.3% at 11.0 -- no
  difference, slightly worse. The same result as section 9 records for
  outlining, for the same reason, found again by not reading section 9.

- *Hessian blobness instead of brightness.* A difference-of-Gaussians filter
  answers whether something is a bright spot; the Hessian answers whether it
  is blob-shaped, and a process is a tube. On synthetic fields it does exactly
  that -- an isolated process fires DoG 5 times in 8 and blobness once -- but
  on the real images it is strictly worse at every matched candidate count:
  85.6% recall at 6.8 per pick against DoG's 91.3% at 6.5.

  That failure is the most informative result of the four. Blobness rejects
  elongated structure and nothing else, so if processes were the bulk of the
  junk it would have won. They are not. What survives is crossings, debris and
  texture -- bright, round, and genuinely soma-shaped. No hand-built filter
  separates those from a soma, because there is no geometric property that
  does.

Raising the detector threshold does cut the count -- 0.04 gives 6.5 candidates
per pick against 11.0 at 0.02, for one point of recall. But it removes the
EASY negatives, so prevalence rose from 12.7% to 17.0% while AUC fell from
0.913 to 0.893, and precision at fixed recall moved 26.1% to 27.8%. The two
effects very nearly cancel.

**Classifying is the limit.** 21 features built to encode the stated criteria
-- distance to the frame edge, saturated pixels in the core and the
surrounding ring, how many pieces the stain breaks into nearby, nuclear stain
underneath, distance to the next candidate. Held out by image, AUC 0.89-0.91.
Per-image counts correlate 0.82-0.85 with the user's, so it is not skewing
towards easy tissue -- it simply cannot draw the line sharply enough.

**Why that is not good enough.** At 95% recall it proposes about 35 marks an
image where the user picks 10. Clearing 25 wrong marks is not plainly faster
than placing 10 right ones, and system recall is still only 91% x 97% = 89%,
so one cell in nine is missed. Tightening the threshold trades that for worse
recall: precision never passes 51%, so the proposal count never approaches the
pick count.

**What would have to change.** Not tuning, and not another filter. Four
proposal methods were tried and the blobness result says why they all fail:
the false candidates are bright round objects, which is what a soma is. The
difference between a soma and a bright round piece of debris is not a
geometric property, so no filter built by hand expresses it.

That is exactly the case for a learned detector. Cellpose takes a
cytoplasm-plus-nucleus pair, which is what IBA1 and DAPI are, and would likely
propose about two candidates per cell rather than six -- the regime where a
classifier of this quality starts to pay. The cost is a PyTorch dependency of
a couple of gigabytes and a considerably harder PyInstaller bundle, so it is
a different project rather than an adjustment to this one.

**The other possibility is a ceiling.** The unpicked candidates are not
labelled rejections; they are cells that were not picked, which may include
ones that would be accepted on a second look. If so, no feature set learns a
line that is not there. Exporting the highest-scoring unpicked candidates as
crops and looking at them would settle it, and would be the first thing to do
before investing further.

---

## 9b. Colocalization, done against a real image

Everything in 9a was measured without once looking at the pixels. Opening a
single image changed two decisions and the method stopped failing.

**The litmus.** A microglial soma is where the cell stain and a nucleus are
in the same place. Which colour each stain was imaged in is the caller's to
say, so the same test works for IBA1 in red or in green, and for astrocyte or
monocyte markers instead.

**What was wrong the first time.**

*The threshold.* Otsu was asked to split a histogram it does not fit. Across
four images two-class Otsu landed at 46.1, 14.4, 48.1 and 122.5; three-class
passed 0.0% of pixels on one of them. On the image examined, the stain
channel has a median of 8 and a 99th percentile of 115 -- the signal is the
top few per cent and nothing about the shape of that histogram is stable
enough for Otsu. A percentile is.

*The overlap.* The stain marks cytoplasm, the nucleus sits inside it, and a
strict pixel-wise AND of the two therefore meets only in the thin rim between
them. Measured: the median overlap object was 0.0 um2 and only a handful
reached 20 um2. Growing each mask by half a micron before intersecting brings
the same cells out whole -- median 14.8 um2.

**What it gives.** On that image, 14 candidates where the user picks 4-13 --
about one to three per cell, against the DoG detector's eleven. Drawn on the
image, every candidate sits on an IBA1-positive cell body with a nucleus
inside it; the many lone nuclei with no stain around them are passed over,
which is the whole point. Defaults are the 90th percentile of the stain
channel and the 88th of the nuclear one. A field is often half bright and
half dim, and the looser threshold is what reaches the dim half: at the 97th
percentile the dim cells are simply not found.

**Status.** Validated on one image and on synthetic fields, not yet against
the 2767 real picks. `--method coloc --sweep` is the run that settles it.
The bar is the DoG baseline: 92.3% recall at 11.0 candidates per pick.

---

## 9c. The stain proposes, the nucleus confirms — works, after four wrong measurements

A better framing than 9a and 9b, and still a negative. Worth writing down
because the framing is right and the reason it fails is a fact about
cortex rather than about the method.

**The idea.** Difference-of-Gaussians on the cell stain is the best
proposer measured here: **94.4% of real picks at 7.8 candidates each**,
over 30 images and 197 picks. Its false alarms are mostly process
crossings and bright patches of stain. Those have no nucleus under them;
a microglia does. So let the stain say where to look and the nuclear
channel say what is a cell — the reverse of 9a, which asked the nuclear
channel to find microglia among every nucleus in a section and reached
29%.

**The measurement.** For each candidate, the mean nuclear stain in a 2 µm
disc, expressed as a rank within that image's own distribution. A rank
rather than a raw value so one cut means the same thing on every section;
verified by scoring a scene seven times brighter and getting identical
numbers.

| nuclear rank | recall | candidates/pick | vs baseline |
|---|---|---|---|
| none | 94.4% | 7.8 | baseline |
| 0.50 | 94.4% | 7.8 | 0% fewer candidates |
| 0.70 | 94.4% | 7.8 | 0% fewer candidates |
| 0.80 | 94.4% | 7.7 | 1% fewer |
| 0.90 | 93.9% | 7.2 | 9% fewer |
| 0.95 | 87.3% | 4.6 | 41% fewer, **7.1% of cells lost** |

**Why it fails.** Up to rank 0.70 it removes ONE candidate in 1545. Nearly
every bright spot in the cell stain already sits on bright nuclear stain,
because cortex has a nucleus every eight microns or so and a 2 µm disc
almost anywhere lands on one. The question "is there a nucleus here" has
no information in it at this density. The only cut that removes anything
worthwhile, 0.95, costs 7.1% of cells — and a cell lost this way is lost
silently, since no downstream number reveals a microglia that never
entered the study.

**The conclusion was wrong, and the measurement that showed it is this:**

| | n | p25 | median | p75 | >= 0.9 |
|---|---|---|---|---|---|
| landed on a pick | 214 | 0.975 | 0.986 | 0.992 | **100%** |
| did not | 1331 | 0.931 | 0.954 | 0.974 | 90% |

Every one of the picked cells scores above 0.9, and so do nine in ten of
the rest. The score DOES separate -- 0.986 against 0.954 -- but both
groups are pressed into the range 0.93 to 1.00, so almost all of the
scale is wasted and no cut placed on it can do much.

That saturation is a property of the PROCESSED images, not of the score.
On raw images from the same study the same score spreads 0.37 to 0.87.
Processing suppresses the background, so anything moderately bright
already sits above 93% of the pixels.

**The score with room in it works.** Fraction of the disc above the
image's own nuclear level, same 30 images, same 197 picks:

| score | picks median | others median | separation | at a cut halving the rest |
|---|---|---|---|---|
| rank of disc mean | 0.986 | 0.954 | 0.032 | keeps **91%** of cells |
| fraction nuclear | 0.994 | 0.740 | **0.254** | keeps **95%** of cells |

Eight times the separation, and the quartiles have room on both sides:
picks run 0.944 to 1.000 across their interquartile range, the rest 0.540
to 0.896.

**The operating curve**, 30 images, 197 picks:

| nuclear fraction | recall | candidates per pick | |
|---|---|---|---|
| none | 94.4% | 7.8 | baseline |
| 0.30 | 94.4% | 7.6 | free, and almost nothing removed |
| **0.50** | **93.9%** | **6.5** | −0.5% recall, 18% fewer |
| **0.60** | **92.4%** | **5.6** | −2.0% recall, 28% fewer |
| 0.70 | 90.4% | 4.8 | −4.1% recall, 39% fewer |
| 0.80 | 86.8% | 3.8 | −7.6% recall, 51% fewer |
| 0.90 | 81.2% | 2.6 | −13.2% recall |

**Use 0.50 to 0.60.** At 0.50 the filter is close to free: half a point of
recall for a fifth of the candidates. At 0.60 it costs two points for a
quarter. Past 0.70 the recall falls faster than the candidate count, and
a microglia dropped here is dropped silently.

**What this is and is not.** It is a cheap first-stage prune that takes
7.8 candidates per cell to about 5.6 for two points of recall. It is not
automation: something still has to choose one cell out of five or six,
and nothing here classifies cell identity. Its real value is as a
FEATURE -- the nuclear fraction separates by 0.254 on its own, which is a
strong single input to the classifier that does the choosing.

So the idea is sound and it was the measurement that kept failing:
first a nucleus segmenter that found a fraction of the nuclei, then a
density claim made without opening an image, then a control using random
points instead of the candidates actually rejected, then a score with no
dynamic range left on processed images. Four wrong answers, each
confidently reported, before the right comparison was made.

What follows was the earlier reasoning, kept because it shows how the
wrong control produced a confident wrong answer.

**Hold that conclusion.** It rests on a control that was wrong. Recall
against candidate count conflates two different questions, and the claim
about nucleus density above was made without opening an image. Opening
one shows discrete, well separated nuclei with real black space between
them -- not the carpet claimed here. The comparison that decides this is
the nuclear score of candidates that landed on a picked cell against the
score of candidates that did not, split apart, and that had not been
measured when this section was written. The sweep now reports it.

**The first run of this said the requirement cost 62% of recall**, which
would have condemned the idea for the wrong reason. That was a nucleus
SEGMENTER failing: a global percentile cut takes only the peak off each
nucleus, and a 10 µm² size floor then discards those peaks, because
10 µm² at 0.104 µm/px is a disc of radius 1.8 µm, larger than what the
cut leaves. Segmenting was the mistake — the question never required it.
The numbers above are from the version that segments nothing.

**What it leaves.** The proposer is good and the filter has to come from
somewhere else. Nothing in the chain classifies cell identity: the
outline confidence is boundary sharpness, the intensity floor is a
floor, and mask QA picks a size. The sweep that produced the table above
also produces the training set that would fix this — 1545 candidates of
which 186 match a real pick, labelled for free by work already done.

---

## 9d. The judge was already trained

The detector proposes about eight candidates per cell and something has
to choose between them. The obvious move is to train a judge, and the
labels for one exist already. It turned out not to be necessary.

The soma OUTLINE model returns a confidence for every soma it is pointed
at. It was built to measure how sharply an outline is defined -- the
overlap between the mask at a loose cut and at a strict one -- which is
not the same question as "is this a cell". Nobody had checked whether it
answers the second one anyway.

**It does.** 10 raw images, 83 candidates on picked cells and 501 not:

| | n | no outline | p25 | median | p75 |
|---|---|---|---|---|---|
| landed on a pick | 83 | 0% | **0.840** | 0.870 | 0.896 |
| did not | 501 | 3% | 0.364 | 0.618 | **0.758** |

The interquartile ranges do not overlap: the cells start at 0.840 and
everything else has ended by 0.758. A cut at 0.618 keeps **100%** of the
cells and removes half the rest.

For comparison the nuclear fraction, measured the same way, separates by
0.254 and keeps 95% of cells at the same 50% cut. The judge is better,
and it needed no training, no new data and no new file.

**Why it works when the nuclear fraction only half works.** A bright
patch of stain with no cell under it has nothing to outline: the
probability map is diffuse, so the loose and strict masks disagree and
the confidence falls. The quantity was designed for a different purpose
and happens to be a cell detector, which is worth remembering before
building anything new.

**Use the raw images.** The model's own metadata says `trained_on: raw`;
on processed images the background subtraction darkens the diffuse edge
of a soma and the model reads it as background.

### The operating curve

Same 10 images, 76 picked cells, 571 candidates. Recall is per CELL: a
cell counts as found if any surviving candidate still lands on it.

| cut | recall | candidates/cell | candidates |
|---|---|---|---|
| none | 98.7% | 7.5 | 571 |
| 0.40 | 98.7% | 5.8 | 439 |
| 0.50 | 98.7% | 5.2 | 395 |
| 0.60 | 98.7% | 4.5 | 342 |
| **0.70** | **97.4%** | **3.3** | **252** |
| 0.75 | 94.7% | 2.8 | 210 |
| 0.80 | 88.2% | 1.9 | 142 |
| 0.85 | 65.8% | 1.1 | 80 |

Up to 0.60 the judge costs nothing at all and removes 40% of the
candidates. **0.70 is the shipped default**: 97.4% of cells at 3.3
candidates each. Past 0.75 it falls off a cliff.

### Stacking the two filters: measured, rejected

§9c's nuclear fraction and the judge both separate picked cells from
everything else by about 0.25, so the obvious thing is to require both.
Measured over every (confidence, nuclear) pair:

| recall held at | cheapest setting | candidates/cell | |
|---|---|---|---|
| 97% | 0.70, no nuclear | 3.3 | judge alone |
| 95% | 0.70, no nuclear | 3.3 | judge alone |
| 90% | 0.60 + nuclear 0.10 | 2.1 | pair saves 0.7 |

At every recall worth shipping the judge alone is cheapest. The pair
only wins at 90%, which means discarding 7 of 76 cells to save about a
click each -- not a trade worth making. **The nuclear filter is not
used.**

Two traps here, both of which I fell into first:

- The 0.50 nuclear cut from §9c was calibrated on PROCESSED images,
  where the background is suppressed. On raw images the 90th-percentile
  nuclear level is a far higher bar and real somas fall under it: at
  0.50 recall collapsed from 98.7% to 77.6% before the judge said
  anything. A cut calibrated on one kind of image is not a cut.
- A plain recall/candidate frontier FLATTERS the second filter, which
  always owns the lowest candidate counts no matter how many cells it
  loses. Reading "it is on the frontier" as "it belongs" would have been
  wrong. Hold recall fixed and ask what is cheapest there.

### What this does and does not automate

At 0.70 the marked candidates are about 25 per image where the user
picked 7.6 -- most of what survives is not a cell the user would have
chosen. So this is **not** unattended: it marks somas and hands them to
the same review screen, where missed cells are added and non-cells
deleted. The claim is that reviewing is faster than clicking from
scratch, not that the step disappears.

One measurement still missing: whether the downstream filters (the 5%
global floor, the 25 um^2 minimum mask area, mask QA) reject those extra
candidates on their own. If they do, review could be skipped. Nobody has
checked, and until someone has, the review screen stays.

---

## 10. Inference in MMPS

1. Load the model; it records its own channel, extra channels, scales, cut,
   mode and calibration.
2. Crop the same **physical** window the model was trained on —
   `h * train_px / image_px` — and resample to the training patch size, so an
   image at a different calibration still presents a soma at the scale the
   filters expect.
3. Crop and resample the extra channels through the same window.
4. Compute features, run the forest, threshold via the recorded mode.
5. Compute confidence; store it with the outline.
6. Offer either reviewing every outline or accepting those above the calibrated
   threshold.

Outlines are held as **candidates** until reviewed, never committed silently.
Each stored outline is tagged `manual`, `ml_accepted` or `ml_edited`, with the
confidence and, when edited, the overlap between proposal and final outline —
so a later retrain can use the corrections and exclude the model's own
un-edited output, which would otherwise return its biases as ground truth.
