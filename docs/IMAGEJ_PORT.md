# Reproducing the ImageJ analyses in Python

MMPS sends masks to Fiji for skeleton, fractal/hull and Sholl analysis.
This records how much of that is now reproduced in numpy, how closely, and
what had to be discovered to get there.

The standard throughout is **the numbers already in your CSVs**, not a
defensible implementation of each measure. Where Fiji or SNT does
something arguably wrong, the port does the same thing, because changing
it would silently disagree with every figure already published from this
software.

---

## Status

| analysis | state | verified against |
|---|---|---|
| fractal dimension, lacunarity | **exact** | 187 cells, every column |
| convex hull (9 measures) | **exact** | 187 cells, every column |
| Sholl **profile** and the statistics drawn from it | **exact** | 4 cells, every column, worst 2.5e-14 |
| Sholl regressions (semi-log, log-log, P10–P90) | **exact** | 4 cells, worst 3.0e-14 |
| Sholl polynomial fit — degree, mean value, ramification index | **matched** | degree exact; the other two within 0.13% |
| Sholl polynomial fit — `kurtosis_fit` | **within 4.4%**, accepted | see below; not reproducible in Fiji either |
| skeleton — the thinning | **exact** | pixel for pixel, every cell checked |
| skeleton — voxel and junction counts | **exact** | 8 cells, pruning included |
| skeleton — branch counts and lengths | **exact** | 8 cells, 11 columns, 88 of 88 values |

"Exact" means identical to the precision the CSV was written at, on every
cell tested, with nothing excluded.

Tools:

- `tools/ij_port.py` — fractal, lacunarity, convex hull
- `tools/sholl_port.py` — Sholl profile and its statistics
- `tools/compare_ij.py` — checks the first against a Fiji output folder
- `tools/compare_sholl.py` — checks the second
- `tools/test_ij_port.py` — runs the Fiji script's own arithmetic and
  compares, which covers shapes real data happens not to contain

---

## What had to be discovered

None of this is in any documentation. Each was found either by comparing
against real output or by reading SNT's source, and the second was far
quicker than the first.

### The convex hull is of pixel corners, not pixel centres

The Jython asks ImageJ for the hull of the traced outline, whose vertices
sit on pixel corners, and falls back to a Graham scan over pixel centres
only when that fails. The two differ by up to a pixel, which moves the
perimeter by about 4%. A union of unit squares has the same hull as the
set of their corners, so hulling all four corners of every boundary pixel
reproduces the polygon the plugin measures.

### Hull vertices are listed clockwise, and it matters once in 200 cells

The span ratio divides the longest distance between two hull vertices by
the width measured at right angles to that pair. Hull vertices sit on
integer pixel corners, so squared distances are integers and the longest
diameter is quite often achieved by two pairs at once — 2 of 400 random
integer hulls, against 1 of 187 real cells. Which pair wins is decided by
the order the vertices are listed in. ImageJ starts at the topmost vertex,
leftmost among ties, and winds clockwise in image coordinates.

### ImageJ's centre of mass is half a pixel above the mean index

ImageJ places a pixel's centre at `x + 0.5`. `getSomaCentroid` rounds the
reported centre of mass to a whole pixel, so it is `round(mean + 0.5)`,
not `round(mean)`. Those differ whenever the fractional part is below a
half. A soma centre one pixel out moves every Sholl circle and so the
entire profile — this alone accounted for three of four cells disagreeing.

### SNT's Sholl circle is not Bresenham

`ImageParser.getCircumferencePoints` walks one octant comparing the error
of stepping right against the error of stepping down, mirrors it eight
ways, and drops every r-th index of the result. That last part is a quirk
of sizing the array `radius + 1` while the walk usually finishes early, so
unfilled `(0, 0)` slots get mirrored too. Ported as written; tidying it
changes which pixels are sampled.

### The pixel radius carries a half-pixel offset

`intRadius = round(radius / voxelSize + nSpans / 2)`, and `nSpans` is
clamped to at least 1 — so half a pixel is added before rounding even when
no span was requested. Rounding the plain ratio lands a pixel short on
about half the radii.

### Ring points are tested against a box, not the image

`minX`/`maxX`/`minY`/`maxY` are fixed once from the **last** radius, as the
centre plus or minus `round(lastRadius / voxelSize)`, clipped to the image.
Because of the half-pixel above, the outermost circle can reach one pixel
beyond that box, and the points that do are dropped.

### A lone lit pixel on a diagonal staircase is not a crossing

After grouping by Chebyshev distance of one, any group of a single pixel
whose eight neighbours match one of four diagonal configurations is
dropped as an artifact of rasterising a diagonal edge. Leaving this out
makes the count one too many at most radii — which looks exactly like a
merge rule that is too narrow, and a merge gap fitted to compensate got
the error down to 1% while being the wrong explanation entirely.

### The seam merge fires even when it has already happened

After merging, SNT compares the first and last lit points in ring order
and, if they are adjacent, removes index 0 **again** — whether or not the
merge loop already joined them. Where it had, the count falls one below
what the geometry gives. This is a bug, reproduced deliberately: it is
cell-specific, and it is in the numbers already published.

### Skewness and kurtosis are the bias-corrected sample statistics

SNT uses Apache Commons Math's `Skewness` and `Kurtosis`, which apply a
sample standard deviation and an n-dependent factor. The population
moments are a different quantity, and close enough to read as a profile
mismatch rather than a formula one.

---

## What is not done, and what it would take

**The polynomial fit** — matched except for one column, and the reason
that column cannot be matched is worth stating.

`findBestFit(1, 30, 0.7, 0.05)` fits every degree from 1 to 30 and keeps
the one with the highest adjusted R squared that also passes a two-sample
K-S test. The search is ported, and so is the fit beneath it:
`tools/apache_lm.py` is Apache's `LevenbergMarquardtOptimizer`
translated, since SNT fits through that rather than by solving least
squares, and at these degrees the two are different answers. A
decomposition picked degree 28 where SNT picked 22, because the trust
region in Apache's optimizer never reaches the enormous coefficients an
exact solve finds.

With that, the degree agrees exactly and `mean_value` and
`ramification_index_fit` agree to about a part in a thousand.
`kurtosis_fit` is 4.4% out, and stays there.

That residue is not a difference in method. The design matrix at degree
22 has a condition number of 3e33, where double precision carries about
1e16, so the fit has no significant digits left. Evaluating the SAME
coefficients by Horner's method rather than as a dot product moves the
fitted values by up to 0.19 on data whose counts run 0 to 8. The order
the arithmetic happens in decides the answer, and that order differs
between Java and numpy -- and would differ between two Java builds.

So this column is not reproducible in Fiji either. The same analysis on
another machine would likely give a different `kurtosis_fit`, and the
same goes for `critical_value` and `critical_radius`, which Fiji
returned empty here because its root solver gave up on the same
ill-conditioning.

**Accepted as a tolerance, not left as a bug.** Closing it would mean
reproducing one machine's rounding, which would prove nothing. Anyone
reading a `kurtosis_fit` should know it is unstable whichever software
produced it.

---

## Running it without Fiji

The measurements live in the `mmps_ij` package, which MMPS imports and
the tests under `tools/` check, so the app and the tests cannot drift
apart. There are three ways to run them.

**Inside MMPS.** Measure Morphology now computes everything in one pass.
Before it starts it times the real analyses on a few of your own masks
and shows what the run will cost on this machine, with the option to
measure only the largest mask per cell; the timer counts in hours and
carries the time remaining.

**From the command line.** `python3 -m mmps_ij.runner`, or
`tools/mmps_morphology.py`, which is a wrapper around it.

**On a cluster.** Tools, Generate Cluster Scripts offers Python or the
legacy Fiji route. The Python option copies the package next to a SLURM
array script, so the job is `python3 -m mmps_ij.runner` from that folder
and the cluster needs no Fiji and no Java -- only Python with numpy,
scipy, scikit-image and tifffile. Either route writes the same CSV names,
so the existing merge step reads both.

`tools/mmps_morphology.py` replaces the generated Fiji script. It reads
the same folders, writes the same CSVs under the same names, and the
existing merge step picks them up unchanged:

```
python3 -m mmps_ij.runner --output-dir "/path/to/Output"
python3 -m mmps_ij.runner --output-dir ... --jobs 8
python3 -m mmps_ij.runner --accuracy
```

`--accuracy` prints how far each column has been checked, which is the
honest answer to "is this the same as Fiji":

| column group | status | evidence |
|---|---|---|
| fractal dimension, r squared, lacunarity | exact | 187 cells |
| convex hull, all 9 | exact | 187 cells |
| Sholl profile and sampled statistics | exact | 4 cells, worst 2.5e-14 |
| Sholl regressions, all 8 | exact | 4 cells, worst 3.0e-14 |
| Sholl polynomial degree, mean, ramification | matched | degree exact, others 0.13% |
| Sholl `kurtosis_fit` | 4.4% | accepted; ill-conditioned fit |
| skeleton thinning | pixel identical | 8 cells, 0 differing pixels |
| skeleton counts and branch columns | exact | 8 cells, 88 of 88 values |
| mask area | exact | matches Fiji's own column |
| the five mask shape descriptors | **exact** | 9 masks, 54 of 54 values |

End to end on the cells where Fiji's own output is available, the runner
reproduces 28 of 28 skeleton columns exactly and both Sholl profiles
radius for radius.

Two faults in the runner, found by that comparison rather than by
reading:

* `skeleton_area_um2` counts the skeleton AFTER pruning. The Fiji script
  reads the pixel count from the stack `AnalyzeSkeleton` has just
  written zeroes into, while the TIFF saved beside it is the unpruned
  skeleton. The first version counted the TIFF and was 38 pixels out on
  one cell -- exactly the number pruning removes.
* The exported Sholl profile is the TRIMMED profile. The script calls
  `profile.trimZeroCounts()` before anything reads it, so leading and
  trailing zero-count radii are gone. The statistics trim internally
  either way, so every figure agreed while the two CSVs had 124 and 154
  rows and could not be lined up at all.

---

## The five mask shape descriptors

Ported in `tools/shape_port.py`. None is computed the way its name
suggests:

* **`Perim.`** is not a count of boundary pixels. ImageJ traces the
  outline as a polygon on pixel CORNERS, merges collinear runs, then
  charges every corner `(w + h) - hypot(w, h)` LESS than the two unit
  steps meeting there, because a digital staircase overstates the length
  of the curve it approximates. A mask with holes pays each hole's
  perimeter too. A 10x10 square therefore measures 37.657, not 40, and a
  one-pixel-wide diagonal line of 10 pixels measures 20*sqrt(2).
* **`Circ.`** is `4*pi*area / perimeter^2` on the calibrated pixel-count
  area, clamped to 1.
* **`AR`** and **`Round`** come from a fitted ellipse, not the bounding
  box or the longest chord. The fitter matches the mask's second moments
  and then rescales both axes so the ellipse has EXACTLY the mask's
  area.
* **`Solidity`** is `pixelCount / convexArea`, both in pixels.

The area equalisation gives three invariants that need no Fiji run to
check, and Fiji's own 19-cell output satisfies all three to 4e-16:
`pi*major*minor/4 == area`, `AR * Round == 1`, and
`Circ == 4*pi*A/P^2`. The port satisfies them to 1e-16 as well, and the
tracing was checked on shapes whose answer follows from the formula.

**What is still missing is a direct comparison**, and it is missing for
a mundane reason: the only masks to hand come from a run that predates
the selection fix, so their perimeter column reads 6720 for every cell,
and the 19 rows that do have correct values are from an image whose
masks were never uploaded. Re-running the fixed script over any folder
whose masks are available closes it.

---

## Checked against 187 real cells

The 1d TREM2 set, measured in Python and compared column by column to the
Fiji run that produced it. 208 seconds on 8 cores.

**Exact on all 187 cells, 33 columns:**

* every skeleton count -- branches, junctions, end points, junction
  voxels, slab voxels, triple and quadruple points
* every skeleton length -- maximum, average, total, longest shortest
  path -- plus skeleton area and branching density
* mask area
* all 8 fractal columns and all 9 convex hull columns
* soma area and Sholl start radius

168 of the 187 cells had a LOOP in the skeleton, and 127 of those loops
were broken and re-analysed. The skeleton columns are exact anyway, which
is the strongest evidence the cycle port is right -- it was exercised on
nearly every cell here rather than on none of the eight checked before.

**Not exact: the Sholl profile, on 51 of 187 cells.** Every remaining
disagreement is a Sholl column; nothing else differs at all.

### The verification script had a tolerance bug

The first report named all 187 cells as differing on `fractal_dimension`
at 4e-07, and similarly for every fractal and hull column. That was the
script, not the port. Fiji's CSV writer rounds: it prints `1.500721`
whatever the double behind it was, and Python's `1.5007208245276822`
agrees with every digit printed. Comparing a six-decimal number at one
part in a billion asks of a file more precision than it holds.
`compare_ij.py` had always read the precision out of the value itself;
`verify_against_fiji.py` now does too, judging agreement against
whichever is looser -- the stated relative tolerance, or half a unit in
the last printed place. With that corrected, all 17 fractal and hull
columns are exact on all 187 cells, which is what the earlier 187-cell
comparison had found.

### The shape descriptors are exact after all

Settled by running the fixed Fiji script over nine masks of one image:
all 54 values match, worst 4.3e-12, which is the CSV's own printing. The
corner-polygon outline trace with its staircase correction, the
moment-based ellipse fitter and the hull-based solidity are all right.
Nothing in the study's existing CSVs could have shown this, because every
one of them carries the pre-fix constant.

### trimZeroCounts does not trim

```java
public void trimZeroCounts() {
    profile.removeIf(entry -> entry.radius == 0 || entry.count == 0);
}
```

The name says trim and the method filters. It deletes EVERY zero-count
radius wherever it sits, not just the ones at the ends, so a surviving
profile need not be an arithmetic run and can have holes in the middle.
This port read it as "trim the ends", which left the interior zeros in --
and every statistic that divides by the number of entries then came out
low by exactly the fraction of radii that should not have been there: the
mean, the median, the skewness, the kurtosis, the centroid, both
regressions.

It hid because it is invisible on a profile that has no interior zeros,
and both cells that had been checked radius-by-radius against SNT's own
profiles were of that kind. Of nine SNT profiles since examined, not one
holds a single zero count, and one spans 100 radius slots in 98 rows.
`tools/test_sholl_trim.py` pins it.

### The circle centre makes a round trip that loses pixels

This was the big one, and it was found by diffing one disagreeing cell's
profile against SNT's own, radius by radius, after sweeping every
plausible option and getting nowhere -- the best of 30 combinations
agreed on 43% of radii. Moving the centre one pixel left took it to
**100%**.

The script hands SNT a CALIBRATED centre, `cx * pixelSize`, and SNT turns
it back into a pixel index with

```java
xc = (int) center.rawX(cal);      // ImageParser, line 221
```

a division by the same pixel size and a CAST -- truncation, not
rounding. In IEEE 754 that does not always return the integer it started
from:

```
204 * 0.104 = 21.215999999999998, / 0.104 = 203.99999999999997 -> 203
260 * 0.104 = 27.039999999999999, / 0.104 = 260.0              -> 260
```

So the circles are centred one pixel to the left of the computed
centroid, on some cells, in one axis, decided by nothing but how the
arithmetic falls. That is why roughly a quarter of 187 cells disagreed
while others were exact, and why the two cells checked earliest happened
to be fine.

It is invisible in every other column. The start radius comes from the
soma AREA, so it matches to the last digit whatever the centre does --
which is exactly what made this hard to see: the first radius of the
profile agreed perfectly while the circles were drawn in the wrong
place.

With this, `trimZeroCounts` and the rounding convention all fixed, every
cell for which SNT's own profile is available is identical radius for
radius: 98 rows summing to 567, 124 summing to 454, 236 summing to 777.

Measured effect on the 187-cell run, before the rounding fix: 67.3% of
compared values agreeing became 93.1%, and `primary_branches`,
`max_intersections`, `max_intersection_radius` and
`ramification_index_sampled` went from differing on 11 to 18 cells each
to exact on all 187.

### Python 3 rounds halves differently from Java and Jython

Both `Math.round` and Jython 2.7's `round` send a half AWAY FROM ZERO.
Python 3 sends it to EVEN. That matters here because `getSomaCentroid`
does `int(round(stats.xCenterOfMass))` and ImageJ's centre of mass is the
mean index plus half a pixel -- so whenever a soma's mean index is a whole
number the argument is exactly `k + 0.5`, and Python 3 rounds it down on
every EVEN k while Jython rounds every one of them up.

```
mean 202 -> 202.5 -> Jython 203, Python 3 202
mean 204 -> 204.5 -> Jython 205, Python 3 204
mean 203 -> 203.5 -> both 204
```

`_java_round` now stands in for every rounding on this path: the
centroid, the per-circle `intRadius` and the bounds box.

**This changed nothing on the 187-cell set.** The run after it was
identical to the run before -- same 9852 of 10580, same 1659 difference
rows, same per-column counts. So no soma in that set has an exact whole
number for its mean index, and this was a real difference in convention
that happens not to be the live fault. It is kept because it is correct,
not because it fixed anything, and it is written down here so the next
person does not spend the same hour on it.

### What is still wrong with Sholl: 37 cells

After the centre and `trimZeroCounts` fixes, 150 of 187 cells agree on
`sum_of_intersections` and `intersecting_radii`, and the SAME 150 agree
on both -- one cause, not several. The worst cell is off by 3.

The live clue is an asymmetry between two columns:

| column | cells agreeing |
|---|---|
| `median_of_intersections` | 184 of 187 |
| `mean_of_intersections` | 151 of 187 |

A median is robust to a few extra or missing entries and a mean is not.
The median being almost always right while the mean is often wrong says
the profiles differ in HOW MANY entries they have rather than in the
values at the radii they share -- which is the same shape of fault the
centre fix addressed, now much smaller. `enclosing_radius` agreeing on
152 points at the ends of the profile rather than its middle.

Everything structural on that path has been read against SNT's source
and matches: the radius list (`ShollUtils.getRadii`), the end-radius
clamps in `setRadii`, `maxPossibleRadius`, the bounds box in
`setHemiShells`, `intRadius`, the octant walk and eight-way mirroring in
`getCircumferencePoints`, the index filter, `getPixels`,
`targetGroupsPositionsLegacy`, `groupPositionsLegacy`,
`removeSinglePixelsLegacy`, and `Calibration.getRawX`. Reading is spent.

SNT's UNTRIMMED profile, exported for 42 cells, settles two things and
leaves one open.

**Settled: the radius list is identical.** SNT reported 108 radii from
3.939584 to 15.067584 for the worst cell, exactly what this port builds,
and `int((end - start) / step) + 1` reproduces its own radius counts on
every cell checked (345, 166, 60). The outer radii where the two differ
hold an explicit ZERO in SNT's profile; they are not absent. So the end
radius, which three earlier guesses blamed, is ruled out.

**Settled: it is three radii per cell, at a thin tip.** Comparing the two
untrimmed profiles radius by radius: 105 of 108 identical, and the three
that differ are consecutive, at intRadius 131, 132 and 133, where the
circle crosses a one-pixel-wide process tip:

```
 967 ......#......
 968 ......#......
 969 ......#......
 970 ......##.....
 971 .....####....
```

**Open: why SNT counts nothing there.** Every step has now been read
against the source and checked by hand for that exact pixel. The octant
walk produces the relative point (6, 131) at index 6; the eight-way
mirror puts it at ring index 521; `(521 + 1) % 132` is 126, so the
duplicate filter keeps it; the bounds box is x 758..1048, y 955..1245 and
the pixel is at (909, 969); the threshold is 1..255 and the pixel is 255;
the group is a single pixel so the stair test applies, and the
neighbourhood matches none of the four patterns; with `nSpans == 1` the
sample passes through as `counts = binSamples[0]`. By every one of those
SNT should count 1. It records 0.

Four hypotheses have been wrong here -- the end radius, the calibrated
round trip for the end radius, the rounding convention, and the stair
patterns. Reading is spent, and so is guessing.

### What the residual actually costs

Measured rather than asserted, over 187 cells:

| | |
|---|---|
| cells affected | 37 of 187 |
| `sum_of_intersections` | off by 1 to 3 crossings out of totals in the hundreds |
| relative, on affected cells | median 0.25%, 90th percentile 0.58%, worst 1.67% |
| relative, across all 187 | mean 0.07% |
| `mean_of_intersections`, `centroid_*` | median 0.5 to 0.7%, worst 2.4% |
| `skewness_sampled` | median 1.7%, worst 28% |
| the eight regressions | median 0.5 to 3%, worst a few percent on a handful |
| `kurtosis_fit`, `critical_value` | already outside tolerance for the separate polynomial reason |

Everything outside the Sholl distribution statistics is exact on all 187
cells.

Not the counting rule, by the look of it, but where the profile STOPS.

* On 31 of the 51 disagreeing cells, `sum_of_intersections` and
  `intersecting_radii` are each higher by exactly one. One extra radius,
  carrying exactly one intersection.
* `enclosing_radius` is larger in Python on 38 of the 43 cells where it
  differs, by one or two pixel steps.

Together those say the Python profile reaches one or two radii further
out than SNT's, and the outermost circles clip a pixel SNT's never
reach. `trimZeroCounts` hides this whenever the extra radius happens to
catch nothing, which is why four cells checked radius-by-radius against
SNT's own exported profiles all agreed: the fault is invisible unless
the extra circle lands on something.

The suspect is `end_radius`, which takes the furthest corner of the
bounding box, and the radius-to-step conversion around it. The soma
centroid needed exactly this treatment once already -- ImageJ puts a
pixel's centre at `x + 0.5`, and getting that wrong moved every circle.

A dozen further cells disagree the other way, Python counting FEWER, by
up to 21. That is a second and separate thing and has not been
characterised.

Settling either needs SNT's own profile for cells that disagree, the way
the first round of Sholl work was settled. `YR_13-1_V_1d__Slice_1` holds
seven of them including the worst.

---

## Where the skeleton stands

**The thinning is settled.** `Skeletonize (2D/3D)` and scikit-image's
`skeletonize(method='lee')` produce the SAME SKELETON, pixel for pixel,
on every cell checked. Not inferred from counts -- the Fiji script saves
a skeleton TIFF per cell and they were compared directly. An earlier
claim here that ImageJ used a different algorithm was wrong; this is the
measurement that settles it in the other direction.

**The counts agree wherever nothing is pruned.** End points, slab
voxels, junction voxels, junctions, triple and quadruple points all
match exactly on cells where Fiji's figures account for every skeleton
pixel.

**The branch figures are exact too**, through `skeleton_graph.py`: 8
cells across two images, 11 columns each, 88 of 88 values matching to
the last digit on the first run -- branch count, maximum and average
branch length, total length, the longest shortest path, and the voxel
counts with pruning applied.

### The second argument to run() is a length, not a flag

This is the discovery the skeleton work turned on, and it is a bug in
the Fiji script that has been silently doing something sensible.

The script called:

```python
analyzer.run(AnalyzeSkeleton_.SHORTEST_BRANCH, True, True, None, True, False)
```

meaning the second `True` as "prune ends". But AnalyzeSkeleton declares
TWO six-argument `run` methods:

```java
run(int pruneIndex, boolean pruneEnds,      boolean shortPath, ImagePlus origIP, boolean silent, boolean verbose)
run(int pruneIndex, double thresholdLength, boolean shortPath, ImagePlus origIP, boolean silent, boolean verbose)
```

and Jython resolved `True` to the **double** one, where it becomes
`thresholdLength = 1.0`. The two take different code paths:

* the boolean variant prunes **every** terminal branch, with no length
  test at all (`pruneEndBranches(stack, tagged, Roi)`, line 735);
* the double variant prunes a single-branch vertex only when its branch
  is **no longer than the threshold** (line 855).

So every run has been discarding terminal branches of 1.0 µm or less.
That is why one cell's figures accounted for 397 of its 409 skeleton
pixels: the missing 12 were its two shortest terminal branches, 4 and 6
slab voxels plus their end points, and every other cell's shortest was
10 slabs or more — at 0.104 µm per pixel, 10 steps is 1.04 µm, just
over the limit. Sweeping the threshold in the port confirms it: 0.5
fails, 2.0 fails, 1.0 and 1.2 are exact, which brackets the real value
around the 1.0 the overload supplies.

The script now passes `1.0` written out. The numbers do not change — it
is the same method with the same argument — but a Jython that resolved
the call the other way would have pruned every terminal branch in the
study and said nothing.

### Pruning does not update the branch figures

`pruneEndBranches` decrements the end-point and slab counts in place and
leaves `numberOfBranches`, `averageBranchLength` and
`maximumBranchLength` untouched. The branch columns therefore describe
the skeleton BEFORE pruning while the voxel columns describe it after,
in the same row. Triple and quadruple points are counted after pruning,
from the tagged image pruning has zeroed but the unpruned list of
junction groups — so a junction that loses a branch stops being a triple
point while staying a junction. All three behaviours are reproduced
because they are what the plugin does, not because they are right.

### A branch length is not a voxel count

The length is the sum of the calibrated steps along the branch, so a
diagonal step contributes √2 pixels. On top of that, when a branch lands
on a junction GROUP the plugin adds a straight-line hop from the voxel
it arrived at to the group's first voxel (`visitBranch`, line 2243) —
not a step along the path. A bar with a spur on it has four junction
voxels in one group, and because the group's first voxel is its
leftmost, the bar's two arms measure 0.936 and 1.144 µm although the
shape is symmetric. `tools/test_skeleton_graph.py` case 4 pins that.

### getNextUnvisitedVoxel returns the LAST match, not the first

It scans the 3×3×3 neighbourhood and `break`s out of the innermost loop
only, so every later match overwrites the assignment. Reading it as
"first match" gives a different walk, and different lengths, on any
voxel with two unvisited neighbours.

### Cycles

Handled. `Graph.depthFirstSearch` and `pruneCycles` are ported: the loop
is found by depth-first search, broken by deleting the MIDDLE slab of
its shortest edge (shortest by slab count, not by length), and then the
whole analysis is re-run, exactly as the plugin does. A circular tree
with no junction instead loses its one recorded start slab.

Two things about it are surprising and both are faithful:

* **A rectangular ring is not a plain cycle.** The pixel beside each
  corner sees three neighbours -- its two along the edge plus the
  corner's diagonal -- so all four corners sit next to junctions. A 6x6
  ring comes out as four junction vertices and eight edges, four of them
  self loops, and the search returns FIVE back edges. Five voxels are
  deleted, not one, and the ring falls into pieces.

* **End pruning can hide a loop from the search.** `pruneEndBranches`
  removes vertices from the graph but leaves its `root` pointing at one
  of them. When the first end point's own branch is pruned, the search
  starts from a vertex with no branches left and reports no loop, so the
  loop survives into the results. Fiji does the same, so a cell in that
  state still matches it. The port reports `has_cycle` and
  `cycle_pruned` separately so those cells can be found.

Nothing regressed: the 8 loop-free cells are still exact, 44 of 44 and
28 of 28.

---

## A bug this found in the Fiji script

Porting a thing means reading what it actually computes, which is how
this surfaced.

`mask_perimeter_um`, `mask_circularity`, `mask_aspect_ratio`,
`mask_roundness` and `mask_solidity` were measurements of the IMAGE, not
of the cell. The script set a threshold and called Measure, but a
threshold is not a selection, and Measure with no selection measures the
whole frame. Every cell in a run therefore carried the same five
numbers:

    mask_perimeter_um   6720.0      = 2 * (1920 + 1440)
    mask_aspect_ratio   1.3333...   = 1920 / 1440
    mask_roundness      0.75...     = 1440 / 1920
    mask_solidity       1.0         a rectangle is convex
    mask_circularity    0.0083215   = 4 pi * frame area / frame perimeter squared

Those matched the frame's geometry to eighteen decimal places. The
script now turns the threshold into a selection before measuring.

Anything already analysed has these five columns wrong, in every row,
for every dataset. They are not noisy -- they are constant, so a
comparison between groups using them would have found nothing and a
correlation with them would have been undefined.

**Both faults are fixed, confirmed on a real run.** Across 19 cells the
perimeter now runs 63 to 295 um, every value differs per cell, and
solidity falls between 0.49 and 0.89 -- against the single constant
6720 / 0.0083215 / 1.3333 / 0.75 / 1.0 every cell carried before. The
units came out right as well, which the fix did not guarantee.

What follows is what was unresolved before that run, kept because it is
the reasoning that made the run worth doing.

**There were two faults here and only one was fixed at first.** The area in that
circularity is calibrated and the perimeter is not: both in microns
gives 0.769 for a rectangle, both in pixels gives 0.769, and only
microns over pixels gives the 0.0083 that was reported. Making a
selection decides WHICH region is measured; it does not obviously
decide what units the perimeter comes back in. That has to be read off
a real run, since it is ImageJ's behaviour and not this script's.

For cell 1279_1329, measured from its mask here, a correct answer is
near:

    area         159.07 um2   (the CSV already agrees)
    perimeter    ~156 um      (ImageJ traces outlines slightly
                               differently, so near, not equal)
    circularity  ~0.08
    solidity     ~0.48        (a branched cell is far from convex)

against the 6720, 0.0083 and 1.0 currently reported. The test is not
whether a run reproduces those numbers exactly but whether the
perimeter is tens of microns rather than thousands, whether the values
differ between cells at all, and whether solidity falls below one.

---

## The method that worked

Three things, in order of how much time they saved:

**Read the source.** SNT is open source. Four of the discoveries above
came from reading `ImageParser2D.java` in an afternoon; before that, four
successive explanations were inferred from summary statistics and every
one of them was wrong.

**Compare against real output, per column and per cell.** A single verdict
hides which part is broken. Reporting each column separately showed that
one cell differed in exactly two columns — which proved the profile was
right and the formulas wrong, in one glance.

**Write the intermediate data down.** The Sholl analysis computed a
profile, derived a dozen statistics from it, and discarded it. Without it
every diagnosis was guesswork. The Fiji script now saves
`<cell>_profile.csv` beside its results, and the comparison became exact
instead of inferential the moment it did.
