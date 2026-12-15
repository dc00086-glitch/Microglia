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
| Sholl polynomial fit | **not matched** — see below | 3 of 4 cells agree there is no fit; the fourth disagrees on degree |
| skeleton (AnalyzeSkeleton graph measures) | not attempted | — |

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

**The polynomial fit** — this is the one part that is implemented and
does not match, and the reason is worth stating plainly.

`findBestFit(1, 30, 0.7, 0.05)` fits every degree from 1 to 30 and keeps
the one with the highest adjusted R squared that also passes a two-sample
K-S test. The search logic is ported and is not in doubt. What differs is
the fit underneath it: SNT uses Apache's `PolynomialCurveFitter`, which
is Levenberg-Marquardt in the raw coefficient basis, and this uses a
singular value decomposition.

At the degrees this search reaches — twenty and above, over a radius
range of a few microns — those are not the same computation. The
Vandermonde matrix is so ill-conditioned that the two solvers find
materially different coefficients, and the adjusted R squared differs
enough to change which degree wins. On the one cell where SNT produced a
fit, it chose degree 22 and this chooses 28; the four figures drawn from
the fit then differ by 0.2% to 13%.

Three proxies for Apache's numerics were tried and none reproduced it: a
scaled domain gives degree 30, rank-truncating the raw Vandermonde at
any threshold from 1e-16 to 1e-6 gives no acceptable fit at all, and the
plain raw basis gives 28. Tuning until 22 appears would be fitting a
parameter to the answer, which is the one mistake this port has already
made once.

Matching it means implementing Levenberg-Marquardt with Apache's default
convergence settings and its QR ranking threshold. That is a day's work
and fragile: it reproduces a number that is an artifact of a solver
rather than a property of the cell.

Worth knowing either way: a degree-22 polynomial over a hundred-odd
points is not a meaningful description of a Sholl profile, and the
degree it lands on is not stable under small changes to the data. If
these columns matter for an analysis, that is worth weighing before the
effort of matching them.

**The skeleton** — `AnalyzeSkeleton`'s branch, junction, endpoint, triple
and quadruple counts. The upstream thinning is Lee et al. 1994, which
scikit-image implements as `skeletonize(method='lee')`, so the work is
porting the graph analysis rather than matching a different skeleton.
ImageJ's `Set Measurements` perimeter and shape descriptors use their own
polygon tracing and would need the same treatment as the hull did.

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
