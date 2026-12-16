#!/usr/bin/env python3
"""Sholl analysis in numpy, aimed at the numbers SNT already produced.

This is step one of three, and the only step worth attempting until it is
settled: the intersection PROFILE. Every figure the Fiji script reports --
the sums and means, the regressions, the polynomial fit and its critical
radius -- is computed from that profile, so if the profile is wrong
nothing downstream can be right, and if it is right the rest is ordinary
arithmetic on a list of numbers.

What the Fiji script does, and what this reproduces:

  centre       the soma mask's centre of mass, ROUNDED to a whole pixel
  start radius sqrt(soma area / pi) -- the radius of a circle of the same
               area as the soma, not a measured radius
  step         the step given, or one pixel when that is zero
  end radius   the furthest corner of the mask's bounding box from the
               centre. The script sets this deliberately rather than using
               SNT's maxPossibleRadius(), which reaches the image corners
               and makes the parser crawl
  counting     at each radius, the foreground pixels lying on that circle,
               grouped so that neighbouring pixels count once

The last line is the part that cannot be read off the Jython, because it
happens inside SNT. Two choices are open to interpretation -- how the
circle is rasterised, and when two lit pixels on it count as one crossing
rather than two -- so both are parameters here and
`tools/compare_sholl.py` reports which combination reproduces a CSV
instead of assuming one.

Not attempted yet: the semi-log and log-log regressions, and the
polynomial fit with its critical value and radius. Those depend on SNT's
own best-degree search, which has its own acceptance criteria, and there
is no point reproducing them against a profile that has not been checked.
"""

import math

import numpy as np


def _java_round(value):
    """`Math.round` and Jython 2.7's `round`, which are not Python 3's.

    Both round a half AWAY FROM ZERO; Python 3 rounds a half to EVEN. The
    two differ on exactly the values that matter here. `getSomaCentroid`
    does `int(round(stats.xCenterOfMass))`, and ImageJ's centre of mass is
    the mean index plus half a pixel -- so whenever a soma's mean index is
    a whole number the argument is exactly k + 0.5, and Python 3 rounds it
    down on every EVEN k while Jython rounds it up on all of them. The
    circles then sit a pixel off on a subset of cells, which is the same
    class of fault as the calibrated round trip below and shows up on the
    same columns.
    """
    return int(math.floor(float(value) + 0.5))


def soma_centre_and_start(soma_mask, pixel_size):
    """Where the circles are centred, and the radius they start at.

    The centre is rounded to a whole pixel, as the Jython rounds it. The
    start radius is that of a disc of the same area as the soma, which is
    not the same as the soma's own radius and will differ from it on
    anything non-circular.
    """
    fg = np.asarray(soma_mask) > 0
    n = int(fg.sum())
    if n == 0:
        return None, 0.0, 0.0
    ys, xs = np.nonzero(fg)
    # ImageJ puts a pixel's centre at x + 0.5, so the centre of mass it
    # reports -- which getSomaCentroid rounds -- is half a pixel above the
    # mean index. Rounding the mean itself lands a pixel short whenever the
    # fractional part is below a half, which shifts every circle and so the
    # whole profile. On the four cells checked it was wrong for exactly the
    # three whose profiles disagreed, and right for the one that matched.
    cx = _java_round(float(xs.mean()) + 0.5)
    cy = _java_round(float(ys.mean()) + 0.5)

    # And then the centre makes a round trip that loses pixels. The script
    # hands SNT a CALIBRATED centre, `cx * pixelSize`, and SNT converts it
    # back with
    #
    #     xc = (int) center.rawX(cal);        // ImageParser line 221
    #
    # which divides by the same pixel size and CASTS -- truncation, not
    # rounding. In IEEE 754 that division does not always return the
    # integer it started from:
    #
    #     204 * 0.104 = 21.215999999999998, / 0.104 = 203.99999999999997
    #
    # so x comes back as 203, while 260 survives as 260 exactly. The
    # circles are centred one pixel to the left of the centroid, on some
    # cells, in one axis, depending only on how the arithmetic falls. On
    # 187 real cells this moved about a quarter of the profiles, and it is
    # invisible in the start radius, which comes from the soma AREA and
    # matches whatever the centre does.
    cx = int(cx * pixel_size / pixel_size)
    cy = int(cy * pixel_size / pixel_size)

    area_um2 = n * (pixel_size ** 2)
    return (cx, cy), math.sqrt(area_um2 / math.pi), area_um2


def end_radius(cell_mask, centre, pixel_size):
    """Furthest bounding-box corner from the centre, in calibrated units."""
    fg = np.asarray(cell_mask) > 0
    if not fg.any():
        return 0.0
    ys, xs = np.nonzero(fg)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cx, cy = centre
    corners = ((x0, y0), (x1, y0), (x0, y1), (x1, y1))
    return max(math.hypot(bx - cx, by - cy) for bx, by in corners) * pixel_size


def snt_circumference(cx, cy, radius, h, w, bounds=None):
    """The ring SNT walks, in SNT's order.

    Ported from ImageParser.getCircumferencePoints. It is not Bresenham:
    one octant is walked by comparing the error of stepping right against
    the error of stepping down, then mirrored eight ways. The array is
    sized radius+1 and the walk usually ends early, so the unfilled slots
    stay at (0, 0) and are mirrored too -- which is why the filter below
    drops every r-th index rather than deduplicating by coordinate. All of
    that is reproduced rather than tidied, because tidying it would change
    which pixels are sampled.
    """
    r = radius + 1
    data = [[0, 0] for _ in range(r)]
    x, y, err, i = 0, radius, 0, 0
    while True:
        if i < r:
            data[i][0], data[i][1] = x, y
        i += 1
        err_r = err + 2 * x + 1
        err_d = err - 2 * y + 1
        if abs(err_d) < abs(err_r):
            y -= 1
            err = err_d
        else:
            x += 1
            err = err_r
        if not x <= y:
            break

    pts = [[0, 0] for _ in range(r * 8)]
    for i in range(r):
        x, y = data[i]
        pts[i] = [x + cx, y + cy]
        pts[r * 4 - i - 1] = [x + cx, -y + cy]
        pts[r * 8 - i - 1] = [-x + cx, y + cy]
        pts[r * 4 + i] = [-x + cx, -y + cy]
        pts[r * 2 - i - 1] = [y + cx, x + cy]
        pts[r * 2 + i] = [y + cx, -x + cy]
        pts[r * 6 + i] = [-y + cx, x + cy]
        pts[r * 6 - i - 1] = [-y + cx, -x + cy]

    # SNT does not test the image, it tests a box: minX/maxX/minY/maxY, set
    # once from the LAST radius as xc +/- round(r_last / voxelSize), clipped
    # to the image. The per-circle radius is round(r / voxelSize + 0.5), so
    # the outermost circle can reach one pixel past that box, and the points
    # that do are dropped. Testing the image instead keeps them, which is
    # why this profile ran a step long on some cells.
    if bounds is None:
        min_x, max_x, min_y, max_y = 0, w - 1, 0, h - 1
    else:
        min_x, max_x, min_y, max_y = bounds
    out = []
    for i, (px, py) in enumerate(pts):
        if (i + 1) % r != 0 and min_x <= px <= max_x and min_y <= py <= max_y:
            out.append((px, py))
    return out


_STAIR = (
    # Each clause: indices that must be lit, indices that must be dark, in
    # the 8-neighbour order ImageParser2D builds:
    #   0 (x-1,y+1)  1 (x,y+1)  2 (x+1,y+1)
    #   3 (x-1,y)               4 (x+1,y)
    #   5 (x-1,y-1)  6 (x,y-1)  7 (x+1,y-1)
    ((0, 1, 3), (4, 6, 7)),
    ((1, 2, 4), (3, 5, 6)),
    ((4, 6, 7), (0, 1, 3)),
    ((3, 5, 6), (1, 2, 4)),
)

_NEIGH = ((-1, 1), (0, 1), (1, 1), (-1, 0), (1, 0), (-1, -1), (0, -1), (1, -1))


def is_stair(fg, x, y):
    """One of the four diagonal staircase patterns SNT treats as an artifact.

    A lone lit pixel on the ring that sits on a diagonal edge is an artifact
    of rasterising that edge, not a crossing, so SNT drops it. Leaving this
    out is what made the port count one too many at most radii.
    """
    h, w = fg.shape
    px = []
    for dx, dy in _NEIGH:
        nx, ny = x + dx, y + dy
        px.append(bool(fg[ny, nx]) if (0 <= nx < w and 0 <= ny < h) else False)
    for lit, dark in _STAIR:
        if all(px[i] for i in lit) and not any(px[i] for i in dark):
            return True
    return False


def count_intersections(fg, cx, cy, r_px, how='snt', group='8',
                        spike_suppression=True, bounds=None):
    """How many separate times the cell crosses one circle.

    This follows groupPositionsLegacy line by line rather than taking the
    number of connected components, because the two are not the same.

    SNT keeps a set of surviving indices and removes one each time it
    merges a pair. That does give the component count -- but afterwards it
    compares the FIRST and LAST lit points in ring order and, if they are
    adjacent, removes index 0 again, whether or not the merge loop had
    already joined them. When it had, the count drops by one more than the
    geometry warrants. Whether that happens depends on the mask being lit
    where the ring's walk begins and ends, which is why it shows on some
    cells and not others.

    Then any group of a single pixel sitting on a diagonal staircase is
    dropped as a rasterisation artifact.

    Reproducing a double-decrement is not an endorsement of it. The numbers
    in the CSVs were produced this way, and a port that quietly fixes it
    would disagree with every figure already published from this software.
    """
    h, w = fg.shape
    radius = int(r_px) if isinstance(r_px, int) else _java_round(r_px)
    if radius < 1:
        return 0
    ring = snt_circumference(cx, cy, radius, h, w, bounds)
    pts = [(px, py) for px, py in ring if fg[py, px]]
    n = len(pts)
    if n == 0:
        return 0
    if group == 'none':
        return n

    reach = {'8': 1, '4': 1, 'r2': 2, 'r3': 3, 'r4': 4}.get(group, 1)

    def near(a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        if group == '4':
            return dx + dy <= 1
        return max(dx, dy) <= reach

    grouping = list(range(1, n + 1))
    positions = set(range(n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if near(pts[i], pts[j]) and grouping[i] != grouping[j]:
                source, target = grouping[i], grouping[j]
                for k in range(n):
                    if grouping[k] == target:
                        grouping[k] = source
                positions.discard(j)

    # The seam check, exactly as written: unconditional on already merged.
    if n > 1 and near(pts[0], pts[n - 1]):
        positions.discard(0)

    if spike_suppression:
        counts = {}
        for g in grouping:
            counts[g] = counts.get(g, 0) + 1
        for i in range(n):
            if counts[grouping[i]] != 1:
                continue
            if is_stair(fg, pts[i][0], pts[i][1]):
                positions.discard(i)

    return len(positions)


def profile(cell_mask, soma_mask, pixel_size, step_um=0.0,
            how='snt', group='8', spike=True):
    """Radii in microns and the intersection count at each.

    Returns (radii, counts, start_radius, soma_area). Radii that no part of
    the cell reaches are kept here; SNT drops the leading and trailing
    zeros with trimZeroCounts() before computing anything, which
    `linear_stats` does.
    """
    fg = np.asarray(cell_mask) > 0
    centre, start_rad, soma_area = soma_centre_and_start(soma_mask, pixel_size)
    if centre is None or not fg.any():
        return np.array([]), np.array([]), 0.0, 0.0
    step = step_um if step_um > 0 else pixel_size
    end_rad = end_radius(fg, centre, pixel_size)
    if end_rad <= start_rad or step <= 0:
        return np.array([]), np.array([]), start_rad, soma_area

    n = int((end_rad - start_rad) / step)
    radii = start_rad + np.arange(n + 1) * step
    cx, cy = centre
    # SNT: intRadius = round(radius / voxelSize + nSpans / 2), and nSpans is
    # clamped to at least 1, so a half pixel is added before rounding even
    # when no span was asked for. Rounding the plain ratio, as this did,
    # lands a pixel short on about half the radii.
    # The box SNT samples within, fixed by the last radius before any
    # circle is drawn.
    h_, w_ = fg.shape
    max_radius = _java_round(radii[-1] / pixel_size)
    bounds = (max(cx - max_radius, 0), min(cx + max_radius, w_ - 1),
              max(cy - max_radius, 0), min(cy + max_radius, h_ - 1))
    counts = np.array([
        count_intersections(fg, cx, cy,
                            _java_round(r / pixel_size + 0.5),
                            how, group, spike, bounds)
        for r in radii], dtype=np.int64)
    return radii, counts, start_rad, soma_area


def trim_zero_counts(radii, counts):
    """SNT's `Profile.trimZeroCounts`: drop EVERY radius whose count is zero.

        profile.removeIf(entry -> entry.radius == 0 || entry.count == 0);

    The name says trim and the method filters. It does not shorten the
    profile at the ends, it deletes every zero wherever it sits, so the
    radii that survive are not an arithmetic run and a profile can have
    holes in the middle. Reading it as "trim the ends" leaves the interior
    zeros in, and every statistic that divides by the number of entries --
    the mean, the median, the skewness, the kurtosis, the centroid, the
    regressions -- then comes out low, by exactly the fraction of radii
    that should not have been there.

    Confirmed against SNT's own exported profiles: of nine, none contains
    a single zero count, and one spans 100 radius slots in 98 rows.

    The Fiji script calls this before anything reads the profile, so the
    CSV it exports is already filtered.
    """
    radii = np.asarray(radii, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    keep = counts != 0
    return radii[keep], counts[keep]


def linear_stats(radii, counts):
    """The profile statistics that need nothing but the profile.

    SNT trims leading and trailing zero counts first; everything here is
    computed on what is left. The regressions and the polynomial fit are
    deliberately absent -- see the module docstring.
    """
    r, c = trim_zero_counts(radii, counts)
    if len(c) == 0:
        return {}

    total = float(c.sum())
    mean = float(c.mean())
    # The count at the first radius of the trimmed profile. SNT allows this
    # to be set explicitly and otherwise infers it this way; the Fiji script
    # never sets it.
    primary = float(c[0])
    out = {
        'primary_branches': primary,
        'ramification_index_sampled': (float(c.max()) / primary
                                       if primary else float('nan')),
        'sum_of_intersections': total,
        'mean_of_intersections': mean,
        'median_of_intersections': float(np.median(c)),
        'max_intersections': float(c.max()),
        'max_intersection_radius': float(r[int(np.argmax(c))]),
        'intersecting_radii': int(np.count_nonzero(c)),
        # The outermost radius still in the profile. Since every zero has
        # been removed, that is simply its last entry.
        'enclosing_radius': float(r[-1]) if len(r) else 0.0,
    }
    # Centroid of the profile, treating it as a set of (radius, count)
    # points rather than a weighted mean -- which is what SNT's centroid is.
    out['centroid_radius'] = float(r.mean())
    out['centroid_value'] = mean
    # SNT computes these with Apache Commons Math's Skewness and Kurtosis,
    # which are the bias-corrected SAMPLE statistics -- a sample standard
    # deviation and an n-dependent factor on each. The population moments
    # used here before are a different quantity, close enough to look like
    # a profile mismatch: on a cell whose profile matched SNT exactly, they
    # gave 0.308475 and -0.416354 against SNT's 0.312265 and -0.383650.
    # These formulas reproduce both to six decimals.
    nn = len(c)
    sd = float(c.std(ddof=1)) if nn > 1 else 0.0
    if sd > 0 and nn > 2:
        d3 = float((((c - mean) ** 3).sum()))
        out['skewness_sampled'] = (nn / ((nn - 1.0) * (nn - 2.0))
                                   * d3 / sd ** 3)
    if sd > 0 and nn > 3:
        d4 = float((((c - mean) ** 4).sum()))
        out['kurtosis_sampled'] = (
            nn * (nn + 1.0) / ((nn - 1.0) * (nn - 2.0) * (nn - 3.0))
            * d4 / sd ** 4
            - 3.0 * (nn - 1.0) ** 2 / ((nn - 2.0) * (nn - 3.0)))
    return out


def _apache_percentile(values, p):
    """Apache Commons Math's default percentile, which is not numpy's.

    StatUtils.percentile uses the legacy estimation type: the position is
    p * (n + 1) / 100, clamped to the ends, and linearly interpolated
    between the two neighbouring order statistics. numpy's default is a
    different convention and gives a different cut on most arrays.
    """
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if n == 0:
        return float('nan')
    if n == 1:
        return xs[0]
    pos = p * (n + 1) / 100.0
    if pos < 1:
        return xs[0]
    if pos >= n:
        return xs[-1]
    lower = xs[int(pos) - 1]
    upper = xs[int(pos)]
    return lower + (pos - int(pos)) * (upper - lower)


def _index_of_floor(arr, value):
    """SNT's getIndex: the first index holding the largest value <= `value`.

    It builds a sorted set, takes floor(value) from it, then scans the
    original array for that exact number -- so ties resolve to the first
    occurrence in array order, not in sorted order.
    """
    candidates = sorted({float(v) for v in arr if v == v})
    chosen = None
    for v in candidates:
        if v <= value:
            chosen = v
        else:
            break
    if chosen is None:
        return -1
    for i, v in enumerate(arr):
        if v == chosen:
            return i
    return -1


def _ols(xs, ys):
    """Slope and intercept, as Apache's SimpleRegression computes them."""
    pts = [(x, y) for x, y in zip(xs, ys)
           if x == x and y == y and abs(x) != float('inf')
           and abs(y) != float('inf')]
    n = len(pts)
    if n < 2:
        return float('nan'), float('nan')
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    mx, my = sx / n, sy / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    if sxx == 0:
        return float('nan'), float('nan')
    slope = sxy / sxx
    return slope, my - slope * mx


def normalized_stats(radii, counts, percentile=None):
    """The semi-log and log-log regressions SNT reports.

    The ordinate is log(intersections / area of the circle) -- area
    normalisation, which is what the Fiji script asks for. A radius with no
    intersections has no logarithm, so it drops out of both fits.

    The abscissa is the radius for semi-log and its logarithm for log-log.
    Both are ordinary least squares.

    With `percentile` set to (10, 90), the fit is restricted the way
    restrictRegToPercentile does it: take those percentiles OF THE
    ABSCISSA, find the index of the largest abscissa at or below each, and
    keep the points between those two indices. The percentile is Apache's
    legacy convention rather than numpy's, which puts the cut elsewhere on
    most profiles.
    """
    r, c = trim_zero_counts(radii, counts)
    if len(c) == 0:
        return {}

    with np.errstate(divide='ignore', invalid='ignore'):
        area = math.pi * r * r
        y = np.where((area > 0) & (c > 0), np.log(np.divide(c, area,
                     out=np.full_like(c, np.nan), where=(area > 0))), np.nan)
        x_log = np.where(r > 0, np.log(np.where(r > 0, r, 1.0)), np.nan)

    out = {}
    for name, xs in (('semi_log', r), ('log_log', x_log)):
        if percentile is None:
            slope, intercept = _ols(xs, y)
        else:
            p1, p2 = percentile
            x1 = _apache_percentile(xs, p1)
            x2 = _apache_percentile(xs, p2)
            i1 = _index_of_floor(list(xs), x1)
            i2 = _index_of_floor(list(xs), x2)
            if i1 < 0 or i2 < 0 or i2 < i1:
                slope, intercept = float('nan'), float('nan')
            else:
                slope, intercept = _ols(xs[i1:i2 + 1], y[i1:i2 + 1])
        suffix = '_p10_p90' if percentile is not None else ''
        out['regression_coeff_' + name + suffix] = slope
        out['regression_intercept_' + name + suffix] = intercept
    return out


def _ks_sum(t, tolerance=1e-20, max_iter=1000000):
    """Apache's ksSum, the Kolmogorov distribution it uses for large samples."""
    if t == 0.0:
        return 0.0
    x = -2.0 * t * t
    sign = -1
    i = 1
    partial = 0.5
    delta = 1.0
    while delta > tolerance and i < max_iter:
        delta = math.exp(x * i * i)
        partial += sign * delta
        sign *= -1
        i += 1
    return partial * 2.0


def _ks_two_sample_p(a, b):
    """Two-sample K-S p-value, the way Apache computes it here.

    With profiles of a hundred radii or more the product of the two sample
    sizes is far above Apache's exact-test cutoff, so it takes the
    asymptotic route: the statistic scaled by sqrt(nm / (n + m)), through
    the Kolmogorov distribution.
    """
    x = np.sort(np.asarray(a, dtype=np.float64))
    y = np.sort(np.asarray(b, dtype=np.float64))
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return float('nan')
    allv = np.concatenate([x, y])
    cdf_x = np.searchsorted(x, allv, side='right') / float(n)
    cdf_y = np.searchsorted(y, allv, side='right') / float(m)
    d = float(np.max(np.abs(cdf_x - cdf_y)))
    t = d * math.sqrt((n * m) / float(n + m))
    return 1.0 - _ks_sum(t)


def _polyfit(radii, counts, degree):
    """The polynomial Apache's PolynomialCurveFitter arrives at.

    Not a least-squares solve. SNT fits through
    LevenbergMarquardtOptimizer from a start of all zeros, and at degree
    twenty and above over a few microns of radius that is a different
    answer: the trust region, bounded by Apache's initialStepBoundFactor
    of 100, never reaches the enormous coefficients an exact solve finds.
    Fitting by decomposition picked degree 28 where SNT picked 22.

    mmps_ij/apache_lm.py is that optimizer, translated. Three details of
    how it is called matter as much as the optimizer itself:

    - the parameters run constant first, as PolynomialFunction.Parametric
      orders them, so the jacobian columns ascend in power. The QR here
      pivots on column norms, so the order changes which column is
      eliminated first and therefore the answer.
    - the residual is target minus model, which is the sign Apache's
      evaluation uses.
    - the fit is evaluated by Horner's method, as PolynomialFunction does,
      not as a dot product. With coefficients this large the two disagree
      in the last digits, and those digits are what the fourth moment
      sees.

    Degree 0 is special-cased to the mean, as SNT does.
    """
    if degree == 0:
        m = float(np.mean(counts))
        return np.array([m]), np.full(len(radii), m)
    from . import apache_lm
    V = np.vander(radii, degree + 1, increasing=True)
    coef_asc = apache_lm.optimize(lambda q: counts - V @ q,
                                  lambda q: V,
                                  np.zeros(degree + 1))
    fitted = _horner(coef_asc, radii)
    # The rest of this module works in numpy's descending order.
    return coef_asc[::-1].copy(), fitted


def _horner(coef_asc, xs):
    """Evaluate as PolynomialFunction.value does, lowest power outward."""
    out = np.zeros_like(np.asarray(xs, dtype=np.float64))
    for i in range(len(coef_asc) - 1, -1, -1):
        out = out * xs + coef_asc[i]
    return out


def _r_squared(counts, fitted):
    ss_res = float(np.sum((counts - fitted) ** 2))
    ss_tot = float(np.sum((counts - np.mean(counts)) ** 2))
    if ss_tot == 0:
        return float('nan')
    return 1.0 - ss_res / ss_tot


def polynomial_stats(radii, counts, from_degree=1, to_degree=30,
                     min_r_squared=0.7, pvalue=0.05,
                     lower=0.0, upper=100.0, step=None):
    """The polynomial fit SNT settles on, and what it reports from it.

    findBestFit walks the degrees in order, fitting each and discarding it
    unless the ADJUSTED R squared clears the threshold -- adjusted with
    p = degree - 1, which is SNT's choice and not the usual p = degree --
    and unless a two-sample K-S test between the sampled and fitted counts
    gives at least the p-value asked for. Among what survives it keeps the
    highest adjusted R squared.

    The critical value and radius come from the maxima of the fitted
    polynomial: roots of its derivative inside the bounds, kept only where
    the function is higher than one step either side, then averaged.
    """
    radii = np.asarray(radii, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    r, c = trim_zero_counts(radii, counts)
    if len(c) == 0:
        return {}
    n = len(r)
    if n < 3:
        return {}
    if step is None:
        step = float(r[1] - r[0]) if n > 1 else 0.0

    best_deg, best_r2, best_coef, best_fit = -1, 0.0, None, None
    first = min(from_degree, n - 1)
    last = min(to_degree, n - 1)
    for deg in range(first, last + 1):
        try:
            coef, fitted = _polyfit(r, c, deg)
        except Exception:
            continue
        if not np.all(np.isfinite(fitted)):
            continue
        p = deg - 1
        rsq = _r_squared(c, fitted)
        if n - p - 1 != 0:
            rsq = rsq - (1 - rsq) * (p / float(n - p - 1))
        else:
            rsq = float('nan')
        if not (rsq == rsq) or rsq < min_r_squared:
            continue
        if pvalue > 0 and _ks_two_sample_p(c, fitted) < pvalue:
            continue
        if rsq > min_r_squared and rsq > best_r2:
            best_r2, best_deg, best_coef, best_fit = rsq, deg, coef, fitted

    if best_deg == -1:
        return {'polynomial_degree': -1}

    out = {'polynomial_degree': best_deg,
           'mean_value': float(np.mean(best_fit))}
    primary = float(best_fit[0])
    out['ramification_index_fit'] = (float(np.max(best_fit)) / primary
                                     if primary else float('nan'))
    nn = len(best_fit)
    mean = float(np.mean(best_fit))
    sd = float(np.std(best_fit, ddof=1)) if nn > 1 else 0.0
    if sd > 0 and nn > 3:
        d4 = float(np.sum((best_fit - mean) ** 4))
        out['kurtosis_fit'] = (
            nn * (nn + 1.0) / ((nn - 1.0) * (nn - 2.0) * (nn - 3.0))
            * d4 / sd ** 4
            - 3.0 * (nn - 1.0) ** 2 / ((nn - 2.0) * (nn - 3.0)))

    # Maxima of the fit: roots of the derivative inside the bounds that are
    # higher than one step either side.
    deriv = np.polyder(best_coef)
    try:
        roots = np.roots(deriv)
    except Exception:
        roots = np.array([])
    xs, ys = [], []
    for root in roots:
        x = float(np.real(root))
        if x < lower or x > upper:
            continue
        y = float(np.polyval(best_coef, x))
        if (y > float(np.polyval(best_coef, x - step))
                and y > float(np.polyval(best_coef, x + step))):
            xs.append(x)
            ys.append(y)
    out['critical_value'] = float(np.mean(ys)) if ys else float('nan')
    out['critical_radius'] = float(np.mean(xs)) if xs else float('nan')
    return out
