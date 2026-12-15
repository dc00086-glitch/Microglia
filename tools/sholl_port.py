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
    cx = int(round(float(xs.mean())))
    cy = int(round(float(ys.mean())))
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


def circle_points(cx, cy, r, how='midpoint'):
    """Integer pixel positions lying on a circle of radius r pixels.

    'midpoint' is Bresenham's circle with the usual eight-fold symmetry,
    which is what SNT's ShollUtils does. 'angular' walks the circumference
    in steps of about one pixel instead; it lands on a slightly different
    set on some radii, which is why it is here to compare against.
    """
    r = int(round(r))
    if r <= 0:
        return np.array([[cx, cy]], dtype=np.int64)

    if how == 'angular':
        n = max(int(round(2 * math.pi * r)), 8)
        th = np.arange(n) * (2 * math.pi / n)
        pts = np.stack([np.round(cx + r * np.cos(th)).astype(np.int64),
                        np.round(cy + r * np.sin(th)).astype(np.int64)], 1)
        return np.unique(pts, axis=0)

    pts = []
    x, y, d = r, 0, 1 - r
    while x >= y:
        for sx, sy in ((x, y), (y, x), (-y, x), (-x, y),
                       (-x, -y), (-y, -x), (y, -x), (x, -y)):
            pts.append((cx + sx, cy + sy))
        y += 1
        if d < 0:
            d += 2 * y + 1
        else:
            x -= 1
            d += 2 * (y - x) + 1
    return np.unique(np.asarray(pts, dtype=np.int64), axis=0)


def count_intersections(fg, cx, cy, r_px, how='midpoint', group='8'):
    """How many separate times the cell crosses one circle.

    A process is several pixels wide where it meets the circle, so the lit
    pixels have to be grouped or every crossing is counted several times.
    'group' chooses how close two lit pixels must be to count as one
    crossing: '8' for touching including diagonally, '4' for touching
    edge-on only, 'r2'/'r3'/'r4' for a gap of up to that many pixels, and
    'none' to count every lit pixel separately.
    """
    pts = circle_points(cx, cy, r_px, how)
    h, w = fg.shape
    ok = ((pts[:, 0] >= 0) & (pts[:, 0] < w)
          & (pts[:, 1] >= 0) & (pts[:, 1] < h))
    pts = pts[ok]
    if len(pts) == 0:
        return 0
    lit = pts[fg[pts[:, 1], pts[:, 0]]]
    if len(lit) == 0:
        return 0
    if group == 'none':
        return int(len(lit))

    # Union-find over the lit points alone -- the circle is a thin ring, so
    # there are few of them and this stays cheap even at large radii.
    #
    # How far apart two lit pixels can be and still count as one crossing is
    # the open question. Touching (reach 1) is the obvious reading and comes
    # out one group too many on most radii, which is what a merge rule wider
    # than touching would do. r2 and r3 are that, with the gap stated in
    # pixels.
    reach = {'8': 1, '4': 1, 'r2': 2, 'r3': 3, 'r4': 4}.get(group, 1)
    parent = list(range(len(lit)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    index = {(int(p[0]), int(p[1])): i for i, p in enumerate(lit)}
    for i, p in enumerate(lit):
        px, py = int(p[0]), int(p[1])
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                if dx == 0 and dy == 0:
                    continue
                if group == '4' and dx != 0 and dy != 0:
                    continue
                j = index.get((px + dx, py + dy))
                if j is not None:
                    union(i, j)
    return len({find(i) for i in range(len(lit))})


def profile(cell_mask, soma_mask, pixel_size, step_um=0.0,
            how='midpoint', group='8'):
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
    counts = np.array([
        count_intersections(fg, cx, cy, r / pixel_size, how, group)
        for r in radii], dtype=np.int64)
    return radii, counts, start_rad, soma_area


def linear_stats(radii, counts):
    """The profile statistics that need nothing but the profile.

    SNT trims leading and trailing zero counts first; everything here is
    computed on what is left. The regressions and the polynomial fit are
    deliberately absent -- see the module docstring.
    """
    radii = np.asarray(radii, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    nz = np.nonzero(counts)[0]
    if len(nz) == 0:
        return {}
    lo, hi = nz[0], nz[-1] + 1
    r, c = radii[lo:hi], counts[lo:hi]

    total = float(c.sum())
    mean = float(c.mean())
    out = {
        'sum_of_intersections': total,
        'mean_of_intersections': mean,
        'median_of_intersections': float(np.median(c)),
        'max_intersections': float(c.max()),
        'max_intersection_radius': float(r[int(np.argmax(c))]),
        'intersecting_radii': int(np.count_nonzero(c)),
        'enclosing_radius': float(r[int(nz[-1] - lo)]) if len(r) else 0.0,
    }
    # Centroid of the profile, treating it as a set of (radius, count)
    # points rather than a weighted mean -- which is what SNT's centroid is.
    out['centroid_radius'] = float(r.mean())
    out['centroid_value'] = mean
    sd = float(c.std(ddof=0))
    if sd > 0:
        out['skewness_sampled'] = float((((c - mean) / sd) ** 3).mean())
        out['kurtosis_sampled'] = float((((c - mean) / sd) ** 4).mean() - 3.0)
    return out
