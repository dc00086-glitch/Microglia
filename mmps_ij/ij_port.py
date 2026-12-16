#!/usr/bin/env python3
"""Fiji's fractal, lacunarity and convex-hull measures, in numpy.

These three are ported rather than reimplemented. Every constant, every
loop bound and every formula follows the Jython that MMPS writes out for
Fiji, because the point is to reproduce the numbers already in your CSVs,
not to compute a defensible fractal dimension from scratch. Where the
Jython does something arguably wrong -- counting empty boxes in the
lacunarity mean, say -- this does the same thing.

The Jython for these two is plain Python arithmetic with no ImageJ call in
the hot loop, so `tools/test_ij_port.py` runs the original source directly
and checks this file agrees with it to the last decimal.

The hull is the one place that needed thought. The Jython asks ImageJ for
`ThresholdToSelection(...).getConvexHull()`, which hulls the traced outline
POLYGON -- whose vertices sit on pixel corners -- and only falls back to a
Graham scan over pixel CENTRES when that fails. The two differ by up to a
pixel. The convex hull of a union of unit squares is the convex hull of
their corners, so hulling all four corners of every foreground pixel
reproduces the polygon the plugin measures.

Measured against 187 cells that had been through Fiji, every column here
reproduces the CSV exactly: the pixel-corner hull is the convention those
files were written with, and clockwise is the order its vertices are in.
Both were settled by comparison rather than assumed; `tools/compare_ij.py`
is what settled them and is how to settle them again on another dataset.
"""

import math

import numpy as np


def box_sizes(h, w):
    """The scales the Jython counts at: powers of two, plus the midpoints."""
    max_dim = min(w, h)
    sizes = []
    s = 2
    while s <= max_dim // 2:
        sizes.append(s)
        s *= 2
    extra = []
    for i in range(len(sizes) - 1):
        mid = int(round((sizes[i] + sizes[i + 1]) / 2.0))
        if mid not in sizes:
            extra.append(mid)
    return sorted(set(sizes + extra))


def fractal_metrics(mask, pixel_size):
    """Box-counting dimension and lacunarity, as the Fiji script computes them.

    Returns None where the Jython returns None: an empty mask, or fewer than
    three usable scales.
    """
    fg = np.asarray(mask) > 0
    h, w = fg.shape
    total_fg = int(fg.sum())
    if total_fg == 0:
        return None

    sizes = box_sizes(h, w)
    if len(sizes) < 3:
        return None

    counts_i = fg.astype(np.int64)
    log_inv_s, log_n, lacunarities = [], [], []

    for s in sizes:
        # reduceat with a step gives exactly the Jython's grid, including the
        # part-width boxes at the right and bottom edges that min(s, h - by)
        # produces.
        rows = np.arange(0, h, s)
        cols = np.arange(0, w, s)
        counts = np.add.reduceat(
            np.add.reduceat(counts_i, rows, axis=0), cols, axis=1)
        n_boxes = int(np.count_nonzero(counts))
        if n_boxes == 0:
            continue
        log_inv_s.append(math.log(1.0 / s))
        log_n.append(math.log(n_boxes))
        # The mean is over EVERY box, empty ones included -- which is what
        # makes this lacunarity depend on how much blank frame surrounds the
        # cell. Kept because the CSVs were produced that way.
        flat = counts.ravel().astype(np.float64)
        mean_c = flat.mean()
        if mean_c > 0:
            var_c = ((flat - mean_c) ** 2).mean()
            lacunarities.append(var_c / (mean_c ** 2) + 1.0)
        else:
            lacunarities.append(float('nan'))

    if len(log_inv_s) < 3:
        return None

    n = len(log_inv_s)
    sx = float(np.sum(log_inv_s))
    sy = float(np.sum(log_n))
    sxx = float(np.sum(np.asarray(log_inv_s) ** 2))
    sxy = float(np.sum(np.asarray(log_inv_s) * np.asarray(log_n)))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        fractal_dim = float('nan')
        r_squared = float('nan')
    else:
        fractal_dim = (n * sxy - sx * sy) / denom
        intercept = (sy - fractal_dim * sx) / n
        y_mean = sy / n
        ss_tot = float(np.sum((np.asarray(log_n) - y_mean) ** 2))
        pred = fractal_dim * np.asarray(log_inv_s) + intercept
        ss_res = float(np.sum((np.asarray(log_n) - pred) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')

    valid = [x for x in lacunarities if x == x]
    avg_lac = sum(valid) / len(valid) if valid else float('nan')

    out = {
        'fractal_dimension': fractal_dim,
        'fractal_r_squared': r_squared,
        'fractal_lacunarity_mean': avg_lac,
        'fractal_num_scales': len(sizes),
        'fractal_foreground_pixels': total_fg,
        'fractal_foreground_area_um2': total_fg * (pixel_size ** 2),
    }
    if len(lacunarities) >= 2:
        out['fractal_lacunarity_small'] = lacunarities[0]
        out['fractal_lacunarity_large'] = lacunarities[-1]
    return out


def _pixel_corner_hull(fg, order='cw'):
    """Convex hull of the union of the foreground pixel squares.

    ImageJ measures the hull of the traced outline, whose vertices lie on
    pixel corners rather than pixel centres. A union of unit squares has the
    same hull as the set of their corners, so taking all four corners of
    every foreground pixel gives the same polygon without tracing anything.

    Only boundary pixels can contribute a hull vertex, so the interior is
    dropped first; on a real mask that is most of the pixels.
    """
    from scipy import ndimage as ndi
    if not fg.any():
        return None
    interior = ndi.binary_erosion(
        fg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool),
        border_value=0)
    edge = fg & ~interior
    ys, xs = np.nonzero(edge)
    if xs.size == 0:
        return None
    pts = np.concatenate([
        np.stack([xs, ys], 1),
        np.stack([xs + 1, ys], 1),
        np.stack([xs, ys + 1], 1),
        np.stack([xs + 1, ys + 1], 1),
    ]).astype(np.float64)
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        return None
    try:
        from scipy.spatial import ConvexHull
        hull = pts[ConvexHull(pts).vertices]
    except Exception:
        hull = _graham(pts)
    if order == 'raw':
        return hull
    return _imagej_order(hull, clockwise=(order == 'cw'))


def _imagej_order(hull, clockwise=True):
    """List hull vertices the way ImageJ lists them.

    This matters for exactly one quantity. The span ratio divides the
    longest distance between two hull vertices by the width measured at
    right angles to THAT pair, and the longest distance is often achieved
    by more than one pair: hull vertices sit on integer pixel corners, so
    squared distances are integers and exact ties are common -- about one
    hull in two hundred, which is the rate at which this column disagreed
    on real data. The winner is then decided purely by which pair the scan
    reaches first, that is, by the order the vertices are in.

    ImageJ's hull starts at the topmost vertex, leftmost among any that tie,
    and winds clockwise in image coordinates. Confirmed against 187 real
    cells: clockwise reproduces every span ratio, the other two orderings
    miss the one cell in that set whose longest diameter is tied.
    """
    if hull is None or len(hull) < 3:
        return hull
    h = np.asarray(hull, dtype=np.float64)
    cx, cy = h[:, 0].mean(), h[:, 1].mean()
    ang = np.arctan2(h[:, 1] - cy, h[:, 0] - cx)
    order = np.argsort(ang)          # counter-clockwise with y pointing down
    if clockwise:
        order = order[::-1]
    h = h[order]
    # Rotate so the topmost-then-leftmost vertex comes first.
    start = int(np.lexsort((h[:, 0], h[:, 1]))[0])
    return np.roll(h, -start, axis=0)


def _graham(points):
    """Graham scan, matching the Jython's fallback exactly."""
    pts = sorted({(float(a), float(b)) for a, b in points})
    if len(pts) <= 1:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def hull_metrics(mask, pixel_size, corners=True, order='cw'):
    """Convex-hull measures, as the Fiji script reports them.

    corners=True reproduces ImageJ's ROI hull (vertices on pixel corners).
    corners=False reproduces the Jython's Graham-scan fallback over pixel
    centres, which is what you get when ThresholdToSelection fails.
    """
    fg = np.asarray(mask) > 0
    total_fg = int(fg.sum())
    if total_fg == 0:
        return None

    if corners:
        hull = _pixel_corner_hull(fg, order=order)
    else:
        from scipy import ndimage as ndi
        interior = ndi.binary_erosion(
            fg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool),
            border_value=0)
        ys, xs = np.nonzero(fg & ~interior)
        hull = _graham(np.stack([xs, ys], 1).astype(np.float64)) \
            if xs.size >= 3 else None
    if hull is None or len(hull) < 3:
        return None

    hx, hy = hull[:, 0], hull[:, 1]
    nxt = np.roll(np.arange(len(hull)), -1)
    area = abs(float(np.sum(hx * hy[nxt] - hx[nxt] * hy))) / 2.0
    if area == 0:
        return None
    perim = float(np.sum(np.hypot(hx[nxt] - hx, hy[nxt] - hy)))
    circ = 4.0 * math.pi * area / (perim * perim) if perim > 0 else float('nan')

    # Scanned the way the Jython scans it: i outer, j from i+1, and a
    # STRICTLY greater test, so a tie keeps the earlier pair. Vectorising
    # this resolved ties by flattened-array order instead, which picks a
    # different axis when two vertex pairs are the same distance apart --
    # the span is then identical but the perpendicular width measured
    # against it is not, and only the ratio moves.
    max_span, i, j = 0.0, 0, 0
    for ii in range(len(hull)):
        for jj in range(ii + 1, len(hull)):
            dx = hx[jj] - hx[ii]
            dy = hy[jj] - hy[ii]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist > max_span:
                max_span, i, j = dist, ii, jj
    max_span = float(max_span)
    if max_span > 0:
        ax_dx, ax_dy = hx[j] - hx[i], hy[j] - hy[i]
        ax_len = math.hypot(ax_dx, ax_dy)
        perp_x, perp_y = -ax_dy / ax_len, ax_dx / ax_len
        proj = (hx - hx[i]) * perp_x + (hy - hy[i]) * perp_y
        perp_w = float(proj.max() - proj.min())
        span_ratio = max_span / perp_w if perp_w > 0 else float('nan')
    else:
        span_ratio = float('nan')

    return {
        'hull_area_px': area,
        'hull_area_um2': area * pixel_size * pixel_size,
        'hull_perimeter_px': perim,
        'hull_perimeter_um': perim * pixel_size,
        'hull_circularity': circ,
        'hull_density': total_fg / area,
        'hull_max_span_px': max_span,
        'hull_max_span_um': max_span * pixel_size,
        'hull_span_ratio': span_ratio,
    }
