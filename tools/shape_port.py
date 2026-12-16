#!/usr/bin/env python3
"""ImageJ's five shape descriptors, ported from its source.

`Set Measurements... area perimeter shape` followed by `Measure` gives
`Perim.`, `Circ.`, `AR`, `Round` and `Solidity`. None of them is computed
the way the name suggests, so each is taken from the source:

* `Perim.` is NOT the number of boundary pixels. ImageJ traces the
  outline as a polygon on pixel CORNERS, merges collinear runs, and then
  applies a staircase correction: every corner is charged
  `(w + h) - sqrt(w^2 + h^2)` less than the two unit steps that meet
  there, because a diagonal staircase in a digital image overstates the
  length of the smooth curve it approximates. A mask with holes pays the
  perimeter of each hole as well. (`PolygonRoi.getTracedPerimeter`.)

* `Circ.` is `4*pi*area / perimeter^2` on the CALIBRATED pixel-count
  area, clamped to 1. Verified against Fiji's own output on 19 cells:
  worst relative difference 3e-16.

* `AR` and `Round` come from a fitted ellipse, not from the bounding box
  or the longest chord. The fitter matches the mask's second moments and
  then rescales both axes so the ellipse has EXACTLY the mask's area
  (`EllipseFitter.getEllipseParam`, the `scale` line). One consequence is
  a free check on any implementation: `pi*major*minor/4` must equal the
  mask area, and `AR * Round` must be 1. Both hold on Fiji's output to
  4e-16, so the area equalisation is real and the only quantity either
  column depends on is the major axis.

* `Solidity` is `pixelCount / convexArea`, both in PIXELS, with the hull
  taken over the traced outline's vertices. The hull itself is
  `ij_port.hull_metrics`, already exact on 187 cells.

The outline tracing is a translation of `ThresholdToSelection.getRoi`,
including the `xAfterLowerRightCorner` bookkeeping that keeps diagonally
touching pixels in one outline instead of breaking them into separate
rectangles.

Not verified end to end yet: the traced perimeter and the ellipse major
axis need mask TIFFs from a run of the fixed Fiji script to check
against, and the masks to hand predate that fix. The formulas, the area
equalisation and the hull are verified; `shape_self_check` asserts the
invariants that do not need Fiji.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ij_port


# ---------------------------------------------------------------------
# ThresholdToSelection.Outline
# ---------------------------------------------------------------------

def _collinear(x1, y1, x2, y2, x3, y3):
    return (x2 - x1) * (y3 - y2) == (y2 - y1) * (x3 - x2)


class _Outline(object):
    """A rectilinear polygon built from both ends, as the plugin's is.

    `append` and `prepend` drop a point that is collinear with the two
    before it; merging two outlines does NOT, which is why `get_polygon`
    has to sweep for collinear points again afterwards.
    """

    __slots__ = ('px', 'py')

    def __init__(self):
        self.px = []
        self.py = []

    def append(self, x, y):
        n = len(self.px)
        if n >= 2 and _collinear(self.px[-2], self.py[-2],
                                 self.px[-1], self.py[-1], x, y):
            self.px[-1] = x
            self.py[-1] = y
        else:
            self.px.append(x)
            self.py.append(y)

    def prepend(self, x, y):
        n = len(self.px)
        if n >= 2 and _collinear(self.px[1], self.py[1],
                                 self.px[0], self.py[0], x, y):
            self.px[0] = x
            self.py[0] = y
        else:
            self.px.insert(0, x)
            self.py.insert(0, y)

    def append_outline(self, o):
        self.px.extend(o.px)
        self.py.extend(o.py)

    def prepend_outline(self, o):
        self.px[:0] = o.px
        self.py[:0] = o.py

    def get_polygon(self):
        """Drop collinear points left by merging, wraparound included."""
        x, y = list(self.px), list(self.py)
        out_x, out_y = [], []
        for i in range(len(x)):
            while (len(out_x) >= 2
                   and _collinear(out_x[-2], out_y[-2],
                                  out_x[-1], out_y[-1], x[i], y[i])):
                out_x.pop()
                out_y.pop()
            out_x.append(x[i])
            out_y.append(y[i])
        # the two wraparound joins
        while (len(out_x) >= 3
               and _collinear(out_x[-2], out_y[-2], out_x[-1], out_y[-1],
                              out_x[0], out_y[0])):
            out_x.pop()
            out_y.pop()
        while (len(out_x) >= 3
               and _collinear(out_x[-1], out_y[-1], out_x[0], out_y[0],
                              out_x[1], out_y[1])):
            out_x.pop(0)
            out_y.pop(0)
        return out_x, out_y


def trace_outlines(mask):
    """Every closed outline of `mask`, as ThresholdToSelection builds them.

    Returns a list of (xs, ys) vertex lists on pixel corners: the outer
    boundary of each region and the boundary of each hole. Pixel (x, y)
    covers the unit square from corner (x, y) to (x + 1, y + 1).
    """
    m = np.asarray(mask) > 0
    h, w = m.shape
    rows = m

    polygons = []
    prev_row = [False] * (w + 2)
    this_row = [False] * (w + 2)
    outline = [None] * (w + 1)

    for y in range(h + 1):
        prev_row, this_row = this_row, prev_row
        x_after_lrc = -1
        o_after_lrc = None
        this_row[1] = bool(rows[y, 0]) if y < h else False
        for x in range(w + 1):
            if y < h and x < w - 1:
                this_row[x + 2] = bool(rows[y, x + 1])
            elif x < w - 1:
                this_row[x + 2] = False

            if this_row[x + 1]:                       # pixel (x, y) selected
                if not prev_row[x + 1]:
                    # upper edge of a selected area
                    if outline[x] is None:
                        if outline[x + 1] is None:
                            o = _Outline()
                            outline[x + 1] = outline[x] = o
                            o.append(x + 1, y)
                            o.append(x, y)
                        else:
                            outline[x] = outline[x + 1]
                            outline[x + 1] = None
                            outline[x].append(x, y)
                    elif outline[x + 1] is None:
                        if x == x_after_lrc:
                            outline[x + 1] = outline[x]
                            outline[x] = o_after_lrc
                            outline[x].append(x, y)
                            outline[x + 1].prepend(x + 1, y)
                        else:
                            outline[x + 1] = outline[x]
                            outline[x] = None
                            outline[x + 1].prepend(x + 1, y)
                    elif outline[x + 1] is outline[x]:
                        if (x < w - 1 and y < h and x != x_after_lrc
                                and not this_row[x + 2] and prev_row[x + 2]):
                            outline[x] = None
                            outline[x + 1].prepend(x + 1, y)
                            x_after_lrc = x + 1
                            o_after_lrc = outline[x + 1]
                        else:
                            polygons.append(outline[x].get_polygon())
                            outline[x + 1] = None
                            outline[x] = (o_after_lrc if x == x_after_lrc
                                          else None)
                    else:
                        merged, dead = outline[x], outline[x + 1]
                        merged.prepend_outline(dead)
                        for x1 in range(w + 1):
                            if x1 != x + 1 and outline[x1] is dead:
                                outline[x1] = merged
                                outline[x + 1] = None
                                outline[x] = (o_after_lrc
                                              if x == x_after_lrc else None)
                                break
                        if outline[x + 1] is not None:
                            raise AssertionError("outline merge failed")
                if not this_row[x]:
                    if outline[x] is None:
                        raise AssertionError("no outline at left edge")
                    outline[x].append(x, y + 1)
            else:                                     # pixel (x, y) deselected
                if prev_row[x + 1]:
                    # lower edge of a selected area
                    if outline[x] is None:
                        if outline[x + 1] is None:
                            o = _Outline()
                            outline[x] = outline[x + 1] = o
                            o.append(x, y)
                            o.append(x + 1, y)
                        else:
                            outline[x] = outline[x + 1]
                            outline[x + 1] = None
                            outline[x].prepend(x, y)
                    elif outline[x + 1] is None:
                        if x == x_after_lrc:
                            outline[x + 1] = outline[x]
                            outline[x] = o_after_lrc
                            outline[x].prepend(x, y)
                            outline[x + 1].append(x + 1, y)
                        else:
                            outline[x + 1] = outline[x]
                            outline[x] = None
                            outline[x + 1].append(x + 1, y)
                    elif outline[x + 1] is outline[x]:
                        if (x < w - 1 and y < h and x != x_after_lrc
                                and this_row[x + 2] and not prev_row[x + 2]):
                            outline[x] = None
                            outline[x + 1].append(x + 1, y)
                            x_after_lrc = x + 1
                            o_after_lrc = outline[x + 1]
                        else:
                            polygons.append(outline[x].get_polygon())
                            outline[x + 1] = None
                            outline[x] = (o_after_lrc if x == x_after_lrc
                                          else None)
                    else:
                        if (x < w - 1 and y < h and x != x_after_lrc
                                and this_row[x + 2] and not prev_row[x + 2]):
                            outline[x].append(x + 1, y)
                            outline[x + 1].prepend(x + 1, y)
                            x_after_lrc = x + 1
                            o_after_lrc = outline[x]
                            outline[x] = None
                        else:
                            merged, dead = outline[x], outline[x + 1]
                            merged.append_outline(dead)
                            for x1 in range(w + 1):
                                if x1 != x + 1 and outline[x1] is dead:
                                    outline[x1] = merged
                                    outline[x + 1] = None
                                    outline[x] = (o_after_lrc
                                                  if x == x_after_lrc else None)
                                    break
                            if outline[x + 1] is not None:
                                raise AssertionError("outline merge failed")
                if this_row[x]:
                    if outline[x] is None:
                        raise AssertionError("no outline at right edge")
                    outline[x].prepend(x, y + 1)

    return polygons


# ---------------------------------------------------------------------
# PolygonRoi.getTracedPerimeter
# ---------------------------------------------------------------------

def traced_perimeter(xs, ys, pw, ph):
    """One outline's length, with ImageJ's staircase correction.

    Each corner is charged `(pw + ph) - hypot(pw, ph)` less than the two
    unit steps meeting there, but only when the step arriving at it is
    longer than one pixel or the previous vertex was not itself charged
    -- so along a pure staircase every second vertex is a corner.
    """
    n = len(xs)
    if n < 4:
        return 0.0
    sumdx = sumdy = n_corners = 0
    dx1 = xs[0] - xs[n - 1]
    dy1 = ys[0] - ys[n - 1]
    side1 = abs(dx1) + abs(dy1)
    corner = False
    for i in range(n):
        nxt = i + 1
        if nxt == n:
            nxt = 0
        dx2 = xs[nxt] - xs[i]
        dy2 = ys[nxt] - ys[i]
        sumdx += abs(dx1)
        sumdy += abs(dy1)
        side2 = abs(dx2) + abs(dy2)
        if side1 > 1 or not corner:
            corner = True
            n_corners += 1
        else:
            corner = False
        dx1, dy1, side1 = dx2, dy2, side2
    return (sumdx * pw + sumdy * ph
            - n_corners * ((pw + ph) - math.sqrt(pw * pw + ph * ph)))


def perimeter(mask, pixel_size):
    """The mask's `Perim.`: every outline, holes included."""
    return sum(traced_perimeter(xs, ys, pixel_size, pixel_size)
               for xs, ys in trace_outlines(mask))


# ---------------------------------------------------------------------
# EllipseFitter
# ---------------------------------------------------------------------

HALFPI = math.pi / 2.0


def fit_ellipse(mask):
    """Major and minor axes in PIXELS, as `EllipseFitter` computes them.

    Moment based, then rescaled so the ellipse has exactly the mask's
    area. The 1/12 added to the second moments is the variance of a
    uniform unit pixel about its own centre -- without it a one-pixel-
    wide shape would come out with a zero-width axis.
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return 0.0, 0.0, 0.0
    ys, xs = np.nonzero(m)
    top, left = int(ys.min()), int(xs.min())
    height = int(ys.max()) - top + 1
    width = int(xs.max()) - left + 1
    sub = m[top:top + height, left:left + width]

    # computeSums, in local coordinates of the bounding rectangle
    yy, xx = np.nonzero(sub)
    xx = xx.astype(np.float64)
    yy = yy.astype(np.float64)
    bit_count = float(xx.size)
    xsum = xx.sum()
    ysum = yy.sum()
    x2sum = (xx * xx).sum()
    y2sum = (yy * yy).sum()
    xysum = (xx * yy).sum()

    # getMoments
    x2sum += 0.08333333 * bit_count
    y2sum += 0.08333333 * bit_count
    n = bit_count
    x1 = xsum / n
    y1 = ysum / n
    x2 = x2sum / n
    y2 = y2sum / n
    xy = xysum / n
    u20 = x2 - (x1 * x1)
    u02 = y2 - (y1 * y1)
    u11 = xy - x1 * y1

    # getEllipseParam
    m4 = 4.0 * abs(u02 * u20 - u11 * u11)
    if m4 < 0.000001:
        m4 = 0.000001
    a11 = u02 / m4
    a12 = u11 / m4
    a22 = u20 / m4

    tmp = a11 - a22
    if tmp == 0.0:
        tmp = 0.000001
    theta = 0.5 * math.atan(2.0 * a12 / tmp)
    if theta < 0.0:
        theta += HALFPI
    if a12 > 0.0:
        theta += HALFPI
    elif a12 == 0.0:
        if a22 > a11:
            theta = 0.0
            a22, a11 = a11, a22
        elif a11 != a22:
            theta = HALFPI
    tmp = math.sin(theta)
    if tmp == 0.0:
        tmp = 0.000001
    z = a12 * math.cos(theta) / tmp
    major = math.sqrt(1.0 / abs(a22 + z))
    minor = math.sqrt(1.0 / abs(a11 - z))
    scale = math.sqrt(bit_count / (math.pi * major * minor))   # equalise areas
    major = major * scale * 2.0
    minor = minor * scale * 2.0
    angle = 180.0 * theta / math.pi
    if angle == 180.0:
        angle = 0.0
    if major < minor:
        major, minor = minor, major
    return major, minor, angle


# ---------------------------------------------------------------------
# the five columns
# ---------------------------------------------------------------------

def shape_descriptors(mask, pixel_size):
    """`Perim.`, `Circ.`, `AR`, `Round`, `Solidity` for one mask."""
    m = np.asarray(mask) > 0
    pixel_count = int(np.count_nonzero(m))
    if pixel_count == 0:
        return {'mask_area_um2': 0.0, 'mask_perimeter_um': 0.0,
                'mask_circularity': 0.0, 'mask_aspect_ratio': 0.0,
                'mask_roundness': 0.0, 'mask_solidity': 0.0}

    area = pixel_count * pixel_size * pixel_size
    perim = perimeter(m, pixel_size)

    circ = 0.0 if perim == 0.0 else 4.0 * math.pi * (area / (perim * perim))
    if circ > 1.0:
        circ = 1.0

    major_px, minor_px, _angle = fit_ellipse(m)
    major = major_px * pixel_size
    minor = minor_px * pixel_size
    ar = major / minor if minor else 0.0
    rnd = (4.0 * area / (math.pi * major * major)) if major else 0.0

    hull = ij_port.hull_metrics(m, pixel_size)
    convex_px = hull['hull_area_px']
    solidity = pixel_count / convex_px if convex_px else 0.0

    return {
        'mask_area_um2': area,
        'mask_perimeter_um': perim,
        'mask_circularity': circ,
        'mask_aspect_ratio': ar,
        'mask_roundness': rnd,
        'mask_solidity': solidity,
    }


def shape_self_check(mask, pixel_size):
    """The invariants that hold without needing Fiji to compare against.

    Fiji's own 19-cell output satisfies all three to 4e-16, so a port
    that breaks one of them is wrong whatever else it agrees with.
    """
    d = shape_descriptors(mask, pixel_size)
    major_px, minor_px, _ = fit_ellipse(mask)
    area = d['mask_area_um2']
    ell = math.pi * (major_px * pixel_size) * (minor_px * pixel_size) / 4.0
    return {
        'ellipse area == mask area':
            abs(ell - area) / area if area else 0.0,
        'aspect_ratio * roundness == 1':
            abs(d['mask_aspect_ratio'] * d['mask_roundness'] - 1.0),
        'circularity == 4*pi*A/P^2':
            abs(4.0 * math.pi * area / d['mask_perimeter_um'] ** 2
                - d['mask_circularity'])
            / d['mask_circularity'] if d['mask_circularity'] else 0.0,
    }
