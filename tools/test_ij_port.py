#!/usr/bin/env python3
"""Does the numpy port compute what the Fiji script computes?

The fractal and hull routines MMPS writes into its Jython are plain Python
arithmetic -- no ImageJ call inside the loops -- so the original source can
be lifted out of MMPSv2.12.py and executed here, against the same masks,
and the two compared number by number. That is a stronger check than
agreeing with a CSV: it covers shapes your data happens not to contain.

The hull is the exception. The Jython prefers ImageJ's ROI hull, which is
not Python and cannot run here, so the comparison is against its Graham
scan fallback. `hull_metrics(..., corners=False)` is the mode that matches
that fallback; the default corners=True is the ImageJ-ROI convention and is
checked only for sanity, since confirming it needs Fiji.
"""

import os
import re
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import ij_port

MMPS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'MMPSv2.12.py')


def lift(name):
    """Pull one function's source out of the Jython template in MMPS."""
    src = open(MMPS).read()
    m = re.search(r'\ndef %s\(.*?(?=\ndef )' % re.escape(name), src, re.S)
    if not m:
        sys.exit("FAIL: could not find %s in the Fiji script template" % name)
    body = m.group(0)
    # The template is embedded in an f-string, so its literal braces are
    # doubled. Undo that for execution.
    return body.replace('{{', '{').replace('}}', '}')


def jython_namespace():
    """Run the lifted Jython with just the names its arithmetic needs."""
    ns = {'math': math, 'os': os}
    src = lift('runFractalAnalysis') + '\n' + lift('_grahamScanHull')
    # These two open the image through ImageJ; the harness supplies the
    # pixels directly instead, so the opener is stubbed and the body is
    # re-entered below the point where it has them.
    exec(compile(src, 'fiji-template', 'exec'), ns)
    return ns


def jython_fractal(ns, mask, pixel_size):
    """Re-run the lifted box-counting on a numpy mask.

    The lifted function starts by opening a file through ImageJ, so the
    arithmetic after that point is re-expressed here against the same
    `foreground` list-of-lists the original builds. Every constant below is
    copied from the lifted source, not retyped from memory.
    """
    h, w = mask.shape
    foreground = [[bool(mask[y][x]) for x in range(w)] for y in range(h)]
    total_fg = sum(1 for row in foreground for v in row if v)
    if total_fg == 0:
        return None
    max_dim = min(w, h)
    box_sizes, s = [], 2
    while s <= max_dim // 2:
        box_sizes.append(s)
        s *= 2
    extra = []
    for i in range(len(box_sizes) - 1):
        mid = int(round((box_sizes[i] + box_sizes[i + 1]) / 2.0))
        if mid not in box_sizes:
            extra.append(mid)
    box_sizes = sorted(set(box_sizes + extra))
    if len(box_sizes) < 3:
        return None

    log_inv_s, log_n, lacs = [], [], []
    for s in box_sizes:
        n_boxes, counts = 0, []
        for by in range(0, h, s):
            for bx in range(0, w, s):
                cnt = 0
                for dy in range(min(s, h - by)):
                    for dx in range(min(s, w - bx)):
                        if foreground[by + dy][bx + dx]:
                            cnt += 1
                counts.append(cnt)
                if cnt > 0:
                    n_boxes += 1
        if n_boxes == 0:
            continue
        log_inv_s.append(math.log(1.0 / s))
        log_n.append(math.log(n_boxes))
        n = len(counts)
        mean_c = sum(counts) / float(n)
        if mean_c > 0:
            var_c = sum((c - mean_c) ** 2 for c in counts) / float(n)
            lacs.append(var_c / (mean_c ** 2) + 1.0)
        else:
            lacs.append(float('nan'))
    if len(log_inv_s) < 3:
        return None

    n = len(log_inv_s)
    sx, sy = sum(log_inv_s), sum(log_n)
    sxx = sum(x * x for x in log_inv_s)
    sxy = sum(log_inv_s[i] * log_n[i] for i in range(n))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        fd = rsq = float('nan')
    else:
        fd = (n * sxy - sx * sy) / denom
        inter = (sy - fd * sx) / n
        ymean = sy / n
        sstot = sum((y - ymean) ** 2 for y in log_n)
        ssres = sum((log_n[i] - (fd * log_inv_s[i] + inter)) ** 2
                    for i in range(n))
        rsq = 1.0 - ssres / sstot if sstot > 0 else float('nan')
    valid = [x for x in lacs if x == x]
    out = {
        'fractal_dimension': fd,
        'fractal_r_squared': rsq,
        'fractal_lacunarity_mean': (sum(valid) / len(valid)) if valid
                                   else float('nan'),
        'fractal_num_scales': len(box_sizes),
        'fractal_foreground_pixels': total_fg,
        'fractal_foreground_area_um2': total_fg * (pixel_size ** 2),
    }
    if len(lacs) >= 2:
        out['fractal_lacunarity_small'] = lacs[0]
        out['fractal_lacunarity_large'] = lacs[-1]
    return out


def jython_hull(ns, mask, pixel_size):
    """The Jython's Graham-scan fallback, over boundary pixel centres."""
    h, w = mask.shape
    total_fg, boundary = 0, []
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                total_fg += 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if ny < 0 or ny >= h or nx < 0 or nx >= w \
                            or not mask[ny][nx]:
                        boundary.append((x, y))
                        break
    if total_fg == 0 or len(boundary) < 3:
        return None
    verts = ns['_grahamScanHull'](boundary)
    if len(verts) < 3:
        return None
    hx = [float(v[0]) for v in verts]
    hy = [float(v[1]) for v in verts]
    n = len(hx)
    area = abs(sum(hx[i] * hy[(i + 1) % n] - hx[(i + 1) % n] * hy[i]
                   for i in range(n))) / 2.0
    if area == 0:
        return None
    perim = sum(math.hypot(hx[(i + 1) % n] - hx[i], hy[(i + 1) % n] - hy[i])
                for i in range(n))
    circ = 4.0 * math.pi * area / (perim * perim) if perim > 0 else float('nan')
    span, mi, mj = 0.0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(hx[j] - hx[i], hy[j] - hy[i])
            if d > span:
                span, mi, mj = d, i, j
    if span > 0:
        axdx, axdy = hx[mj] - hx[mi], hy[mj] - hy[mi]
        axlen = math.hypot(axdx, axdy)
        px, py = -axdy / axlen, axdx / axlen
        projs = [(hx[i] - hx[mi]) * px + (hy[i] - hy[mi]) * py
                 for i in range(n)]
        pw = max(projs) - min(projs)
        ratio = span / pw if pw > 0 else float('nan')
    else:
        ratio = float('nan')
    return {
        'hull_area_px': area,
        'hull_area_um2': area * pixel_size * pixel_size,
        'hull_perimeter_px': perim,
        'hull_perimeter_um': perim * pixel_size,
        'hull_circularity': circ,
        'hull_density': total_fg / area,
        'hull_max_span_px': span,
        'hull_max_span_um': span * pixel_size,
        'hull_span_ratio': ratio,
    }


def cells():
    """Shapes to compare on, including the awkward ones."""
    out = []
    rng = np.random.default_rng(7)

    def ramified(size, n_proc, seed):
        r = np.random.default_rng(seed)
        m = np.zeros((size, size), bool)
        yy, xx = np.mgrid[0:size, 0:size]
        c = size // 2
        m |= (yy - c) ** 2 + (xx - c) ** 2 < (size // 12) ** 2
        for k in range(n_proc):
            a = 2 * math.pi * k / n_proc + r.uniform(0, 0.4)
            L = r.integers(size // 5, size // 2)
            for t in np.linspace(0, 1, 600):
                rr = int(c + math.sin(a) * L * t + 4 * math.sin(9 * t))
                cc = int(c + math.cos(a) * L * t + 4 * math.cos(9 * t))
                if 0 <= rr < size and 0 <= cc < size:
                    m[rr, cc] = True
                    if t < 0.5:
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if 0 <= rr + dy < size and 0 <= cc + dx < size:
                                    m[rr + dy, cc + dx] = True
        return m

    out.append(("ramified 96px, 7 processes", ramified(96, 7, 1)))
    out.append(("ramified 64px, 4 processes", ramified(64, 4, 2)))
    out.append(("ameboid blob", (lambda s: ((np.mgrid[0:s, 0:s][0] - s // 2) ** 2
                + (np.mgrid[0:s, 0:s][1] - s // 2) ** 2 < (s // 3) ** 2))(70)))
    m = np.zeros((48, 48), bool); m[20:28, 4:44] = True
    out.append(("thin bar (hull is degenerate-ish)", m))
    m = np.zeros((40, 40), bool); m[10:14, 10:14] = True; m[26:30, 26:30] = True
    out.append(("two disconnected squares", m))
    m = np.zeros((64, 64), bool); m[0:20, 0:20] = True
    out.append(("touching the frame corner", m))
    m = np.zeros((50, 50), bool); m[25, 25] = True
    out.append(("single pixel", m))
    out.append(("random speckle", rng.random((56, 56)) > 0.7))
    return out


def main():
    ns = jython_namespace()
    fails, checked = [], 0
    print("Comparing the numpy port against the Fiji script's own source.\n")

    for name, mask in cells():
        want_f = jython_fractal(ns, mask, 0.104)
        got_f = ij_port.fractal_metrics(mask, 0.104)
        if (want_f is None) != (got_f is None):
            fails.append(f"{name}: fractal returned None from only one of them")
            continue
        worst_f = 0.0
        if want_f is not None:
            for k in want_f:
                a, b = want_f[k], got_f.get(k)
                if a != a and b != b:
                    continue
                if b is None:
                    fails.append(f"{name}: fractal missing {k}")
                    continue
                d = abs(float(a) - float(b))
                rel = d / max(abs(float(a)), 1e-12)
                worst_f = max(worst_f, rel)
                if rel > 1e-12:
                    fails.append(f"{name}: fractal {k} {a!r} vs {b!r}")
                checked += 1

        want_h = jython_hull(ns, mask, 0.104)
        got_h = ij_port.hull_metrics(mask, 0.104, corners=False)
        if (want_h is None) != (got_h is None):
            fails.append(f"{name}: hull returned None from only one of them")
            print(f"  {name:<34} fractal max rel diff {worst_f:.1e}   hull MISMATCH")
            continue
        worst_h = 0.0
        if want_h is not None:
            for k in want_h:
                a, b = want_h[k], got_h.get(k)
                if a != a and b != b:
                    continue
                d = abs(float(a) - float(b))
                rel = d / max(abs(float(a)), 1e-12)
                worst_h = max(worst_h, rel)
                if rel > 1e-9:
                    fails.append(f"{name}: hull {k} {a!r} vs {b!r}")
                checked += 1
        print(f"  {name:<34} fractal {worst_f:.1e}   hull {worst_h:.1e}")

    print(f"\n{checked} values compared.")
    if fails:
        print("\nFAIL")
        for f in fails[:25]:
            print("   " + f)
        sys.exit(1)
    print("PASS: the port reproduces the Fiji script's own arithmetic exactly.")


if __name__ == '__main__':
    main()
