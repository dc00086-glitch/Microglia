#!/usr/bin/env python3
"""Does the numpy port agree with the numbers Fiji already produced?

`tools/test_ij_port.py` shows the port reproduces the Fiji script's own
arithmetic on shapes chosen here. This points it at the masks you actually
analysed and the CSV Fiji actually wrote, which is the claim that matters:
real masks, real pixel sizes, every cell, nothing selected by me.

Agreement is reported per column rather than as one verdict, because the
columns do not stand or fall together -- a hull convention that is off by
a pixel moves the perimeter and leaves the area almost untouched.

    python3 compare_ij.py --output-dir "/path/to/MMPS output" --pixel-size 0.104

Columns come out as: how many cells matched, the largest relative
difference, and how many differ by more than a part in a million. A column
that is exact everywhere prints 0.0e+00 and is settled.
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile")

from mmps_ij import ij_port

FRACTAL_COLS = [
    'fractal_dimension', 'fractal_r_squared', 'fractal_lacunarity_mean',
    'fractal_lacunarity_small', 'fractal_lacunarity_large',
    'fractal_num_scales', 'fractal_foreground_pixels',
    'fractal_foreground_area_um2',
]
HULL_COLS = [
    'hull_area_px', 'hull_area_um2', 'hull_perimeter_px', 'hull_perimeter_um',
    'hull_circularity', 'hull_density', 'hull_max_span_px', 'hull_max_span_um',
    'hull_span_ratio',
]


# Either the fractal run's own CSV or the merged one; both carry the
# fractal and hull columns, and which exists depends on how far through the
# ImageJ side of the workflow a folder has been taken.
CSV_NAMES = ('Fractal_Analysis_Results.csv', 'ImageJ_Combined_Results.csv')


def find_csv(output_dir):
    for name in CSV_NAMES:
        for cand in (os.path.join(output_dir, 'fractal_results', name),
                     os.path.join(output_dir, name)):
            if os.path.exists(cand):
                return cand
    for root, _dirs, files in os.walk(output_dir):
        for name in CSV_NAMES:
            if name in files:
                return os.path.join(root, name)
    return None


def mask_name_for(row):
    """The mask file a CSV row refers to.

    The fractal CSV names it outright. The merged one is assembled from
    three analyses and may not, so fall back to rebuilding the canonical
    name from the identifiers every row carries.
    """
    direct = (row.get('mask_file') or '').strip()
    if direct:
        return direct
    img = (row.get('image_name') or '').strip()
    soma = (row.get('soma_id') or '').strip()
    area = (row.get('target_area_um2') or '').strip()
    if not (img and soma and area):
        return ''
    stem = os.path.splitext(img)[0]
    try:
        return "%s_%s_area%d_mask.tif" % (stem, soma, int(float(area)))
    except ValueError:
        return ''



def find_masks(output_dir):
    for cand in ('masks', os.path.join('TEMP FILES', 'masks')):
        d = os.path.join(output_dir, cand)
        if os.path.isdir(d):
            return d
    return None


def as_float(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == '' or s.upper() == 'NAN':
        return float('nan')
    try:
        return float(s)
    except ValueError:
        return None


def dump_hull(mask, row, pixel_size, modes):
    """Everything behind the hull numbers for one cell.

    Printed when a column disagrees on only a handful of cells, where the
    summary cannot say why. The span ratio is the usual suspect: its
    numerator is the longest distance between two hull vertices and its
    denominator is the width measured at right angles to THAT pair, so the
    ratio can move while the span itself does not -- which points at the
    vertex set or at which pair won, not at the arithmetic.
    """
    import math as _m
    print("\n%s" % ("=" * 74))
    print("cell: %s" % (row.get('cell_name') or row.get('mask_file')))
    print("%s" % ("=" * 74))
    print("  mask pixels: %d" % int(np.asarray(mask).sum()))
    for mode in modes:
        hull = ij_port._pixel_corner_hull(np.asarray(mask) > 0) \
            if mode == 'corners' else None
        if hull is None and mode != 'corners':
            from scipy import ndimage as ndi
            fg = np.asarray(mask) > 0
            interior = ndi.binary_erosion(
                fg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool),
                border_value=0)
            ys, xs = np.nonzero(fg & ~interior)
            hull = ij_port._graham(np.stack([xs, ys], 1).astype(float))
        if hull is None:
            print("  [%s] no hull" % mode)
            continue
        hx, hy = hull[:, 0], hull[:, 1]
        best, bi, bj = 0.0, 0, 0
        ties = []
        for i in range(len(hull)):
            for j in range(i + 1, len(hull)):
                d = _m.hypot(hx[j] - hx[i], hy[j] - hy[i])
                if d > best:
                    best, bi, bj = d, i, j
        for i in range(len(hull)):
            for j in range(i + 1, len(hull)):
                d = _m.hypot(hx[j] - hx[i], hy[j] - hy[i])
                if best - d < 1e-6 * max(best, 1.0) and (i, j) != (bi, bj):
                    ties.append(((i, j), d))
        ax, ay = hx[bj] - hx[bi], hy[bj] - hy[bi]
        L = _m.hypot(ax, ay)
        proj = (hx - hx[bi]) * (-ay / L) + (hy - hy[bi]) * (ax / L)
        width = float(proj.max() - proj.min())
        print("  [%s] %d hull vertices" % (mode, len(hull)))
        print("        span %.6f px between vertex %d (%.1f, %.1f) "
              "and %d (%.1f, %.1f)"
              % (best, bi, hull[bi][0], hull[bi][1],
                 bj, hull[bj][0], hull[bj][1]))
        print("        perpendicular width %.6f px" % width)
        print("        span ratio %.6f" % (best / width if width else float('nan')))
        if ties:
            print("        %d other pair(s) within 1e-6 of the same span:"
                  % len(ties))
            for pair, d in ties[:4]:
                print("          %s  %.6f" % (pair, d))
        else:
            print("        no other pair comes within 1e-6 of that span")
    print("\n  what Fiji recorded:")
    for k in ('hull_max_span_px', 'hull_span_ratio', 'hull_area_px',
              'hull_perimeter_px'):
        if row.get(k):
            print("        %-22s %s" % (k, row[k]))


def main():
    ap = argparse.ArgumentParser(
        description="Compare the numpy port against Fiji's own output.")
    ap.add_argument('--output-dir', required=True,
                    help='an MMPS output folder that has been through Fiji')
    ap.add_argument('--csv', default=None,
                    help='the CSV to compare against, when it is not where '
                         'this would look (a merged results file, say)')
    ap.add_argument('--pixel-size', type=float, default=0.104,
                    help='µm per pixel, the value the Fiji run used')
    ap.add_argument('--limit', type=int, default=0,
                    help='stop after N cells, for a quick look')
    ap.add_argument('--hull-mode', default='corners',
                    choices=('corners', 'centres', 'both'),
                    help='which hull convention to test. ImageJ hulls the '
                         'traced outline, whose vertices sit on pixel '
                         'corners; the script falls back to pixel centres '
                         'when that fails. "both" reports each separately, '
                         'which is how you find out which one your CSV came '
                         'from.')
    ap.add_argument('--span-order', default='cw',
                    choices=('cw', 'ccw', 'raw', 'both'),
                    help='the order hull vertices are listed in. It changes '
                         'nothing except the span ratio, and only on the '
                         'hulls where the longest diameter is achieved by '
                         'two vertex pairs at once -- about one in two '
                         'hundred, because the vertices sit on integer '
                         'pixel corners. "both" reports each, which is how '
                         "you find out which order ImageJ used.")
    ap.add_argument('--cell', default=None,
                    help='show every value for one cell by name, Fiji beside '
                         'the port, instead of the summary. Use it to chase '
                         'a column that disagrees on only a few cells.')
    ap.add_argument('--worst', type=int, default=5,
                    help='list this many worst-disagreeing cells per column')
    a = ap.parse_args()

    csv_path = a.csv or find_csv(a.output_dir)
    if not csv_path:
        sys.exit("Found neither %s under %s.\nRun the Fiji analysis "
                 "first, or name the file with --csv."
                 % (" nor ".join(CSV_NAMES), a.output_dir))
    masks_dir = find_masks(a.output_dir)
    if not masks_dir:
        sys.exit("No masks/ folder under %s." % a.output_dir)

    print("Fiji CSV : %s" % csv_path)
    print("masks    : %s" % masks_dir)
    print("pixel    : %g µm\n" % a.pixel_size)

    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("The Fiji CSV has no rows.")

    modes = ['corners', 'centres'] if a.hull_mode == 'both' else [a.hull_mode]
    orders = ['cw', 'ccw', 'raw'] if a.span_order == 'both' else [a.span_order]
    # column -> [n compared, worst relative difference, n over 1e-6, examples]
    stats = {}
    px_from_csv = set()
    missing = 0
    done = 0

    for row in rows:
        if a.limit and done >= a.limit:
            break
        if a.cell and a.cell not in (row.get('cell_name') or ''):
            continue
        mask_file = mask_name_for(row)
        path = os.path.join(masks_dir, mask_file)
        if not mask_file or not os.path.exists(path):
            missing += 1
            continue
        try:
            mask = np.squeeze(np.asarray(tifffile.imread(path))) > 0
        except Exception:
            missing += 1
            continue
        if mask.ndim != 2:
            missing += 1
            continue
        done += 1

        if a.cell:
            dump_hull(mask, row, a.pixel_size, modes)

        # A row may carry the pixel size the Fiji run used; prefer it over
        # the one passed in, since getting it wrong silently rescales every
        # micron column while leaving the pixel columns perfect.
        px = as_float(row.get('pixel_size_um'))
        px = px if (px and px == px and px > 0) else a.pixel_size
        if px != a.pixel_size:
            px_from_csv.add(px)

        got = {}
        f = ij_port.fractal_metrics(mask, px)
        if f:
            got.update({k: (v, '') for k, v in f.items()})
        for mode in modes:
            for order in orders:
                h = ij_port.hull_metrics(mask, px,
                                         corners=(mode == 'corners'),
                                         order=order)
                if not h:
                    continue
                tag = '' if len(modes) == 1 else ' [%s]' % mode
                if len(orders) > 1:
                    # only the span ratio can move with the order
                    h = {k: v for k, v in h.items()
                         if k == 'hull_span_ratio'}
                    tag += ' {%s}' % order
                got.update({k: (v, tag) for k, v in h.items()})

        for col in FRACTAL_COLS + HULL_COLS:
            want = as_float(row.get(col))
            if want is None:
                continue
            variants = []
            if col in HULL_COLS:
                for mode in modes:
                    for order in (orders if col == 'hull_span_ratio'
                                  else [orders[0]]):
                        t = '' if len(modes) == 1 else ' [%s]' % mode
                        if col == 'hull_span_ratio' and len(orders) > 1:
                            t += ' {%s}' % order
                        variants.append((mode, order, t))
            else:
                variants.append((None, None, ''))
            for mode, order, tag in variants:
                if mode is not None:
                    h = ij_port.hull_metrics(
                        mask, px, corners=(mode == 'corners'), order=order)
                    mine = h.get(col) if h else None
                else:
                    mine = got.get(col, (None, ''))[0]
                if mine is None:
                    continue
                key = col + tag
                st = stats.setdefault(key, [0, 0.0, 0, []])
                if want != want and mine != mine:
                    st[0] += 1
                    continue
                if want != want or mine != mine:
                    st[0] += 1
                    st[1] = float('inf')
                    st[2] += 1
                    continue
                # The CSV is rounded when written, so compare at the
                # precision it was written at. Taken from the value itself
                # rather than a table of which column is rounded where: the
                # table was wrong about one column, and a table like that
                # goes stale the moment the Fiji script changes.
                raw = str(row.get(col, '')).strip()
                dec = len(raw.split('.', 1)[1]) if '.' in raw else 0
                mine_r = round(mine, dec)
                d = abs(want - mine_r)
                rel = d / max(abs(want), 1e-12)
                st[0] += 1
                if rel > st[1]:
                    st[1] = rel
                if rel > 1e-6:
                    st[2] += 1
                    if len(st[3]) < a.worst:
                        st[3].append((rel, row.get('cell_name', mask_file),
                                      want, mine_r))
        if done % 200 == 0:
            print("  %d cells compared" % done)

    if not done:
        sys.exit("No cells could be compared — no mask file in the CSV "
                 "matched a file in %s." % masks_dir)

    print("\n%s" % ("=" * 74))
    print("%d cells compared%s" % (
        done, (", %d skipped (mask not found)" % missing) if missing else ""))
    print("%s" % ("=" * 74))
    print("%-38s %>8s %>12s %>10s" .replace('>', '')
          % ('column', 'cells', 'worst rel', 'over 1e-6'))
    exact = []
    for key in sorted(stats):
        n, worst, over, _ex = stats[key]
        flag = '' if over == 0 else '   <-- differs'
        if over == 0:
            exact.append(key)
        print("%-38s %8d %12.1e %10d%s" % (key, n, worst, over, flag))

    for key in sorted(stats):
        n, worst, over, ex = stats[key]
        if ex:
            print("\n  worst cells for %s:" % key)
            for rel, cell, want, mine in sorted(ex, reverse=True):
                print("    %-40s Fiji %-14g port %-14g  (%.1e)"
                      % (cell[:40], want, mine, rel))

    if px_from_csv:
        print("\nPixel size taken from the CSV: %s µm (not the %g passed in)."
              % (", ".join("%g" % v for v in sorted(px_from_csv)), a.pixel_size))

    def _bare(key):
        """The column name without the hull-mode or vertex-order tag."""
        return key.split(' [', 1)[0].split(' {', 1)[0]

    def _mode(key):
        base = key.split(' {', 1)[0]
        return base.split(' [', 1)[1][:-1] if ' [' in base else None

    def _order(key):
        return key.split(' {', 1)[1][:-1] if ' {' in key else None

    def _strip_order(key):
        return key.split(' {', 1)[0]

    # With both conventions tested, only one of them is the convention the
    # CSV was written with -- the other is expected to differ, and counting
    # it as a failure buries the answer. Report per convention and name the
    # winner.
    if len(modes) > 1:
        print()
        best, best_n = None, -1
        for mode in modes:
            keys = [k for k in stats if _mode(k) == mode]
            ok = [k for k in keys if stats[k][2] == 0]
            print("  hull as pixel %-8s %d of %d columns exact"
                  % (mode + ':', len(ok), len(keys)))
            if len(ok) > best_n:
                best, best_n = mode, len(ok)
        print("  -> this CSV was written with the %s convention." % best)
        stats = {k: v for k, v in stats.items() if _mode(k) in (None, best)}
        exact = [k for k in stats if stats[k][2] == 0]

    # Same again for the vertex ordering: only one can be the order ImageJ
    # used, and counting the others as failures hides the answer.
    if len(orders) > 1:
        print()
        best, best_n = None, -1
        for order in orders:
            keys = [k for k in stats if _order(k) == order]
            ok = [k for k in keys if stats[k][2] == 0]
            print("  hull vertices %-6s %d of %d columns exact"
                  % (order + ':', len(ok), len(keys)))
            if len(ok) > best_n:
                best, best_n = order, len(ok)
        print("  -> this CSV was written with hull vertices in %s order."
              % best)
        stats = {k: v for k, v in stats.items() if _order(k) in (None, best)}
        stats = {_strip_order(k): v for k, v in stats.items()}
        exact = [k for k in stats if stats[k][2] == 0]

    print("\n%d of %d columns match exactly." % (len(exact), len(stats)))
    if len(exact) == len(stats):
        print("Every column agrees to the precision the CSV was written at.")
    else:
        # A wrong pixel size leaves every pixel column perfect and moves
        # every micron one. Worth naming, because it looks like a dozen
        # broken columns and is one wrong number on the command line.
        # The suffix test runs on the bare name: the mode tag is appended
        # after it, so testing the full key matched nothing and this fired
        # when it should not have.
        px_cols = [k for k in stats if _bare(k).endswith('_px')
                   or _bare(k) == 'fractal_foreground_pixels']
        um_cols = [k for k in stats if '_um' in _bare(k)]
        px_bad = [k for k in px_cols if k not in exact]
        um_bad = [k for k in um_cols if k not in exact]
        if px_cols and um_bad and not px_bad:
            print("\nEvery pixel column agrees and the micron ones do not. "
                  "That is what a wrong\n--pixel-size looks like, not a "
                  "difference in method -- check the value the Fiji\nrun was "
                  "given.")


if __name__ == '__main__':
    main()
