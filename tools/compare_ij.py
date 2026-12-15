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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile")

import ij_port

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


def find_csv(output_dir):
    for sub, name in (('fractal_results', 'Fractal_Analysis_Results.csv'),):
        p = os.path.join(output_dir, sub, name)
        if os.path.exists(p):
            return p
    # also accept it sitting loose, or under TEMP FILES
    for root, _dirs, files in os.walk(output_dir):
        for f in files:
            if f == 'Fractal_Analysis_Results.csv':
                return os.path.join(root, f)
    return None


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


def main():
    ap = argparse.ArgumentParser(
        description="Compare the numpy port against Fiji's own output.")
    ap.add_argument('--output-dir', required=True,
                    help='an MMPS output folder that has been through Fiji')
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
    ap.add_argument('--worst', type=int, default=5,
                    help='list this many worst-disagreeing cells per column')
    a = ap.parse_args()

    csv_path = find_csv(a.output_dir)
    if not csv_path:
        sys.exit("No Fractal_Analysis_Results.csv under %s — run the Fiji "
                 "analysis first, or point --output-dir at the folder that "
                 "holds fractal_results/." % a.output_dir)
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
    # column -> [n compared, worst relative difference, n over 1e-6, examples]
    stats = {}
    missing = 0
    done = 0

    for row in rows:
        if a.limit and done >= a.limit:
            break
        mask_file = row.get('mask_file') or ''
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

        got = {}
        f = ij_port.fractal_metrics(mask, a.pixel_size)
        if f:
            got.update({k: (v, '') for k, v in f.items()})
        for mode in modes:
            h = ij_port.hull_metrics(mask, a.pixel_size,
                                     corners=(mode == 'corners'))
            if h:
                tag = '' if len(modes) == 1 else ' [%s]' % mode
                got.update({k: (v, tag) for k, v in h.items()})

        for col in FRACTAL_COLS + HULL_COLS:
            want = as_float(row.get(col))
            if want is None:
                continue
            for mode in (modes if col in HULL_COLS else ['']):
                tag = '' if (col in FRACTAL_COLS or len(modes) == 1) \
                    else ' [%s]' % mode
                if col in HULL_COLS and len(modes) > 1:
                    h = ij_port.hull_metrics(
                        mask, a.pixel_size, corners=(mode == 'corners'))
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

    print("\n%d of %d columns match exactly." % (len(exact), len(stats)))
    if len(exact) == len(stats):
        print("Every column agrees to the precision the CSV was written at.")


if __name__ == '__main__':
    main()
