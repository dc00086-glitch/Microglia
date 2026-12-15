#!/usr/bin/env python3
"""Which way of counting Sholl intersections reproduces your CSV?

Two things about SNT's parser cannot be read off the Jython, because they
happen inside the plugin: how a circle is turned into pixels, and when two
lit pixels on that circle count as one crossing rather than two. Rather
than pick one and hope, this runs every combination against the numbers
Fiji already wrote and reports which reproduces them.

    python3 compare_sholl.py --output-dir "/path/to/Output" --pixel-size 0.104

Only the columns that come straight from the profile are compared. If
those match, the profile is right and the regressions and polynomial fit
are ordinary arithmetic on it. If they do not, nothing downstream could
have matched anyway, so there is no point computing it yet.

`sum_of_intersections` is the column to watch: it is the whole profile
added up, so it moves if any radius is counted differently.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile")

import sholl_port

PROFILE_COLS = [
    'sum_of_intersections', 'mean_of_intersections',
    'median_of_intersections', 'max_intersections',
    'max_intersection_radius', 'intersecting_radii', 'enclosing_radius',
    'centroid_radius', 'centroid_value',
    'skewness_sampled', 'kurtosis_sampled',
]

CSV_NAMES = ('Sholl_All_Results.csv', 'ImageJ_Combined_Results.csv')


def find_csv(output_dir):
    for name in CSV_NAMES:
        for cand in (os.path.join(output_dir, 'sholl_results', name),
                     os.path.join(output_dir, name)):
            if os.path.exists(cand):
                return cand
    for root, _dirs, files in os.walk(output_dir):
        for name in CSV_NAMES:
            if name in files:
                return os.path.join(root, name)
    return None


def mask_name_for(row):
    direct = (row.get('mask_file') or row.get('mask_name') or '').strip()
    if direct:
        return direct
    img = (row.get('image_name') or '').strip()
    soma = (row.get('soma_id') or '').strip()
    area = (row.get('target_area_um2') or '').strip()
    if not (img and soma and area):
        return ''
    try:
        return "%s_%s_area%d_mask.tif" % (
            os.path.splitext(img)[0], soma, int(float(area)))
    except ValueError:
        return ''


def soma_name_for(mask_file):
    """The soma mask that goes with a cell mask."""
    import re
    return re.sub(r'_area\d+_mask\.tif$', '', mask_file) + '_soma.tif'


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
        description="Find the intersection-counting rule that matches SNT.")
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--pixel-size', type=float, default=0.104)
    ap.add_argument('--step', type=float, default=0.0,
                    help='Sholl step in microns; 0 means one pixel, which is '
                         'what the Fiji script passes when the step is left '
                         'at zero')
    ap.add_argument('--limit', type=int, default=40,
                    help='cells to test. Kept small by default because every '
                         'combination is run on every cell.')
    ap.add_argument('--column', default='sum_of_intersections',
                    help='the column to rank the combinations by')
    a = ap.parse_args()

    csv_path = a.csv or find_csv(a.output_dir)
    if not csv_path:
        sys.exit("Found none of %s under %s. Run the Fiji Sholl analysis "
                 "first, or name the file with --csv."
                 % (", ".join(CSV_NAMES), a.output_dir))
    masks_dir = os.path.join(a.output_dir, 'masks')
    somas_dir = os.path.join(a.output_dir, 'somas')
    for d in (masks_dir, somas_dir):
        if not os.path.isdir(d):
            sys.exit("No %s folder under %s." % (os.path.basename(d),
                                                 a.output_dir))

    print("Fiji CSV : %s" % csv_path)
    print("masks    : %s" % masks_dir)
    print("somas    : %s" % somas_dir)
    print("pixel    : %g µm\n" % a.pixel_size)

    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if as_float(r.get(a.column)) is not None]
    if not rows:
        sys.exit("No rows in %s carry a %s column -- is this the Sholl "
                 "output?" % (os.path.basename(csv_path), a.column))

    combos = [(how, grp) for how in ('midpoint', 'angular')
              for grp in ('8', '4', 'none')]
    # combo -> [cells, exact, worst relative difference]
    score = {c: [0, 0, 0.0] for c in combos}
    per_col = {c: {} for c in combos}
    loaded = 0

    for row in rows:
        if a.limit and loaded >= a.limit:
            break
        mask_file = mask_name_for(row)
        mpath = os.path.join(masks_dir, mask_file)
        spath = os.path.join(somas_dir, soma_name_for(mask_file))
        if not (mask_file and os.path.exists(mpath) and os.path.exists(spath)):
            continue
        try:
            cell = np.squeeze(np.asarray(tifffile.imread(mpath))) > 0
            soma = np.squeeze(np.asarray(tifffile.imread(spath))) > 0
        except Exception:
            continue
        if cell.ndim != 2 or soma.ndim != 2:
            continue
        loaded += 1

        for combo in combos:
            how, grp = combo
            radii, counts, _sr, _sa = sholl_port.profile(
                cell, soma, a.pixel_size, a.step, how=how, group=grp)
            stats = sholl_port.linear_stats(radii, counts)
            for col in PROFILE_COLS:
                want = as_float(row.get(col))
                mine = stats.get(col)
                if want is None or mine is None or want != want:
                    continue
                raw = str(row.get(col, '')).strip()
                dec = len(raw.split('.', 1)[1]) if '.' in raw else 0
                d = abs(want - round(float(mine), dec))
                rel = d / max(abs(want), 1e-12)
                st = per_col[combo].setdefault(col, [0, 0, 0.0])
                st[0] += 1
                if rel <= 1e-6:
                    st[1] += 1
                st[2] = max(st[2], rel)
                if col == a.column:
                    score[combo][0] += 1
                    if rel <= 1e-6:
                        score[combo][1] += 1
                    score[combo][2] = max(score[combo][2], rel)
        if loaded % 10 == 0:
            print("  %d cells" % loaded)

    if not loaded:
        sys.exit("No cell could be loaded -- no mask_file in the CSV matched "
                 "a file in %s with a soma in %s." % (masks_dir, somas_dir))

    print("\n%s" % ("=" * 74))
    print("%d cells, ranked by %s" % (loaded, a.column))
    print("%s" % ("=" * 74))
    print("%-12s %-7s %>10s %>14s".replace('>', '')
          % ('circle', 'group', 'exact', 'worst rel'))
    ranked = sorted(combos, key=lambda c: (-score[c][1], score[c][2]))
    for combo in ranked:
        n, ok, worst = score[combo]
        print("%-12s %-7s %6d/%-4d %12.1e%s"
              % (combo[0], combo[1], ok, n, worst,
                 '   <-- best' if combo is ranked[0] else ''))

    best = ranked[0]
    print("\nBest combination: circle=%s, grouping=%s" % best)
    print("\nEvery profile column under that combination:")
    print("%-28s %>8s %>10s %>14s".replace('>', '')
          % ('column', 'cells', 'exact', 'worst rel'))
    for col in PROFILE_COLS:
        st = per_col[best].get(col)
        if not st:
            continue
        n, ok, worst = st
        print("%-28s %8d %10d %14.1e%s"
              % (col, n, ok, worst, '' if ok == n else '   <-- differs'))

    if score[best][1] == 0:
        print("\nNothing matched. The profile is being built differently "
              "somewhere\nelse -- the radii themselves, or the centre, "
              "rather than the counting.\nRun with --limit 1 on a cell and "
              "compare the radius range first.")


if __name__ == '__main__':
    main()
