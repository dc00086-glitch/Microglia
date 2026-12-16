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

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile")

from mmps_ij import sholl_port

PROFILE_COLS = [
    'primary_branches', 'ramification_index_sampled',
    'sum_of_intersections', 'mean_of_intersections',
    'median_of_intersections', 'max_intersections',
    'max_intersection_radius', 'intersecting_radii', 'enclosing_radius',
    'centroid_radius', 'centroid_value',
    'skewness_sampled', 'kurtosis_sampled',
    # Derived from the profile by ordinary least squares once the profile
    # itself is exact, so these are checked alongside rather than after.
    'regression_coeff_semi_log', 'regression_intercept_semi_log',
    'regression_coeff_log_log', 'regression_intercept_log_log',
    'regression_coeff_semi_log_p10_p90',
    'regression_intercept_semi_log_p10_p90',
    'regression_coeff_log_log_p10_p90',
    'regression_intercept_log_log_p10_p90',
    # The polynomial fit. Its degree is chosen by a search, so these can
    # differ for a reason none of the others can: a different degree won.
    'polynomial_degree', 'mean_value', 'kurtosis_fit',
    'ramification_index_fit', 'critical_value', 'critical_radius',
]

# A Sholl run writes one file per image, Sholl_Results_<image>.csv; the
# merge step later rolls those into Sholl_All_Results.csv, and the full
# ImageJ merge into ImageJ_Combined_Results.csv. A folder that has only
# been through the analysis has only the first kind, which is exactly the
# case when checking a fresh run.
CSV_NAMES = ('Sholl_All_Results.csv', 'ImageJ_Combined_Results.csv')
CSV_GLOBS = ('Sholl_Results_*.csv',)


def find_csv(output_dir):
    import glob as _glob
    for name in CSV_NAMES:
        for cand in (os.path.join(output_dir, 'sholl_results', name),
                     os.path.join(output_dir, name)):
            if os.path.exists(cand):
                return cand
    for pat in CSV_GLOBS:
        for d in ('sholl_results', '.'):
            hits = sorted(_glob.glob(os.path.join(output_dir, d, pat)))
            if hits:
                return hits[0]
    for root, _dirs, files in os.walk(output_dir):
        for name in CSV_NAMES:
            if name in files:
                return os.path.join(root, name)
        for pat in CSV_GLOBS:
            hits = sorted(_glob.glob(os.path.join(root, pat)))
            if hits:
                return hits[0]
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


def dump_cell(cell, soma, row, pixel_size, step, combos):
    """One cell's profile, beside the figures SNT recorded for it.

    When nothing matches in aggregate the question is WHERE it diverges:
    the circles being drawn in the wrong places, or the crossings on them
    being counted wrongly. The CSV does not hold the profile, but it holds
    enough of its shape to tell those apart -- how many radii had any
    intersection at all, how far out the last one was, and the largest
    count at any radius.
    """
    centre, start_rad, soma_area = sholl_port.soma_centre_and_start(
        soma, pixel_size)
    end_rad = sholl_port.end_radius(cell, centre, pixel_size)
    eff = step if step > 0 else pixel_size
    n_radii = int((end_rad - start_rad) / eff) + 1 if eff > 0 else 0
    print("\n%s" % ("=" * 74))
    print("cell: %s" % (row.get('cell_name') or row.get('mask_file')
                        or row.get('mask_name')))
    print("%s" % ("=" * 74))
    print("  soma  %d px, area %.3f um2, centre (%d, %d)"
          % (int(np.asarray(soma).sum()), soma_area, centre[0], centre[1]))
    print("  cell  %d px" % int(np.asarray(cell).sum()))
    print("  radii %.4f to %.4f um, step %.4f -> %d circles"
          % (start_rad, end_rad, eff, n_radii))
    csv_soma = as_float(row.get('soma_area_um2'))
    if csv_soma is not None and csv_soma == csv_soma:
        raw = str(row.get('soma_area_um2', '')).strip()
        dec = len(raw.split('.', 1)[1]) if '.' in raw else 0
        same = abs(csv_soma - round(soma_area, dec)) <= 10 ** -dec
        print("  soma area in the CSV: %.4f um2%s"
              % (csv_soma, "   (agrees)" if same
                 else "   <-- differs, so the soma mask or the pixel size "
                      "does, before any circle is drawn"))
    print()
    print("  %-12s %-7s %>8s %>8s %>10s %>12s".replace('>', '')
          % ('circle', 'group', 'sum', 'max', 'radii>0', 'enclosing'))
    for how, grp in combos:
        radii, counts, _s, _a = sholl_port.profile(
            cell, soma, pixel_size, step, how=how, group=grp)
        st = sholl_port.linear_stats(radii, counts)
        if not st:
            continue
        print("  %-12s %-7s %8.0f %8.0f %10d %12.4f"
              % (how, grp, st['sum_of_intersections'],
                 st['max_intersections'], st['intersecting_radii'],
                 st['enclosing_radius']))
    print("  %-12s %-7s %8s %8s %10s %12s"
          % ('SNT', '', _fmt(row.get('sum_of_intersections')),
             _fmt(row.get('max_intersections')),
             _fmt(row.get('intersecting_radii')),
             _fmt(row.get('enclosing_radius'))))
    # Where the two profiles part company, if they part at the end.
    snt_enc = as_float(row.get('enclosing_radius'))
    radii, counts, _s, _a = sholl_port.profile(
        cell, soma, pixel_size, step, how='midpoint', group='8')
    st = sholl_port.linear_stats(radii, counts)
    if st and snt_enc is not None and snt_enc == snt_enc:
        nz = np.nonzero(counts)[0]
        if len(nz):
            print("\n  tail of the profile (midpoint/8):")
            tol = (step if step > 0 else pixel_size) * 0.5
            for i in nz[-8:]:
                flag = "" if radii[i] <= snt_enc + tol else "   <-- past SNT"
                print("      r %8.4f   count %3d%s"
                      % (radii[i], counts[i], flag))
            keep = radii <= snt_enc + tol
            tr = sholl_port.linear_stats(radii[keep], counts[keep])
            print("\n  if the profile stopped at SNT's enclosing radius:")
            print("      sum %.0f   radii>0 %d   enclosing %.4f"
                  % (tr.get('sum_of_intersections', 0),
                     tr.get('intersecting_radii', 0),
                     tr.get('enclosing_radius', 0)))
            print("      SNT: sum %s   radii>0 %s   enclosing %s"
                  % (_fmt(row.get('sum_of_intersections')),
                     _fmt(row.get('intersecting_radii')),
                     _fmt(row.get('enclosing_radius'))))

    print()
    print("  Read it this way: if SNT's enclosing radius is close to ours "
          "but its\n  radii>0 is far smaller, its circles are spaced wider "
          "than ours. If the\n  enclosing radius itself differs, the "
          "circles start or stop elsewhere.\n  If both match and only the "
          "sum moves, the counting rule is the problem.")


def _fmt(v):
    f = as_float(v)
    if f is None or f != f:
        return '-'
    return "%.4f" % f if abs(f - round(f)) > 1e-9 else "%.0f" % f


def read_snt_profile(output_dir, mask_file):
    """SNT's own profile for a cell, if the Fiji run wrote one.

    The Fiji script now saves radius and intersection count per cell
    alongside its results. Where that file exists the comparison stops
    being inferential: the two profiles can be lined up radius by radius
    and the first row where they part company named outright.
    """
    import re as _re
    stem = _re.sub(r'\.tiff?$', '', mask_file)
    for sub in ('sholl_results', '.', 'sholl'):
        cand = os.path.join(output_dir, sub, stem + '_profile.csv')
        if os.path.exists(cand):
            try:
                with open(cand, newline='') as f:
                    rows = list(csv.DictReader(f))
                r = np.array([float(x['radius_um']) for x in rows])
                c = np.array([float(x['intersections']) for x in rows])
                return r, c
            except Exception:
                return None
    return None


def compare_profiles(snt, mine, step):
    """Where two profiles first disagree, and by how much overall."""
    sr, sc = snt
    mr, mc = mine
    print("\n  SNT's profile: %d radii, %.4f to %.4f"
          % (len(sr), sr[0] if len(sr) else 0, sr[-1] if len(sr) else 0))
    print("  ours         : %d radii, %.4f to %.4f"
          % (len(mr), mr[0] if len(mr) else 0, mr[-1] if len(mr) else 0))
    tol = step * 0.4
    first = None
    shown = 0
    print("\n  %>10s %>10s %>10s".replace('>', '')
          % ('radius', 'SNT', 'ours'))
    for i, r in enumerate(sr):
        j = int(np.argmin(np.abs(mr - r))) if len(mr) else -1
        got = mc[j] if j >= 0 and abs(mr[j] - r) <= tol else None
        if got is None or got != sc[i]:
            if first is None:
                first = r
            if shown < 12:
                print("  %10.4f %10.0f %10s   <-- differs"
                      % (r, sc[i], '-' if got is None else '%.0f' % got))
                shown += 1
    if first is None:
        print("  every radius agrees.")
    else:
        print("\n  first disagreement at radius %.4f (%.1f steps in)"
              % (first, (first - sr[0]) / step if step else 0))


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
    ap.add_argument('--cell', default=None,
                    help='dump one cell by name: the radii this builds and '
                         'what SNT recorded, which says whether the circles '
                         'or the counting is wrong')
    ap.add_argument('--column', default='sum_of_intersections',
                    help='the column to rank the combinations by')
    a = ap.parse_args()

    csv_path = a.csv or find_csv(a.output_dir)
    if not csv_path:
        sys.exit("Found no Sholl results under %s.\nLooked for %s and %s. "
                 "Run the Fiji Sholl analysis first, or\nname the file with "
                 "--csv."
                 % (a.output_dir, ", ".join(CSV_NAMES),
                    ", ".join(CSV_GLOBS)))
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

    combos = [(how, grp) for how in ('snt',)
              for grp in ('8', 'r2', '4', 'none')]
    # combo -> [cells, exact, worst relative difference]
    score = {c: [0, 0, 0.0] for c in combos}
    per_col = {c: {} for c in combos}
    overshoot = []
    loaded = 0

    for row in rows:
        if a.limit and loaded >= a.limit:
            break
        if a.cell and a.cell not in (row.get('cell_name') or
                                     row.get('mask_name') or ''):
            continue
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

        if a.cell:
            dump_cell(cell, soma, row, a.pixel_size, a.step, combos)
            snt_prof = read_snt_profile(a.output_dir, mask_file)
            if snt_prof is not None:
                mr, mc, _s, _x = sholl_port.profile(
                    cell, soma, a.pixel_size, a.step,
                    how='midpoint', group='8')
                nz = np.nonzero(mc)[0]
                if len(nz):
                    mr, mc = mr[nz[0]:nz[-1] + 1], mc[nz[0]:nz[-1] + 1]
                compare_profiles(snt_prof, (mr, mc),
                                 a.step if a.step > 0 else a.pixel_size)
            else:
                print("\n  No SNT profile file for this cell. The Fiji "
                      "script now writes one\n  per cell; re-run the Sholl "
                      "analysis with the current MMPS to get\n  a radius-by-"
                      "radius comparison instead of this one.")

        snt_enc = as_float(row.get('enclosing_radius'))
        if snt_enc is not None and snt_enc == snt_enc:
            r0, c0, _x, _y = sholl_port.profile(
                cell, soma, a.pixel_size, a.step, how='midpoint', group='8')
            s0 = sholl_port.linear_stats(r0, c0)
            if s0:
                eff = a.step if a.step > 0 else a.pixel_size
                overshoot.append(int(round(
                    (s0['enclosing_radius'] - snt_enc) / eff)))

        for combo in combos:
            how, grp = combo
            radii, counts, _sr, _sa = sholl_port.profile(
                cell, soma, a.pixel_size, a.step, how=how, group=grp)
            stats = sholl_port.linear_stats(radii, counts)
            stats.update(sholl_port.normalized_stats(radii, counts))
            stats.update(sholl_port.normalized_stats(radii, counts, (10, 90)))
            stats.update(sholl_port.polynomial_stats(radii, counts))
            for col in PROFILE_COLS:
                want = as_float(row.get(col))
                mine = stats.get(col)
                if want is None or mine is None or want != want:
                    continue
                raw = str(row.get(col, '')).strip()
                dec = len(raw.split('.', 1)[1]) if '.' in raw else 0
                d = abs(want - round(float(mine), dec))
                rel = d / max(abs(want), 1e-12)
                st = per_col[combo].setdefault(col, [0, 0, 0.0, []])
                st[0] += 1
                if rel <= 1e-6:
                    st[1] += 1
                else:
                    st[3].append((rel, row.get('mask_name')
                                  or row.get('cell_name') or mask_file,
                                  want, round(float(mine), dec)))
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

    if overshoot:
        import collections
        tally = collections.Counter(overshoot)
        print("\nHow much further our profile runs than SNT's, in steps:")
        for k in sorted(tally):
            print("    %+d steps : %d cell(s)%s"
                  % (k, tally[k], "" if k else "   (same)"))
        if len(tally) == 1:
            print("  The same every time, which is a rule rather than a "
                  "coincidence.")
        else:
            print("  Not constant, so it is not a fixed number of extra "
                  "circles.")
    print("\nEvery profile column under that combination:")
    print("%-28s %>8s %>10s %>14s".replace('>', '')
          % ('column', 'cells', 'exact', 'worst rel'))
    offenders = {}
    for col in PROFILE_COLS:
        st = per_col[best].get(col)
        if not st:
            continue
        n, ok, worst, bad = st
        print("%-28s %8d %10d %14.1e%s"
              % (col, n, ok, worst, '' if ok == n else '   <-- differs'))
        for rel, cell, want, mine in bad:
            offenders.setdefault(cell, []).append((col, want, mine, rel))

    # Which CELLS are not exact, rather than which columns. The columns all
    # come from one profile, so a cell that is wrong is wrong in most of
    # them at once, and naming it says where to look next.
    if offenders:
        print("\ncells that do not match, worst first:")
        for cell in sorted(offenders,
                           key=lambda c: -max(x[3] for x in offenders[c])):
            cols = offenders[cell]
            print("\n  %s" % cell)
            print("    %d of %d columns differ, worst %.1e"
                  % (len(cols), len(PROFILE_COLS),
                     max(x[3] for x in cols)))
            for col, want, mine, rel in sorted(cols, key=lambda x: -x[3])[:4]:
                print("      %-26s SNT %-12g ours %-12g" % (col, want, mine))
        print("\n  Run --cell with one of those names for its profile, "
              "radius by radius.")

    if score[best][1] == 0:
        print("\nNothing matched. The profile is being built differently "
              "somewhere\nelse -- the radii themselves, or the centre, "
              "rather than the counting.\nRun with --limit 1 on a cell and "
              "compare the radius range first.")


if __name__ == '__main__':
    main()
