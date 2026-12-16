#!/usr/bin/env python3
"""Measure every cell in Python and compare it, column by column, to Fiji.

Point this at an MMPS Output folder and the ImageJ results Fiji produced
from the same masks. It re-measures each cell with the ported code and
reports, per column, how many cells agree and by how much the worst one
differs -- then writes a verdict and the full numbers somewhere you can
open them.

    python3 tools/verify_against_fiji.py \\
        --output-dir "/Volumes/Expansion/.../1d/Output" \\
        --imagej-csv "/path/to/ImageJ_Combined_Results.csv"

With no --imagej-csv it looks for ImageJ_Combined_Results.csv inside the
Output folder. Reports go to the Desktop unless --report-dir says
otherwise. Use --jobs to spread the work across cores; the Sholl analysis
is seconds per cell, so 187 cells is tens of minutes on one core.

Three things worth knowing about how it judges agreement:

* Counts must match exactly. There is no tolerance on a number of
  branches.
* Lengths and areas are checked to one part in a billion, which is
  floating-point noise, not a tolerance for being nearly right.
* Two columns are expected to differ and are scored against a stated
  allowance rather than against zero: `kurtosis_fit` and the other
  figures derived from SNT's polynomial fit. That fit is numerically
  ill-conditioned -- the matrix's condition number runs to 1e33 against
  double precision's 1e16 -- so Java's optimiser and Python's land on
  slightly different coefficients from the same data. See
  docs/IMAGEJ_PORT.md.

It also checks whether Fiji's own shape columns are the pre-fix
constants, and if so says those columns cannot be compared rather than
reporting every cell as a failure.
"""

import argparse
import csv
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile scikit-image scipy")

try:
    from mmps_ij import (ij_port, shape_port, skeleton_port,
                         skeleton_graph, sholl_port)
except ImportError as exc:
    sys.exit("Could not import the measurement code (%s).\n"
             "Run this from the repository, after a git pull -- the modules "
             "moved into mmps_ij/." % exc)


# ---------------------------------------------------------------------
# what counts as agreement, per column
# ---------------------------------------------------------------------

EXACT_COUNTS = [
    'num_branches', 'num_junctions', 'num_end_points',
    'num_junction_voxels', 'num_slab_voxels', 'num_triple_points',
    'num_quadruple_points', 'fractal_num_scales',
    'fractal_foreground_pixels', 'primary_branches', 'intersecting_radii',
    'sum_of_intersections', 'max_intersections', 'polynomial_degree',
]

TIGHT = [
    'mask_area_um2', 'max_branch_length_um', 'avg_branch_length_um',
    'longest_shortest_path_um', 'total_skeleton_length_um',
    'skeleton_area_um2', 'branching_density',
    'fractal_dimension', 'fractal_r_squared', 'fractal_lacunarity_mean',
    'fractal_lacunarity_small', 'fractal_lacunarity_large',
    'fractal_foreground_area_um2',
    'hull_area_px', 'hull_area_um2', 'hull_perimeter_px',
    'hull_perimeter_um', 'hull_circularity', 'hull_density',
    'hull_max_span_px', 'hull_max_span_um', 'hull_span_ratio',
    'mean_of_intersections', 'median_of_intersections', 'skewness_sampled',
    'kurtosis_sampled', 'max_intersection_radius',
    'ramification_index_sampled', 'centroid_radius', 'centroid_value',
    'enclosing_radius', 'soma_area_um2', 'start_radius_um',
    'regression_coeff_semi_log', 'regression_coeff_log_log',
    'regression_intercept_semi_log', 'regression_intercept_log_log',
    'regression_coeff_semi_log_p10_p90', 'regression_coeff_log_log_p10_p90',
    'regression_intercept_semi_log_p10_p90',
    'regression_intercept_log_log_p10_p90',
]

# Known to differ, with the allowance stated rather than hidden.
LOOSE = {
    'kurtosis_fit': 0.05,
    'ramification_index_fit': 0.02,
    'mean_value': 0.02,
    'critical_value': 0.02,
    'critical_radius': 0.02,
}

SHAPE = ['mask_perimeter_um', 'mask_circularity', 'mask_aspect_ratio',
         'mask_roundness', 'mask_solidity']

TIGHT_REL = 1e-9

# The values every pre-fix run wrote into the shape columns, because a
# threshold is not a selection and Measure with no selection measures the
# whole 1920x1440 frame. If Fiji's column holds only these, it describes
# the image, not the cell, and there is nothing to compare against.
PREFIX_CONSTANTS = {
    'mask_perimeter_um': 6720.0,
    'mask_circularity': 0.008321501912137274,
    'mask_aspect_ratio': 1.3333333333333333,
    'mask_roundness': 0.7500000000799604,
    'mask_solidity': 1.0,
}


def printed_tolerance(text, value):
    """Half a unit in the last place Fiji actually printed.

    The CSV writer rounds: a fractal dimension comes out as `1.500721`
    whatever the double behind it was. Comparing that to a full-precision
    Python value at one part in a billion marks an exact agreement as a
    failure -- the first run of this script reported all 187 cells as
    differing on `fractal_dimension` at 4e-07, which is precisely the
    rounding quantum of six decimal places. No comparison can be tighter
    than the file it reads.
    """
    s = str(text).strip()
    if not s:
        return 0.0
    if 'e' in s.lower() or 'E' in s:
        return abs(value) * 1e-12
    if '.' in s:
        decimals = len(s.split('.')[-1])
        return 0.5 * (10.0 ** -decimals)
    return 0.5


def as_float(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == '' or s.upper() in ('NAN', 'NA', 'NONE'):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def find_soma(somas_dir, mask_file, soma_id):
    import re
    base = re.sub(r'_area\d+_mask\.tif$', '', mask_file)
    p = os.path.join(somas_dir, base + '_soma.tif')
    if os.path.exists(p):
        return p
    if soma_id and os.path.isdir(somas_dir):
        for f in sorted(os.listdir(somas_dir)):
            if f.endswith('_soma.tif') and soma_id in f:
                return os.path.join(somas_dir, f)
    return None


def read_mask(path):
    a = np.squeeze(np.asarray(tifffile.imread(path)))
    if a.ndim != 2:
        raise ValueError("not a 2D image")
    return a > 0


def measure_one(task):
    """Everything the ports produce for one cell. Runs in a worker."""
    mask_path, soma_path, pixel_size, prune = task
    out = {}
    try:
        mask = read_mask(mask_path)
    except Exception as exc:
        return {'_error': 'mask: %s' % exc}

    try:
        out.update(shape_port.shape_descriptors(mask, pixel_size))
        skel = skeleton_port.skeletonize_lee(mask)
        g = skeleton_graph.analyze(skel, pixel_size, prune_threshold=prune)
        for k in ('num_branches', 'num_junctions', 'num_end_points',
                  'num_junction_voxels', 'num_slab_voxels',
                  'num_triple_points', 'num_quadruple_points',
                  'max_branch_length_um', 'avg_branch_length_um',
                  'longest_shortest_path_um', 'total_skeleton_length_um'):
            out[k] = g[k]
        sa = g['skeleton_pixels'] * pixel_size ** 2
        out['skeleton_area_um2'] = sa
        ma = out.get('mask_area_um2', 0.0)
        out['branching_density'] = sa / ma if ma > 0 else 0
        out['_has_loop'] = bool(g.get('has_cycle'))
        out['_loop_broken'] = bool(g.get('cycle_pruned'))
    except Exception as exc:
        out['_error'] = 'skeleton: %s' % exc

    try:
        frac = ij_port.fractal_metrics(mask, pixel_size)
        if frac:
            out.update(frac)
        hull = ij_port.hull_metrics(mask, pixel_size)
        if hull:
            out.update(hull)
    except Exception as exc:
        out['_error'] = (out.get('_error', '') + '; fractal: %s' % exc).strip('; ')

    if soma_path:
        try:
            soma = read_mask(soma_path)
            radii, counts, start_rad, soma_area = sholl_port.profile(
                mask, soma, pixel_size)
            radii, counts = sholl_port.trim_zero_counts(radii, counts)
            out['start_radius_um'] = start_rad
            out['soma_area_um2'] = soma_area
            if len(radii):
                out.update(sholl_port.linear_stats(radii, counts))
                out.update(sholl_port.normalized_stats(radii, counts))
                out.update(sholl_port.normalized_stats(
                    radii, counts, percentile=(10, 90)))
                out.update(sholl_port.polynomial_stats(radii, counts))
        except Exception as exc:
            out['_error'] = (out.get('_error', '')
                             + '; sholl: %s' % exc).strip('; ')
    else:
        out['_no_soma'] = True
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Compare the Python measurements to Fiji's, cell by cell.")
    ap.add_argument('--output-dir', required=True,
                    help="the MMPS Output folder (holds masks/ and somas/)")
    ap.add_argument('--imagej-csv', default=None,
                    help="Fiji's ImageJ_Combined_Results.csv; by default "
                         "looked for inside the Output folder")
    ap.add_argument('--report-dir', default=None,
                    help="where to write the reports (default: Desktop)")
    ap.add_argument('--pixel-size', type=float, default=None,
                    help="microns per pixel; by default worked out from "
                         "Fiji's own numbers so it cannot be set wrong")
    ap.add_argument('--prune-threshold', type=float, default=1.0)
    ap.add_argument('--jobs', type=int, default=0,
                    help="worker processes (default: all cores but one)")
    ap.add_argument('--limit', type=int, default=0,
                    help="stop after this many cells, for a quick look")
    a = ap.parse_args()

    out_dir = os.path.expanduser(a.output_dir)
    masks_dir = os.path.join(out_dir, 'masks')
    somas_dir = os.path.join(out_dir, 'somas')
    if not os.path.isdir(masks_dir):
        sys.exit("No masks/ folder in %s.\nThis should be the MMPS Output "
                 "folder, the one that holds masks/ and somas/." % out_dir)

    csv_path = a.imagej_csv
    if not csv_path:
        for cand in (os.path.join(out_dir, 'ImageJ_Combined_Results.csv'),
                     os.path.join(out_dir, 'skeleton_results',
                                  'Skeleton_Analysis_Results.csv')):
            if os.path.isfile(cand):
                csv_path = cand
                break
    if not csv_path or not os.path.isfile(os.path.expanduser(csv_path)):
        sys.exit("Could not find Fiji's results. Pass --imagej-csv "
                 "/path/to/ImageJ_Combined_Results.csv")
    csv_path = os.path.expanduser(csv_path)

    report_dir = a.report_dir or os.path.join(os.path.expanduser('~'),
                                              'Desktop')
    report_dir = os.path.expanduser(report_dir)
    if not os.path.isdir(report_dir):
        os.makedirs(report_dir, exist_ok=True)

    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        present = set(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        sys.exit("%s has no rows." % csv_path)

    # Work the pixel size out of Fiji's own figures: the fractal columns
    # give a foreground pixel count and the same area in microns, so the
    # ratio is the pixel size squared. Being handed the wrong one by hand
    # would make every length disagree for no interesting reason.
    pixel_size = a.pixel_size
    if pixel_size is None:
        implied = []
        for r in rows:
            n = as_float(r.get('fractal_foreground_pixels'))
            ar = as_float(r.get('fractal_foreground_area_um2'))
            if n and ar:
                implied.append(math.sqrt(ar / n))
        if implied:
            pixel_size = round(sum(implied) / len(implied), 6)
        else:
            pixel_size = 0.104

    print("Fiji results : %s  (%d cells)" % (csv_path, len(rows)))
    print("masks        : %s" % masks_dir)
    print("somas        : %s%s" % (somas_dir,
                                   "" if os.path.isdir(somas_dir)
                                   else "   <-- MISSING, no Sholl"))
    print("pixel size   : %g um%s" % (pixel_size,
                                      "" if a.pixel_size
                                      else " (from Fiji's own numbers)"))
    print("reports      : %s\n" % report_dir)

    # Are Fiji's shape columns the pre-fix constants?
    shape_is_prefix = []
    for col, const in PREFIX_CONSTANTS.items():
        vals = {r.get(col, '') for r in rows}
        if len(vals) == 1:
            v = as_float(next(iter(vals)))
            if v is not None and abs(v - const) < 1e-9 * max(1.0, abs(const)):
                shape_is_prefix.append(col)

    # Build the task list.
    tasks, keep = [], []
    missing = []
    for r in rows:
        if a.limit and len(tasks) >= a.limit:
            break
        mask_file = (r.get('mask_file') or r.get('mask_name') or '').strip()
        if not mask_file:
            continue
        mp = os.path.join(masks_dir, mask_file)
        if not os.path.exists(mp):
            missing.append(mask_file)
            continue
        sp = (find_soma(somas_dir, mask_file, r.get('soma_id'))
              if os.path.isdir(somas_dir) else None)
        tasks.append((mp, sp, pixel_size, a.prune_threshold))
        keep.append(r)
    if not tasks:
        sys.exit("None of the %d mask files named in the CSV were found in "
                 "%s.\nFirst one looked for: %s"
                 % (len(rows), masks_dir,
                    (rows[0].get('mask_file') or '?')))
    if missing:
        print("%d mask file(s) named in the CSV are not in masks/; skipped."
              % len(missing))
        for m in missing[:3]:
            print("   %s" % m)

    jobs = a.jobs or max(1, (os.cpu_count() or 2) - 1)
    jobs = max(1, min(jobs, len(tasks)))
    print("Measuring %d cell%s on %d core%s...\n"
          % (len(tasks), '' if len(tasks) == 1 else 's',
             jobs, '' if jobs == 1 else 's'))

    started = time.time()
    results = [None] * len(tasks)
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, res in enumerate(pool.map(measure_one, tasks), 1):
                results[i - 1] = res
                if i % 10 == 0 or i == len(tasks):
                    el = time.time() - started
                    eta = el / i * (len(tasks) - i)
                    print("   %d/%d   %.0fs elapsed, ~%.0fs left"
                          % (i, len(tasks), el, eta))
    else:
        for i, t in enumerate(tasks, 1):
            results[i - 1] = measure_one(t)
            if i % 5 == 0 or i == len(tasks):
                el = time.time() - started
                print("   %d/%d   %.0fs elapsed, ~%.0fs left"
                      % (i, len(tasks), el, el / i * (len(tasks) - i)))

    # ---------------- compare ----------------
    # Only compare columns Fiji's file actually has. A skeleton-only
    # export has no fractal or Sholl columns at all, and treating those
    # as 187 disagreements would bury the real result -- the first run of
    # this script did exactly that.
    all_groups = ([(c, 'count', 0.0) for c in EXACT_COUNTS]
                  + [(c, 'tight', TIGHT_REL) for c in TIGHT]
                  + [(c, 'loose', tol) for c, tol in LOOSE.items()]
                  + [(c, 'shape', TIGHT_REL) for c in SHAPE])
    groups = [g for g in all_groups if g[0] in present]
    absent = [g[0] for g in all_groups if g[0] not in present]

    stats = {}
    diffs = []
    blanks = []
    loops = []
    errors = []
    for col, kind, tol in groups:
        stats[col] = {'kind': kind, 'tol': tol, 'n': 0, 'ok': 0,
                      'worst': 0.0, 'worst_cell': ''}

    for r, got in zip(keep, results):
        cell = (r.get('cell_name') or r.get('mask_file') or '?')
        if got.get('_error'):
            errors.append((cell, got['_error']))
        if got.get('_has_loop'):
            loops.append((cell, bool(got.get('_loop_broken'))))
        for col, kind, tol in groups:
            want = as_float(r.get(col))
            mine = as_float(got.get(col))
            if want is None and mine is None:
                continue
            if want is None or mine is None:
                # One side has a value for this CELL and the other does
                # not. For the polynomial columns that is the answer
                # rather than a fault: SNT found no fit, so there is
                # nothing to compare. For anything else it is recorded
                # but not scored, because a blank is not a wrong number.
                if kind != 'loose' and col != 'polynomial_degree':
                    blanks.append((cell, col, r.get(col, ''),
                                   got.get(col, '')))
                continue
            st = stats[col]
            st['n'] += 1
            if kind == 'count':
                good = abs(want - mine) < 0.5
                rel = abs(want - mine)
            else:
                absdiff = abs(want - mine)
                # Agreement is judged against whichever is looser: the
                # stated relative tolerance, or the precision Fiji wrote.
                allowed = max(tol * abs(want),
                              printed_tolerance(r.get(col), want))
                good = absdiff <= allowed
                rel = absdiff / abs(want) if want else absdiff
            if rel > st['worst']:
                st['worst'] = rel
                st['worst_cell'] = cell
            if good:
                st['ok'] += 1
            else:
                diffs.append((cell, col, want, mine, rel))

    # ---------------- report ----------------
    elapsed = time.time() - started
    lines = []

    def w(text=''):
        lines.append(text)

    w("MMPS: the Python measurements against Fiji's")
    w("=" * 68)
    w("")
    w("Fiji results   : %s" % csv_path)
    w("Masks          : %s" % masks_dir)
    w("Cells compared : %d" % len(tasks))
    w("Pixel size     : %g um" % pixel_size)
    w("Prune limit    : %g um" % a.prune_threshold)
    w("Measured in    : %.0f s on %d core(s)" % (elapsed, jobs))
    w("")
    if absent:
        w("%d column(s) are not in this file and were not compared:"
          % len(absent))
        for i in range(0, len(absent), 4):
            w("    " + ", ".join(absent[i:i + 4]))
        w("")

    def section(title, kinds):
        w(title)
        w("-" * 68)
        w("%-40s %6s %7s %12s" % ('column', 'cells', 'agree', 'worst'))
        any_row = False
        for col, kind, tol in groups:
            if kind not in kinds:
                continue
            st = stats[col]
            if not st['n']:
                continue
            any_row = True
            worst = ('%d' % st['worst'] if kind == 'count'
                     else '%.1e' % st['worst'])
            flag = '' if st['ok'] == st['n'] else '   <-- differs'
            w("%-40s %6d %7d %12s%s"
              % (col, st['n'], st['ok'], worst, flag))
        if not any_row:
            w("(nothing to compare)")
        w("")

    section("Counts, which must match exactly", {'count'})
    section("Lengths, areas and statistics, to 1 part in 1e9 or to the "
            "precision Fiji printed", {'tight'})
    section("Columns from SNT's ill-conditioned polynomial fit "
            "(allowance stated)", {'loose'})

    w("The five mask shape descriptors")
    w("-" * 68)
    if len(shape_is_prefix) == len(SHAPE):
        w("Not comparable from this file. Fiji's own values here are the")
        w("constants every run wrote before the selection fix:")
        for col in SHAPE:
            w("    %-24s %s" % (col, PREFIX_CONSTANTS[col]))
        w("They describe the whole 1920x1440 frame, identical for every")
        w("cell, not the cell. Re-running the FIXED Fiji script over these")
        w("same masks is what would let these five be checked.")
        w("")
        w("What Python measures for them, for the first few cells:")
        w("%-34s %10s %9s %9s %9s %9s"
          % ('cell', 'perim', 'circ', 'AR', 'round', 'solid'))
        for r, got in list(zip(keep, results))[:8]:
            cell = (r.get('cell_name') or '?')
            w("%-34s %10.3f %9.4f %9.4f %9.4f %9.4f"
              % (cell[-34:], got.get('mask_perimeter_um', 0),
                 got.get('mask_circularity', 0),
                 got.get('mask_aspect_ratio', 0),
                 got.get('mask_roundness', 0),
                 got.get('mask_solidity', 0)))
    else:
        section("", {'shape'})
    w("")

    if loops:
        w("Skeletons with a loop")
        w("-" * 68)
        broken = sum(1 for _c, b in loops if b)
        w("%d cell(s); %d had the loop broken and were re-analysed, as "
          "AnalyzeSkeleton does." % (len(loops), broken))
        w("Where a loop was found but not broken, end pruning had already")
        w("removed the vertex the search starts from. Fiji does the same, so")
        w("those cells still match it.")
        for cell, b in loops[:10]:
            w("    %-48s %s" % (cell[-48:],
                                'broken' if b else 'found, not broken'))
        w("")

    if blanks:
        by_col = {}
        for _cell, col, fv, mv in blanks:
            by_col.setdefault(col, 0)
            by_col[col] += 1
        w("Cells where only one side had a value")
        w("-" * 68)
        w("Recorded in the differences file but not scored: a blank is not")
        w("a wrong number.")
        for col, n in sorted(by_col.items()):
            w("    %-40s %d cell(s)" % (col, n))
        w("")

    if errors:
        w("Cells where an analysis failed")
        w("-" * 68)
        for cell, err in errors[:15]:
            w("    %-40s %s" % (cell[-40:], err[:80]))
        w("")

    # verdict
    compared = sum(st['n'] for col, st in stats.items()
                   if st['kind'] != 'shape')
    agreed = sum(st['ok'] for col, st in stats.items()
                 if st['kind'] != 'shape')
    bad_cols = sorted(col for col, st in stats.items()
                      if st['kind'] != 'shape' and st['n'] and
                      st['ok'] != st['n'])
    w("Verdict")
    w("=" * 68)
    w("%d of %d compared values agree (%.4f%%)."
      % (agreed, compared, 100.0 * agreed / max(compared, 1)))
    if not bad_cols:
        w("")
        w("Every column that can be compared agrees, within the allowances")
        w("stated above. The five shape descriptors remain unchecked for the")
        w("reason given, and nothing here says they are wrong -- only that")
        w("this file cannot settle them.")
    else:
        w("")
        w("These columns do not agree and should be looked at before relying")
        w("on the Python route for them:")
        for col in bad_cols:
            st = stats[col]
            w("    %-34s %d of %d, worst %s on %s"
              % (col, st['ok'], st['n'],
                 ('%d' % st['worst'] if st['kind'] == 'count'
                  else '%.2e' % st['worst']), st['worst_cell'][-30:]))
    w("")

    stamp = time.strftime('%Y-%m-%d_%H%M')
    summary_path = os.path.join(
        report_dir, 'MMPS_python_vs_fiji_%s.txt' % stamp)
    with open(summary_path, 'w') as f:
        f.write("\n".join(lines) + "\n")

    diff_path = os.path.join(
        report_dir, 'MMPS_python_vs_fiji_differences_%s.csv' % stamp)
    with open(diff_path, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['cell_name', 'column', 'fiji', 'python',
                     'relative_difference'])
        for cell, col, want, mine, rel in diffs:
            wr.writerow([cell, col, want, mine, '%.6e' % rel])
        for cell, col, fv, mv in blanks:
            wr.writerow([cell, col, fv, mv, 'one side blank'])

    values_path = os.path.join(
        report_dir, 'MMPS_python_values_%s.csv' % stamp)
    cols = []
    for got in results:
        for k in got:
            if not k.startswith('_') and k not in cols:
                cols.append(k)
    with open(values_path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['cell_name', 'mask_file'] + cols,
                            extrasaction='ignore')
        wr.writeheader()
        for r, got in zip(keep, results):
            row = dict(got)
            row['cell_name'] = r.get('cell_name', '')
            row['mask_file'] = r.get('mask_file', '')
            wr.writerow(row)

    print("\n".join(lines))
    print("Written to your %s:" % os.path.basename(report_dir))
    print("   %s" % os.path.basename(summary_path))
    print("   %s   (%d row%s)" % (os.path.basename(diff_path), len(diffs),
                                  '' if len(diffs) == 1 else 's'))
    print("   %s" % os.path.basename(values_path))
    return 0 if not bad_cols else 1


if __name__ == '__main__':
    sys.exit(main())
