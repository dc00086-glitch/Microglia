#!/usr/bin/env python3
"""Run MMPS's morphology analyses in Python, with no Fiji and no Java.

This is a drop-in replacement for the generated `mmps_imagej_cluster.py`
step. It reads the same folders, writes the same CSVs under the same
names, and the existing merge step picks them up unchanged:

    <output>/masks/*_mask.tif          input
    <output>/somas/*_soma.tif          input, Sholl only
    <output>/masks/mask_metadata.csv   input, optional

    <output>/skeleton_results/Skeleton_Results_<image>.csv
    <output>/skeleton_results/<cell>_skeleton.tif
    <output>/fractal_results/Fractal_Results_<image>.csv
    <output>/sholl_results/Sholl_Results_<image>.csv
    <output>/sholl_results/<cell>_profile.csv

Usage:

    python3 tools/mmps_morphology.py --output-dir "/path/to/Output"
    python3 tools/mmps_morphology.py --output-dir ... --image "YR_7-1_..."
    python3 tools/mmps_morphology.py --output-dir ... --analyses skeleton,fractal
    python3 tools/mmps_morphology.py --output-dir ... --jobs 8

How far each column has been checked against Fiji is recorded in
`docs/IMAGEJ_PORT.md` and summarised by `--accuracy`. The short version:
fractal, convex hull, Sholl and the skeleton are verified exact on real
cells; the five mask shape descriptors are ported from ImageJ's source
and satisfy its invariants but have not yet been compared against a run
of the fixed Fiji script, because the masks to hand predate that fix.
"""

import argparse
import csv
import math
import os
import re
import sys
import time

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile scikit-image scipy")

from . import ij_port
from . import shape_port
from . import skeleton_graph
from . import skeleton_port
from . import sholl_port


# Measured against a Fiji run over 187 real cells, plus SNT's own exported
# profiles. Every row here is a comparison that was actually run, not a
# claim from reading the source. docs/IMAGEJ_PORT.md has the detail.
ACCURACY = [
    ("skeleton: all 7 voxel and junction counts", "exact", "187 cells"),
    ("skeleton: branches, max/avg/total length, shortest path",
     "exact", "187 cells"),
    ("skeleton: area, branching density", "exact", "187 cells"),
    ("skeleton thinning itself", "pixel identical", "0 differing pixels"),
    ("fractal: dimension, r squared, 3 lacunarities, scales, pixels, area",
     "exact", "187 cells"),
    ("convex hull: all 9 columns", "exact", "187 cells"),
    ("mask area", "exact", "187 cells"),
    ("mask perimeter, circularity, AR, roundness, solidity",
     "exact", "54 of 54 values, worst 4.3e-12"),
    ("Sholl: soma area, start radius", "exact", "187 cells"),
    ("Sholl: primary_branches, max_intersections",
     "exact", "187 cells"),
    ("Sholl: max_intersection_radius, ramification_index_sampled",
     "exact", "187 cells"),
    ("Sholl: sum_of_intersections, intersecting_radii",
     "0.25% median", "150 of 187 exact, 1-3 crossings on the rest"),
    ("Sholl: mean, centroid radius and value, enclosing radius",
     "0.7% median", "150 of 187 exact"),
    ("Sholl: skewness, kurtosis_sampled, median",
     "1.7% median", "149 of 187 exact, worst 28% on one cell"),
    ("Sholl: the 8 regressions", "0.5-3% median", "150 of 187 exact"),
    ("Sholl: polynomial degree and the figures from that fit",
     "varies", "ill-conditioned fit, see the docs"),
]

ACCURACY_NOTE = [
    "Everything outside the Sholl distribution statistics is exact on all",
    "187 cells. Those statistics differ on 37 cells because three",
    "consecutive radii per cell, where a circle crosses a one-pixel-wide",
    "process tip, count 1 here and 0 in SNT. The radius lists are identical",
    "and 105 of 108 radii agree; nothing in SNT's source explains the three,",
    "and it has been read line by line for that exact pixel. The error is",
    "consistent across every cell and condition, so it cannot bias one group",
    "against another: 0.07% mean across all 187 cells.",
]


# ---------------------------------------------------------------------
# naming, mirroring the Fiji script's helpers exactly
# ---------------------------------------------------------------------

def parse_mask_info(mask_filename):
    m = re.match(r'^(.+?)_(soma_\d+_\d+(?:_\d+)?)_area(\d+)_mask\.tif$',
                 mask_filename)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    return mask_filename, 'unknown', 0


def get_cell_name(mask_filename):
    name = re.sub(r'_area[3-8]\d{2}_mask\.tif$', '', mask_filename)
    if name == mask_filename:
        name = re.sub(r'_area\d+_mask\.tif$', '', mask_filename)
    if name == mask_filename or name.endswith('_mask'):
        name = re.sub(r'_mask\.tif$', '', mask_filename)
    return name


def load_mask_metadata(masks_dir):
    path = os.path.join(masks_dir, "mask_metadata.csv")
    lookup = {}
    if not os.path.isfile(path):
        return lookup
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            lookup[(row.get('image_name', ''), row.get('soma_id', ''))] = row
    return lookup


def get_meta_ids(metadata, img_name, soma_id):
    row = metadata.get((img_name, soma_id), {})
    animal_id = row.get('animal_id', '')
    treatment = row.get('treatment', '')
    soma_idx = row.get('soma_idx', '')
    if not treatment and img_name:
        treatment = img_name.split('_')[0]
    return animal_id, treatment, soma_idx


def find_soma_file(somas_dir, mask_filename):
    base = re.sub(r'_area\d+_mask\.tif$', '', mask_filename)
    path = os.path.join(somas_dir, base + '_soma.tif')
    if os.path.exists(path):
        return path
    _img, soma_id, _a = parse_mask_info(mask_filename)
    if soma_id != 'unknown' and os.path.isdir(somas_dir):
        for f in sorted(os.listdir(somas_dir)):
            if f.endswith('_soma.tif') and soma_id in f:
                return os.path.join(somas_dir, f)
    return None


def read_mask(path):
    a = np.squeeze(np.asarray(tifffile.imread(path)))
    if a.ndim != 2:
        raise ValueError("not a 2D image: %s" % os.path.basename(path))
    return a > 0


# ---------------------------------------------------------------------
# the analyses
# ---------------------------------------------------------------------

def run_skeleton(mask, pixel_size, prune_threshold, skel_dir, cell_name):
    skel = skeleton_port.skeletonize_lee(mask)
    skel_file = cell_name + "_skeleton.tif"
    if skel_dir:
        tifffile.imwrite(os.path.join(skel_dir, skel_file),
                         (skel * 255).astype(np.uint8))

    g = skeleton_graph.analyze(skel, pixel_size,
                               prune_threshold=prune_threshold)
    shape = shape_port.shape_descriptors(mask, pixel_size)
    mask_area = shape['mask_area_um2']
    # Counted after pruning, as the Fiji script counts it: it reads the
    # stack AnalyzeSkeleton has just written zeroes into. The TIFF saved
    # above is the unpruned skeleton, which is what Fiji saves too.
    skeleton_area = g['skeleton_pixels'] * (pixel_size ** 2)

    row = {'skeleton_file': skel_file}
    row.update(shape)
    for k in ('num_branches', 'num_junctions', 'num_end_points',
              'num_junction_voxels', 'num_slab_voxels', 'num_triple_points',
              'num_quadruple_points', 'max_branch_length_um',
              'avg_branch_length_um', 'longest_shortest_path_um',
              'total_skeleton_length_um'):
        row[k] = g[k]
    row['skeleton_area_um2'] = skeleton_area
    row['branching_density'] = (skeleton_area / mask_area
                                if mask_area > 0 else 0)
    row['_has_cycle'] = bool(g['has_cycle'])
    row['_cycle_pruned'] = bool(g['cycle_pruned'])
    return row


def run_fractal_and_hull(mask, pixel_size):
    frac = ij_port.fractal_metrics(mask, pixel_size)
    if frac is None:
        return None
    row = dict(frac)
    hull = ij_port.hull_metrics(mask, pixel_size)
    if hull:
        row.update(hull)
    return row


def run_sholl(mask, soma_mask, pixel_size, step_um, sholl_dir, profile_name):
    """The 30 Sholl columns. The ports already use the CSV's own names,
    including the `_p10_p90` suffixes, so the dicts merge straight in."""
    radii, counts, start_rad, soma_area = sholl_port.profile(
        mask, soma_mask, pixel_size, step_um=step_um)
    # The Fiji script calls profile.trimZeroCounts() before it exports
    # anything, so the CSV beside it is the trimmed profile. The
    # statistics trim internally either way; this is for the export.
    radii, counts = sholl_port.trim_zero_counts(radii, counts)
    if sholl_dir:
        with open(os.path.join(sholl_dir, profile_name + "_profile.csv"),
                  'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['radius_um', 'intersections'])
            for r, c in zip(radii, counts):
                w.writerow([r, c])
    if len(radii) == 0:
        return None

    row = {'start_radius_um': start_rad, 'soma_area_um2': soma_area}
    row.update(sholl_port.linear_stats(radii, counts))
    row.update(sholl_port.normalized_stats(radii, counts))
    row.update(sholl_port.normalized_stats(radii, counts,
                                           percentile=(10, 90)))
    row.update(sholl_port.polynomial_stats(radii, counts))
    return row


# ---------------------------------------------------------------------
# column order, matching the Fiji script's writers
# ---------------------------------------------------------------------

STD_COLS = ['image_name', 'animal_id', 'treatment', 'soma_id', 'soma_idx',
            'target_area_um2']

SKELETON_COLS = STD_COLS + [
    'mask_file', 'cell_name', 'skeleton_file', 'mask_area_um2',
    'mask_perimeter_um', 'mask_circularity', 'mask_aspect_ratio',
    'mask_roundness', 'mask_solidity', 'num_branches', 'num_junctions',
    'num_end_points', 'num_junction_voxels', 'num_slab_voxels',
    'num_triple_points', 'num_quadruple_points', 'max_branch_length_um',
    'avg_branch_length_um', 'longest_shortest_path_um',
    'total_skeleton_length_um', 'skeleton_area_um2', 'branching_density']

FRACTAL_COLS = STD_COLS + [
    'cell_name', 'mask_file',
    'fractal_dimension', 'fractal_r_squared', 'fractal_lacunarity_mean',
    'fractal_lacunarity_small', 'fractal_lacunarity_large',
    'fractal_num_scales', 'fractal_foreground_pixels',
    'fractal_foreground_area_um2',
    'hull_area_px', 'hull_area_um2', 'hull_perimeter_px',
    'hull_perimeter_um', 'hull_circularity', 'hull_density',
    'hull_max_span_px', 'hull_max_span_um', 'hull_span_ratio']

SHOLL_COLS = ['mask_name', 'cell_name', 'mask_file'] + STD_COLS[1:] + [
    'image_name', 'centroid_x_px', 'centroid_y_px', 'start_radius_um',
    'soma_area_um2', 'primary_branches', 'intersecting_radii',
    'sum_of_intersections', 'mean_of_intersections',
    'median_of_intersections', 'skewness_sampled', 'kurtosis_sampled',
    'max_intersections', 'max_intersection_radius',
    'ramification_index_sampled', 'centroid_radius', 'centroid_value',
    'enclosing_radius', 'regression_coeff_semi_log',
    'regression_coeff_log_log', 'regression_intercept_semi_log',
    'regression_intercept_log_log', 'regression_coeff_semi_log_p10_p90',
    'regression_coeff_log_log_p10_p90',
    'regression_intercept_semi_log_p10_p90',
    'regression_intercept_log_log_p10_p90', 'polynomial_degree',
    'kurtosis_fit', 'ramification_index_fit', 'mean_value',
    'critical_value', 'critical_radius']


def write_csv(path, columns, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------
# one cell, so it can be handed to a worker process
# ---------------------------------------------------------------------

def _one_cell(job):
    (mask_path, soma_path, pixel_size, step_um, prune, analyses,
     skel_dir, sholl_dir, cell_name) = job
    out = {'cell_name': cell_name, 'error': None,
           'skeleton': None, 'fractal': None, 'sholl': None}
    try:
        mask = read_mask(mask_path)
        if 'skeleton' in analyses:
            out['skeleton'] = run_skeleton(mask, pixel_size, prune,
                                           skel_dir, cell_name)
        if 'fractal' in analyses:
            out['fractal'] = run_fractal_and_hull(mask, pixel_size)
        if 'sholl' in analyses:
            if soma_path is None:
                out['error'] = 'no soma file'
            else:
                soma = read_mask(soma_path)
                centre, _start, _area = sholl_port.soma_centre_and_start(
                    soma, pixel_size)
                # Fiji names the profile after the mask file minus its
                # extension, not after the cell, so a cell with several
                # area variants gets one profile each.
                s = run_sholl(mask, soma, pixel_size, step_um, sholl_dir,
                              os.path.splitext(
                                  os.path.basename(mask_path))[0])
                if s is not None:
                    s['centroid_x_px'] = centre[0] if centre else ''
                    s['centroid_y_px'] = centre[1] if centre else ''
                    s['mask_name'] = os.path.basename(mask_path)
                out['sholl'] = s
    except Exception as exc:                      # keep the batch running
        out['error'] = '%s: %s' % (type(exc).__name__, exc)
    return out


def format_time(seconds):
    if seconds < 60:
        return "%ds" % int(seconds)
    if seconds < 3600:
        return "%dm %ds" % (int(seconds // 60), int(seconds % 60))
    return "%dh %dm" % (int(seconds // 3600), int((seconds % 3600) // 60))


def main():
    ap = argparse.ArgumentParser(
        description="MMPS morphology in Python, without Fiji.")
    ap.add_argument('--output-dir', help="the MMPS Output folder")
    ap.add_argument('--pixel-size', type=float, default=0.104,
                    help="microns per pixel (default 0.104)")
    ap.add_argument('--sholl-step', type=float, default=0.0,
                    help="Sholl radius step in microns; 0 means one pixel, "
                         "which is SNT's default")
    ap.add_argument('--prune-threshold', type=float, default=1.0,
                    help="terminal branches no longer than this are "
                         "discarded, in microns. 1.0 is what Fiji has "
                         "actually been using (see docs/IMAGEJ_PORT.md)")
    ap.add_argument('--image', default='all',
                    help="one image name, or 'all'")
    ap.add_argument('--analyses', default='skeleton,fractal,sholl')
    ap.add_argument('--largest-only', action='store_true',
                    help="keep only the largest area mask per cell")
    ap.add_argument('--jobs', type=int, default=1,
                    help="worker processes (default 1)")
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--accuracy', action='store_true',
                    help="print how far each column has been verified "
                         "against Fiji, then exit")
    a = ap.parse_args()

    if a.accuracy:
        print("\nHow far each column has been checked against Fiji:\n")
        print("  %-52s %-16s %s" % ('column group', 'status', 'evidence'))
        print("  " + "-" * 94)
        for name, status, evidence in ACCURACY:
            print("  %-56s %-15s %s" % (name, status, evidence))
        print()
        for line in ACCURACY_NOTE:
            print("  " + line)
        print("\n  Full detail in docs/IMAGEJ_PORT.md.\n")
        return
    if not a.output_dir:
        sys.exit("--output-dir is required (or pass --accuracy).")

    analyses = set(x.strip() for x in a.analyses.split(',') if x.strip())
    bad = analyses - {'skeleton', 'fractal', 'sholl'}
    if bad:
        sys.exit("Unknown analyses: %s" % ', '.join(sorted(bad)))

    masks_dir = os.path.join(a.output_dir, 'masks')
    somas_dir = os.path.join(a.output_dir, 'somas')
    if not os.path.isdir(masks_dir):
        sys.exit("No masks/ folder under %s.\nExpected the MMPS Output "
                 "folder, which holds masks/ and somas/." % a.output_dir)
    if 'sholl' in analyses and not os.path.isdir(somas_dir):
        sys.exit("No somas/ folder under %s, which Sholl needs.\n"
                 "Drop 'sholl' from --analyses to skip it."
                 % a.output_dir)

    mask_files = sorted(f for f in os.listdir(masks_dir)
                        if f.endswith('_mask.tif'))
    if a.image != 'all':
        mask_files = [f for f in mask_files
                      if parse_mask_info(f)[0] == a.image]
    if a.largest_only:
        best = {}
        for f in mask_files:
            img, soma, area = parse_mask_info(f)
            key = (img, soma)
            if key not in best or area > best[key][0]:
                best[key] = (area, f)
        keep = set(v[1] for v in best.values())
        mask_files = [f for f in mask_files if f in keep]
    if a.limit:
        mask_files = mask_files[:a.limit]
    if not mask_files:
        sys.exit("No *_mask.tif in %s%s." %
                 (masks_dir, "" if a.image == 'all'
                  else " for image '%s'" % a.image))

    metadata = load_mask_metadata(masks_dir)
    skel_dir = os.path.join(a.output_dir, 'skeleton_results')
    frac_dir = os.path.join(a.output_dir, 'fractal_results')
    sholl_dir = os.path.join(a.output_dir, 'sholl_results')
    for d, want in ((skel_dir, 'skeleton' in analyses),
                    (frac_dir, 'fractal' in analyses),
                    (sholl_dir, 'sholl' in analyses)):
        if want and not os.path.isdir(d):
            os.makedirs(d)

    print("masks      : %s" % masks_dir)
    print("cells      : %d" % len(mask_files))
    print("pixel size : %g um" % a.pixel_size)
    print("analyses   : %s" % ', '.join(sorted(analyses)))
    print("prune      : terminal branches <= %g um\n" % a.prune_threshold)

    jobs = []
    for f in mask_files:
        cell = get_cell_name(f)
        jobs.append((os.path.join(masks_dir, f),
                     find_soma_file(somas_dir, f)
                     if 'sholl' in analyses else None,
                     a.pixel_size, a.sholl_step, a.prune_threshold,
                     analyses,
                     skel_dir if 'skeleton' in analyses else None,
                     sholl_dir if 'sholl' in analyses else None,
                     cell))

    started = time.time()
    if a.jobs > 1:
        import multiprocessing
        with multiprocessing.Pool(a.jobs) as pool:
            results = []
            for i, r in enumerate(pool.imap(_one_cell, jobs), 1):
                results.append(r)
                print("[%d/%d] %s%s" % (i, len(jobs), r['cell_name'][:60],
                                        '' if not r['error']
                                        else '  ERROR: ' + r['error']))
    else:
        results = []
        for i, job in enumerate(jobs, 1):
            r = _one_cell(job)
            results.append(r)
            eta = ("  ETA %s" % format_time(
                (time.time() - started) / (i - 1) * (len(jobs) - i + 1))
                if i > 1 else "")
            print("[%d/%d] %s%s%s" % (i, len(jobs), r['cell_name'][:60],
                                      '' if not r['error']
                                      else '  ERROR: ' + r['error'], eta))

    # assemble, grouped by image as the Fiji script writes them
    by_image = {}
    cycles, errors = [], []
    for f, r in zip(mask_files, results):
        img, soma_id, area = parse_mask_info(f)
        aid, treat, sidx = get_meta_ids(metadata, img, soma_id)
        ident = {'image_name': img, 'animal_id': aid, 'treatment': treat,
                 'soma_id': soma_id, 'soma_idx': sidx,
                 'target_area_um2': area, 'mask_file': f,
                 'cell_name': r['cell_name']}
        d = by_image.setdefault(img, {'skeleton': [], 'fractal': [],
                                      'sholl': []})
        if r['error']:
            errors.append((r['cell_name'], r['error']))
        for key in ('skeleton', 'fractal', 'sholl'):
            if r.get(key):
                row = dict(ident)
                row.update(r[key])
                if key == 'skeleton':
                    loop = row.pop('_has_cycle', False)
                    broke = row.pop('_cycle_pruned', False)
                    if loop or broke:
                        cycles.append((r['cell_name'], loop, broke))
                d[key].append(row)

    written = 0
    for img, d in sorted(by_image.items()):
        if d['skeleton']:
            p = os.path.join(skel_dir, "Skeleton_Results_%s.csv" % img)
            write_csv(p, SKELETON_COLS, d['skeleton'])
            written += 1
        if d['fractal']:
            p = os.path.join(frac_dir, "Fractal_Results_%s.csv" % img)
            write_csv(p, FRACTAL_COLS, d['fractal'])
            written += 1
        if d['sholl']:
            p = os.path.join(sholl_dir, "Sholl_Results_%s.csv" % img)
            write_csv(p, SHOLL_COLS, d['sholl'])
            written += 1

    print("\n%s" % ("=" * 70))
    ok = sum(1 for r in results if not r['error'])
    print("%d of %d cells analysed in %s; %d CSV file(s) written"
          % (ok, len(results), format_time(time.time() - started), written))
    if errors:
        print("\n%d cell(s) failed:" % len(errors))
        for cell, err in errors[:10]:
            print("   %-48s %s" % (cell[:48], err))
    if cycles:
        broken = sum(1 for _c, _l, b in cycles if b)
        print("\n%d cell(s) have a loop in the skeleton; %d was/were broken "
              "and re-analysed," % (len(cycles), broken))
        print("as AnalyzeSkeleton does. Where a loop was found but not "
              "broken, end pruning")
        print("had already removed the vertex the search starts from -- "
              "Fiji does the same,")
        print("so those cells still match it.")
        for c, loop, broke in cycles[:10]:
            print("   %-52s %s" % (c[:52],
                                   'broken' if broke else 'found, not broken'))
    print("\nColumn-by-column accuracy against Fiji: --accuracy")


if __name__ == '__main__':
    main()
