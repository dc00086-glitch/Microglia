#!/usr/bin/env python3
"""Re-measure finished MMPS mask folders into one sheet, largest mask per cell.

Takes Output folders that already hold masks/ and somas/ -- a study's worth
of them, each with its own day and group -- and produces a single CSV with
one row per cell, ready for the full-pipeline R script.

It does NOT need the original images. Everything is computed from the mask
and soma TIFFs already on disk, so a study measured months ago can be
re-measured today without reopening MMPS.

What it computes per cell, from the LARGEST mask:
  shape      mask_area, perimeter, roundness, eccentricity, soma_area,
             avg_centroid_distance, major/minor_axis_um, polarity_index,
             principal_angle, soma_cell_ratio, and the mask_* descriptors
  skeleton   branches, junctions, lengths, branching density
  fractal    dimension, lacunarity, and the convex hull columns
  sholl      intersections, regression fits, ramification index

Configure the folders in FOLDERS below, then:

    python3 tools/batch_from_masks.py --out ~/Desktop/AllCells.csv

    # a dry run that only reports what it found
    python3 tools/batch_from_masks.py --list

    # faster, if the machine has the cores for it
    python3 tools/batch_from_masks.py --out ~/Desktop/AllCells.csv --jobs 6
"""

import argparse
import csv
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                               # noqa: E402
from skimage import measure                                      # noqa: E402

from mmps_ij import runner, shape_port                           # noqa: E402

# =====================================================================
# THE FOLDERS
# =====================================================================
# Each entry: the Output folder, and the labels that folder stands for.
# `group` of None means read it from the image name, which is how the
# injury folders are organised; the Sham folder is all one group.

STUDY = "/Volumes/Expansion/CCI Young Rat NL1 Study Data/Raw Data"

FOLDERS = [
    dict(path="%s/TREM2 IBA1 Cortex CCI 63x/1d/Output" % STUDY,
         anatomy="Cortex", day="1", group=None),
    dict(path="%s/TREM2 IBA1 Cortex CCI 63x/3d/Output" % STUDY,
         anatomy="Cortex", day="3", group=None),
    dict(path="%s/TREM2 IBA1 Cortex CCI 63x/7d/Output" % STUDY,
         anatomy="Cortex", day="7", group=None),
    dict(path="%s/TREM2 IBA1 Cortex CCI 63x/28d/Output" % STUDY,
         anatomy="Cortex", day="28", group=None),
    dict(path="%s/LCN2/Sham Cortex 63x/Output" % STUDY,
         anatomy="Cortex", day="Sham", group="Sham"),
]

PIXEL_SIZE = 0.104          # um per pixel at 63x
PRUNE_UM = 1.0              # what Fiji has actually been using
SHOLL_STEP = 0.0            # 0 = one pixel, SNT's default


# =====================================================================
# METADATA FROM THE IMAGE NAME
# =====================================================================

def parse_group(img_name):
    """Vehicle / NL-1 / Sham out of a file name.

    The names in this study put the group in the middle, in whichever case
    and with whichever separator the day's folder happened to use:
    YR_13-1_V_1d__Slice_1, YR_14-0_1d_NL-1__Slice_2, Yr_13-0_1d_Nl-1__...
    """
    n = ' ' + re.sub(r'[_\-.]+', ' ', str(img_name)).lower() + ' '
    if re.search(r'\bnl\s*1\b', n):
        return 'NL-1'
    if re.search(r'\bsham\b|\bsh\b', n):
        return 'Sham'
    if re.search(r'\bveh(icle)?\b|\bv\b', n):
        return 'Vehicle'
    return ''


def parse_animal(img_name):
    """YR 13-1 from YR_13-1_V_1d__Slice_1, YR 41-0 from 41-0_Sham_CCI__.

    The YR is OPTIONAL. The Sham folder comes from a different study and
    its names start straight in on the number. Requiring the prefix put
    every Sham cell under one blank id: one animal, hundreds of cells,
    which left the heatmap with no testable comparison and the injury
    score with no anchor to hold an animal out against.
    """
    m = re.search(r'(?:[Yy][Rr][\s_-]*)?(\d{1,3})\s*-\s*(\d{1,2})(?!\d)',
                  str(img_name))
    if not m:
        return ''
    return 'YR %s-%s' % (m.group(1), m.group(2))


# =====================================================================
# THE SHAPE METRICS, AS MMPSv2.12.py COMPUTES THEM
# =====================================================================

def shape_metrics(mask, soma_area_um2, pixel_size):
    """The simple morphology block, mirroring _calculate_morphology_params.

    Kept deliberately parallel to the app: same regionprops, same axis
    definitions, same four extremity points for avg_centroid_distance, and
    the same blank soma_area when there is no outline, since a fabricated
    stand-in there feeds a soma_cell_ratio of exactly 0.1 downstream.
    """
    out = {}
    lab = measure.label(mask.astype(np.uint8))
    props = measure.regionprops(lab)
    if not props:
        return {k: 0 for k in (
            'perimeter', 'mask_area', 'eccentricity', 'roundness',
            'avg_centroid_distance', 'soma_area', 'polarity_index',
            'principal_angle', 'major_axis_um', 'minor_axis_um')}
    p = max(props, key=lambda r: r.area)

    out['mask_area'] = p.area * pixel_size * pixel_size
    out['perimeter'] = p.perimeter * pixel_size

    major = p.axis_major_length * pixel_size
    minor = p.axis_minor_length * pixel_size
    ratio = (minor / major) if major > 0 else 0.0
    out['eccentricity'] = (np.sqrt(1 - ratio ** 2)
                           if 0 < ratio <= 1 else 0.0)
    out['roundness'] = ratio ** 2 if major > 0 else 0.0

    centroid = np.array(p.centroid)
    coords = np.array(p.coords)
    ext = np.array([coords[coords[:, 0].argmin()],
                    coords[coords[:, 0].argmax()],
                    coords[coords[:, 1].argmin()],
                    coords[coords[:, 1].argmax()]])
    d = np.sqrt(np.sum((ext - centroid) ** 2, axis=1))
    out['avg_centroid_distance'] = float(np.mean(d)) * pixel_size

    out['soma_area'] = ('' if soma_area_um2 is None
                        else float(soma_area_um2))

    # Polarity, by PCA on the mask coordinates.
    centered = coords - centroid
    if len(centered) >= 3:
        cov = np.cov(centered.T)
        vals, vecs = np.linalg.eigh(cov)
        mx, mn = vals[-1], vals[0]
        vec = vecs[:, -1]
        out['polarity_index'] = round(1.0 - (mn / mx), 4) if mx > 0 else 0
        out['principal_angle'] = round(
            np.degrees(np.arctan2(vec[0], vec[1])) % 180, 2)
        # FULL axis length, 4 * sqrt(eigenvalue), which is what skimage's
        # axis_major_length gives and what the roundness above is built on.
        out['major_axis_um'] = round(4 * np.sqrt(mx) * pixel_size, 4)
        out['minor_axis_um'] = round(4 * np.sqrt(mn) * pixel_size, 4)
    else:
        for k in ('polarity_index', 'principal_angle',
                  'major_axis_um', 'minor_axis_um'):
            out[k] = 0

    sa = out['soma_area']
    out['soma_cell_ratio'] = (sa / out['mask_area']
                              if sa != '' and out['mask_area'] > 0 else '')
    return out


def soma_area_of(soma_path, pixel_size):
    """Soma area in um2, or None when there is no outline for this cell."""
    if not soma_path or not os.path.exists(soma_path):
        return None
    try:
        m = runner.read_mask(soma_path)
    except Exception:
        return None
    n = int(m.sum())
    return n * pixel_size * pixel_size if n else None


# =====================================================================
# ONE CELL
# =====================================================================

def measure_cell(job):
    (mask_path, soma_path, px, folder_labels) = job
    img, soma_id, area = runner.parse_mask_info(os.path.basename(mask_path))
    row = {
        'image_name': img,
        'soma_id': soma_id,
        'target_area_um2': area,
        'mask_file': os.path.basename(mask_path),
        'anatomy': folder_labels['anatomy'],
        'day': folder_labels['day'],
        'animal_id': parse_animal(img),
        'group': folder_labels['group'] or parse_group(img),
    }
    row['treatment'] = row['group']
    try:
        mask = runner.read_mask(mask_path)
    except Exception as e:
        row['error'] = str(e)
        return row

    row.update(shape_metrics(mask, soma_area_of(soma_path, px), px))

    # The mask_* descriptors the port already provides.
    try:
        row.update(shape_port.shape_descriptors(mask, px))
    except Exception as e:
        row['error'] = 'shape: %s' % e

    r = runner._one_cell((mask_path, soma_path, px, SHOLL_STEP, PRUNE_UM,
                          {'skeleton', 'fractal', 'sholl'}, None, None,
                          runner.get_cell_name(os.path.basename(mask_path))))
    for key in ('skeleton', 'fractal', 'sholl'):
        for k, v in (r.get(key) or {}).items():
            if not k.startswith('_'):
                row[k] = v
    if r.get('error'):
        row['error'] = r['error']
    # Sholl reports the soma it actually used. Prefer the direct reading
    # above, and fall back only when there was no soma file to read.
    sholl = r.get('sholl') or {}
    if row.get('soma_area') in ('', None) and sholl.get('soma_area_um2'):
        row['soma_area'] = sholl['soma_area_um2']
        row['soma_cell_ratio'] = (row['soma_area'] / row['mask_area']
                                  if row.get('mask_area') else '')
    return row


def largest_per_cell(masks_dir):
    """One mask file per cell: the biggest area that was kept for it."""
    best = {}
    for f in sorted(os.listdir(masks_dir)):
        if not f.endswith('_mask.tif'):
            continue
        img, soma, area = runner.parse_mask_info(f)
        key = (img, soma)
        if key not in best or area > best[key][0]:
            best[key] = (area, f)
    return [v[1] for v in sorted(best.values(), key=lambda t: t[1])]


# =====================================================================
# MAIN
# =====================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help="where to write the combined CSV")
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--pixel-size', type=float, default=PIXEL_SIZE)
    ap.add_argument('--limit', type=int, default=0,
                    help="only this many cells per folder, for a quick look")
    ap.add_argument('--list', action='store_true',
                    help="report what was found and stop")
    a = ap.parse_args()

    jobs, missing = [], []
    # Animals per folder, because a group that collapses to one animal
    # takes the heatmap's tests and the injury score down with it, and
    # that is invisible until the analysis fails hundreds of lines in.
    print("\n%-34s %7s %7s %8s  %s"
          % ("folder", "masks", "cells", "animals", "groups"))
    print("-" * 86)
    for fl in FOLDERS:
        masks_dir = os.path.join(fl['path'], 'masks')
        somas_dir = os.path.join(fl['path'], 'somas')
        label = "%s  %s" % (fl['anatomy'], fl['day'])
        if not os.path.isdir(masks_dir):
            missing.append(masks_dir)
            print("%-34s %7s %7s %8s  NOT FOUND" % (label, '-', '-', '-'))
            continue
        n_all = sum(1 for f in os.listdir(masks_dir)
                    if f.endswith('_mask.tif'))
        keep = largest_per_cell(masks_dir)
        if a.limit:
            keep = keep[:a.limit]
        imgs = {runner.parse_mask_info(f)[0] for f in keep}
        animals = sorted({parse_animal(i) for i in imgs})
        groups = sorted({fl['group'] or parse_group(i) for i in imgs})
        n_named = len([x for x in animals if x])
        print("%-34s %7d %7d %8s  %s"
              % (label, n_all, len(keep),
                 n_named if n_named else "NONE",
                 ", ".join(g if g else "(none)" for g in groups)))
        if n_named <= 1 and len(keep) > 5:
            print("%-34s %s" % ("", "  ^ %d cells under %d animal id(s). The"
                               % (len(keep), n_named)))
            print("%-34s %s" % ("", "    id is not parsing; a sample name:"))
            print("%-34s      %s" % ("", sorted(imgs)[0]))
        for f in keep:
            jobs.append((os.path.join(masks_dir, f),
                         runner.find_soma_file(somas_dir, f),
                         a.pixel_size, fl))

    print("-" * 86)
    all_animals = sorted({parse_animal(runner.parse_mask_info(
        os.path.basename(j[0]))[0]) for j in jobs})
    print("%-34s %7s %7d %8d" % ("TOTAL", '', len(jobs),
                                 len([x for x in all_animals if x])))
    if missing:
        print("\n%d folder(s) not found:" % len(missing))
        for m in missing:
            print("   %s" % m)
    if a.list:
        print("\nanimals found: %s"
              % ", ".join(x for x in all_animals if x))
        blank = [x for x in all_animals if not x]
        if blank:
            print("and cells whose animal id did not parse at all.")
        return
    if not jobs:
        sys.exit("\nNothing to measure. Check the paths in FOLDERS.")
    if not a.out:
        sys.exit("\n--out is required (or pass --list).")

    print("\nmeasuring %d cells, largest mask each, at %g um/px\n"
          % (len(jobs), a.pixel_size))
    started = time.time()
    rows = []
    if a.jobs > 1:
        import multiprocessing
        with multiprocessing.Pool(a.jobs) as pool:
            for i, r in enumerate(pool.imap(measure_cell, jobs), 1):
                rows.append(r)
                if i % 25 == 0 or i == len(jobs):
                    print("  [%d/%d]" % (i, len(jobs)))
    else:
        for i, job in enumerate(jobs, 1):
            rows.append(measure_cell(job))
            if i % 25 == 0 or i == len(jobs):
                el = time.time() - started
                print("  [%d/%d]  ETA %s"
                      % (i, len(jobs),
                         runner.format_time(el / i * (len(jobs) - i))))

    cols, seen = [], set()
    lead = ['image_name', 'animal_id', 'treatment', 'group', 'day', 'anatomy',
            'soma_id', 'target_area_um2', 'mask_file']
    for k in lead:
        cols.append(k)
        seen.add(k)
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                cols.append(k)

    out = os.path.expanduser(a.out)
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    bad = [r for r in rows if r.get('error')]
    print("\n%s" % ("=" * 70))
    print("%d cells written to %s" % (len(rows), out))
    print("took %s" % runner.format_time(time.time() - started))
    by_g = {}
    for r in rows:
        by_g[(r['day'], r['group'])] = by_g.get((r['day'], r['group']), 0) + 1
    print("\n%-10s %-10s %s" % ("day", "group", "cells"))
    for k in sorted(by_g, key=lambda t: (str(t[0]), str(t[1]))):
        print("%-10s %-10s %d" % (k[0], k[1], by_g[k]))
    blank = sum(1 for r in rows if not r.get('group'))
    if blank:
        print("\n%d cell(s) have NO group parsed from the image name."
              % blank)
        for r in rows[:200]:
            if not r.get('group'):
                print("   %s" % r['image_name'])
                break
        print("Fix parse_group() for those names before using the sheet.")
    if bad:
        print("\n%d cell(s) reported an error:" % len(bad))
        for r in bad[:10]:
            print("   %-50s %s" % (r['mask_file'][:50], r['error']))


if __name__ == '__main__':
    main()
