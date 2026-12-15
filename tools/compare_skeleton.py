#!/usr/bin/env python3
"""Does the numpy skeleton match the one Fiji made?

Two questions, asked in order, because the second is meaningless until
the first is settled:

1. Is the SKELETON the same? The Fiji script saves one TIFF per cell, so
   this is a pixel-by-pixel comparison and not an inference. If the
   thinning differs, every count downstream differs and there is no
   point looking at them.

2. Are the COUNTS the same? End points, slab and junction voxels,
   junctions, triple and quadruple points -- the parts of
   AnalyzeSkeleton that are implemented.

Branch counts and lengths, and the mask shape descriptors, are not
implemented yet and are not compared.

    python3 compare_skeleton.py --output-dir "/path/to/Output"
"""

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    import tifffile
except ImportError:
    sys.exit("Missing packages.  pip install numpy tifffile scikit-image")

import skeleton_port as sk

COUNT_COLS = ['num_end_points', 'num_slab_voxels', 'num_junction_voxels',
              'num_junctions', 'num_triple_points', 'num_quadruple_points']


def find_csv(output_dir):
    for pat in ('Skeleton_Analysis_Results.csv', 'Skeleton_Results_*.csv',
                'ImageJ_Combined_Results.csv'):
        for d in ('skeleton_results', '.'):
            hits = sorted(glob.glob(os.path.join(output_dir, d, pat)))
            if hits:
                return hits[0]
    for root, _d, _f in os.walk(output_dir):
        for pat in ('Skeleton_Results_*.csv', 'Skeleton_Analysis_Results.csv'):
            hits = sorted(glob.glob(os.path.join(root, pat)))
            if hits:
                return hits[0]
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
        description="Compare the numpy skeleton against Fiji's.")
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--pixel-size', type=float, default=0.104)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    csv_path = a.csv or find_csv(a.output_dir)
    if not csv_path:
        sys.exit("No skeleton results under %s. Run the Fiji skeleton "
                 "analysis first, or name the file with --csv."
                 % a.output_dir)
    masks_dir = os.path.join(a.output_dir, 'masks')
    skel_dir = os.path.join(a.output_dir, 'skeleton_results')
    if not os.path.isdir(masks_dir):
        sys.exit("No masks/ folder under %s." % a.output_dir)

    print("Fiji CSV  : %s" % csv_path)
    print("masks     : %s" % masks_dir)
    print("skeletons : %s\n" % skel_dir)

    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))

    pix_same = pix_diff = pix_missing = 0
    worst_pix = []
    stats = {c: [0, 0, []] for c in COUNT_COLS}
    done = 0

    for row in rows:
        if a.limit and done >= a.limit:
            break
        mask_file = (row.get('mask_file') or '').strip()
        mpath = os.path.join(masks_dir, mask_file)
        if not mask_file or not os.path.exists(mpath):
            continue
        try:
            mask = np.squeeze(np.asarray(tifffile.imread(mpath))) > 0
        except Exception:
            continue
        if mask.ndim != 2:
            continue
        done += 1
        mine = sk.skeletonize_lee(mask)

        # 1. the skeleton itself
        skel_file = (row.get('skeleton_file') or '').strip()
        spath = os.path.join(skel_dir, skel_file) if skel_file else ''
        if spath and os.path.exists(spath):
            try:
                theirs = np.squeeze(np.asarray(tifffile.imread(spath))) > 0
            except Exception:
                theirs = None
            if theirs is not None and theirs.shape == mine.shape:
                d = int(np.count_nonzero(theirs ^ mine))
                if d == 0:
                    pix_same += 1
                else:
                    pix_diff += 1
                    worst_pix.append((d, row.get('cell_name') or mask_file,
                                      int(theirs.sum()), int(mine.sum())))
            else:
                pix_missing += 1
        else:
            pix_missing += 1

        # 2. the counts
        got = sk.counts(mine)
        for col in COUNT_COLS:
            want = as_float(row.get(col))
            if want is None or want != want:
                continue
            st = stats[col]
            st[0] += 1
            if abs(want - got[col]) < 0.5:
                st[1] += 1
            elif len(st[2]) < 5:
                st[2].append((row.get('cell_name') or mask_file,
                              want, got[col]))
        if done % 25 == 0:
            print("  %d cells" % done)

    if not done:
        sys.exit("No cell could be loaded -- no mask_file in the CSV matched "
                 "a file in %s." % masks_dir)

    print("\n%s" % ("=" * 70))
    print("%d cells" % done)
    print("%s" % ("=" * 70))
    print("\nthe skeleton itself, pixel for pixel:")
    print("   identical to Fiji's : %d" % pix_same)
    print("   different           : %d" % pix_diff)
    if pix_missing:
        print("   no skeleton TIFF    : %d" % pix_missing)
    for d, cell, t, m in sorted(worst_pix, reverse=True)[:5]:
        print("      %-44s %d pixels differ (Fiji %d, ours %d)"
              % (cell[:44], d, t, m))

    if pix_diff and not pix_same:
        print("\n   The thinning differs, so the counts below cannot match")
        print("   and are not worth reading yet.")

    print("\ncounts from AnalyzeSkeleton:")
    print("%-26s %>8s %>8s" .replace('>', '') % ('column', 'cells', 'exact'))
    for col in COUNT_COLS:
        n, ok, bad = stats[col]
        if not n:
            continue
        print("%-26s %8d %8d%s" % (col, n, ok,
                                   '' if ok == n else '   <-- differs'))
        for cell, want, got in bad:
            print("      %-40s Fiji %-6g ours %-6g" % (cell[:40], want, got))


if __name__ == '__main__':
    main()
