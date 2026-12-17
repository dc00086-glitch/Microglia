#!/usr/bin/env python3
"""What does requiring a nucleus cost, and what does it buy?

The stain proposes and the nucleus confirms: difference-of-Gaussians on
Iba1 is the best proposer measured on this study, about 92% of real picks
at eleven candidates each, and its false alarms are mostly process
crossings and bright patches with nothing under them. Requiring a nucleus
should cut those. It can also throw away real somas, because the centre
of the stain and the centre of the nucleus are not the same point.

Which of those dominates is a question about this data, not about the
idea, so this measures both at once across a range of distances, in ONE
pass over the images -- the detection and the nuclei are computed once per
image and only the distance test is repeated.

Read the output as: recall is the ceiling any classifier behind this could
reach, and candidates per pick is what it would have to sift. A row that
holds recall while cutting candidates is the requirement earning its
place. A row that loses recall is it throwing away cells.

    python3 tools/sweep_nucleus_filter.py \\
        --root "/Volumes/.../TREM2 IBA1 Cortex CCI 63x" \\
        --timepoints 1d \\
        --image-subdir "Image Storage Directory" \\
        --channel 1 --dapi-channel 3
"""

import argparse
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location(
    "cands", os.path.join(ROOT, "check_soma_candidates.py"))
C = importlib.util.module_from_spec(_spec)
sys.modules["cands"] = C
_spec.loader.exec_module(C)


def main():
    ap = argparse.ArgumentParser(
        description="Measure what the nucleus requirement costs and buys.")
    ap.add_argument('--root', required=True)
    ap.add_argument('--timepoints', default='.')
    ap.add_argument('--image-subdir', default='Image Storage Directory')
    ap.add_argument('--channel', type=int, default=1)
    ap.add_argument('--dapi-channel', type=int, default=3)
    ap.add_argument('--pixel-size', type=float, default=0.104)
    ap.add_argument('--min-soma-um', type=float, default=6.0)
    ap.add_argument('--max-soma-um', type=float, default=12.0)
    ap.add_argument('--threshold', type=float, default=0.02)
    ap.add_argument('--nms-um', type=float, default=4.0)
    ap.add_argument('--soma-um', type=float, default=8.8)
    ap.add_argument('--min-nucleus-um2', type=float, default=10.0)
    ap.add_argument('--dapi-pct', type=float, default=90.0)
    ap.add_argument('--distances', default='0,2,3,4,5,6,8',
                    help='nucleus distances to try, in microns. 0 means no '
                         'requirement at all, which is the baseline every '
                         'other row is read against')
    ap.add_argument('--limit', type=int, default=0,
                    help='stop after this many images')
    a = ap.parse_args()

    dists = [float(x) for x in a.distances.split(',') if x.strip() != '']
    if 0.0 not in dists:
        dists = [0.0] + dists
    dists.sort()

    # A candidate counts as finding a pick if it lands within about two
    # thirds of a soma of it -- the same rule check_soma_candidates uses,
    # so these numbers sit beside the ones already measured.
    tol_px = (a.soma_um * 2.0 / 3.0) / a.pixel_size

    found = {d: 0 for d in dists}
    kept = {d: 0 for d in dists}
    total_picks = 0
    images = 0
    missing_nuclei = 0

    tps = [t.strip() for t in a.timepoints.split(',') if t.strip()]
    for tp in tps:
        base_dir = os.path.join(a.root, tp) if tp != '.' else a.root
        somas_dir = os.path.join(base_dir, 'Output', 'somas')
        img_dir = os.path.join(base_dir, a.image_subdir)
        if not os.path.isdir(somas_dir) or not os.path.isdir(img_dir):
            continue
        idx = C.index_images(img_dir)
        picks = C.picks_by_image(somas_dir)
        for base, pts in sorted(picks.items()):
            if a.limit and images >= a.limit:
                break
            path = C.lookup_image(base, idx)
            if path is None:
                continue
            try:
                sig = C.load_channel(path, a.channel)
                dap = C.load_channel(path, a.dapi_channel)
            except Exception as e:
                print("  %s: %s" % (base, e))
                continue

            # Once per image: propose, and find the nuclei.
            raw = C.propose(sig, a.pixel_size, a.min_soma_um,
                            a.max_soma_um, a.threshold)
            raw = C.merge_near(raw, sig, a.pixel_size, a.nms_um)
            nuc = C.nucleus_centres(dap, a.pixel_size, a.min_nucleus_um2,
                                    a.dapi_pct)
            if len(nuc) == 0:
                missing_nuclei += 1

            images += 1
            total_picks += len(pts)

            for d in dists:
                if d <= 0 or len(nuc) == 0:
                    sub = raw
                else:
                    tol = d / a.pixel_size
                    keep = [p for p in raw
                            if len(nuc) and
                            np.hypot(nuc[:, 0] - p[0],
                                     nuc[:, 1] - p[1]).min() <= tol]
                    sub = np.array(keep) if keep else np.empty((0, 2))
                kept[d] += len(sub)
                if len(sub):
                    for (r, c) in pts:
                        dd = np.hypot(sub[:, 0] - r, sub[:, 1] - c)
                        if dd.min() <= tol_px:
                            found[d] += 1
            if images % 5 == 0:
                print("  %d images, %d picks" % (images, total_picks))

    if not total_picks:
        # Picks and images are found separately and then matched, so an
        # empty run has three causes that look identical from outside.
        # check_soma_candidates already knows how to tell them apart and
        # name the folders that do hold images, so say that rather than
        # leaving the user to guess which of the three it was.
        print("Nothing was scanned.")
        print()
        print(C.explain_empty(a.root, tps, a.image_subdir))
        sys.exit(1)

    print()
    print("%d images, %d picks" % (images, total_picks))
    if missing_nuclei:
        print("%d image(s) produced no nuclei at all; the requirement was "
              "skipped for those" % missing_nuclei)
    print()
    print("%10s %9s %12s %10s %12s"
          % ('nucleus', 'recall', 'cands/pick', 'cands', 'vs baseline'))
    base_recall = found[0.0] / total_picks
    base_cands = kept[0.0]
    for d in dists:
        rec = found[d] / total_picks
        per = kept[d] / total_picks if total_picks else 0.0
        if d == 0.0:
            note = 'baseline, no requirement'
        else:
            lost = base_recall - rec
            cut = 1.0 - (kept[d] / base_cands if base_cands else 1.0)
            note = ('%+.1f%% recall, %.0f%% fewer candidates'
                    % (-100 * lost, 100 * cut))
        print("%9s %9.1f%% %12.1f %10d  %s"
              % (('none' if d == 0 else '%.1f um' % d),
                 100 * rec, per, kept[d], note))
    print()
    print("A row that holds recall while cutting candidates is the nucleus")
    print("requirement earning its place. A row that loses recall is it")
    print("throwing away real cells, and those are gone silently -- no")
    print("downstream number reveals a microglia that never entered the")
    print("study, which is why recall is the column to read first.")


if __name__ == '__main__':
    main()
