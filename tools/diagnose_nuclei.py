#!/usr/bin/env python3
"""Is the nucleus requirement wrong, or is the nucleus FINDER wrong?

Requiring a nucleus under each candidate cost 62% of recall at 2 um and
still cost 9% at 8 um, which is almost a whole soma away. Either
microglia nuclei are not where the soma centre is -- which would sink the
idea -- or the thing finding the nuclei is bad, which would not.

The finder is a global percentile cut and a connected-component label. It
has an obvious way to fail: if the brightest pixels form one merged
region, labelling gives a handful of enormous blobs whose centres of mass
sit nowhere near any nucleus, and then almost nothing passes the distance
test however generous it is.

So this counts what the finder actually produces -- how many blobs per
image, how big, and how far each of your real picks is from the nearest
one -- across a range of cuts. A real microglia nucleus should be within
a micron or two of where you clicked.

    python3 tools/diagnose_nuclei.py \\
        --root "/Volumes/.../TREM2 IBA1 Cortex CCI 63x" \\
        --timepoints 1d --image-subdir "Output/Processed Images" \\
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

from scipy import ndimage                                    # noqa: E402


def blobs_at(dapi, pixel_size_um, pct, min_um2):
    """The finder's own output, plus the sizes it is hiding."""
    d = np.asarray(dapi, dtype=np.float64)
    if d.max() <= 0 or not (d > 0).any():
        return np.empty((0, 2)), np.empty(0)
    cut = np.percentile(d[d > 0], pct)
    binm = d >= max(cut, 1e-9)
    if not binm.any():
        return np.empty((0, 2)), np.empty(0)
    binm = ndimage.binary_opening(binm, iterations=1)
    lab, n = ndimage.label(binm)
    if n == 0:
        return np.empty((0, 2)), np.empty(0)
    idx = list(range(1, n + 1))
    sizes = np.asarray(ndimage.sum(binm, lab, idx)) * (pixel_size_um ** 2)
    good = [i for i, sz in zip(idx, sizes) if sz >= min_um2]
    if not good:
        return np.empty((0, 2)), sizes
    cents = ndimage.center_of_mass(binm, lab, good)
    return (np.array([[c[0], c[1]] for c in cents], dtype=float),
            np.asarray([sz for sz in sizes if sz >= min_um2]))


def main():
    ap = argparse.ArgumentParser(
        description="Count what the nucleus finder produces.")
    ap.add_argument('--root', required=True)
    ap.add_argument('--timepoints', default='.')
    ap.add_argument('--image-subdir', default='Output/Processed Images')
    ap.add_argument('--channel', type=int, default=1)
    ap.add_argument('--dapi-channel', type=int, default=3)
    ap.add_argument('--pixel-size', type=float, default=0.104)
    ap.add_argument('--min-nucleus-um2', type=float, default=10.0)
    ap.add_argument('--percentiles', default='50,70,80,90,95')
    ap.add_argument('--limit', type=int, default=8,
                    help='images to look at; a handful is enough')
    a = ap.parse_args()

    pcts = [float(x) for x in a.percentiles.split(',') if x.strip()]
    tps = [t.strip() for t in a.timepoints.split(',') if t.strip()]

    per_pct = {p: {'n': [], 'area': [], 'dist': []} for p in pcts}
    images = 0
    picks_seen = 0

    for tp in tps:
        base = os.path.join(a.root, tp) if tp != '.' else a.root
        somas_dir = os.path.join(base, 'Output', 'somas')
        img_dir = os.path.join(base, a.image_subdir)
        if not (os.path.isdir(somas_dir) and os.path.isdir(img_dir)):
            continue
        idx = C.index_images(img_dir)
        picks = C.picks_by_image(somas_dir)
        for bn, pts in sorted(picks.items()):
            if images >= a.limit:
                break
            path = C.lookup_image(bn, idx)
            if path is None:
                continue
            try:
                dap = C.load_channel(path, a.dapi_channel)
            except Exception as e:
                print("  %s: %s" % (bn, e))
                continue
            images += 1
            picks_seen += len(pts)
            for p in pcts:
                cents, sizes = blobs_at(dap, a.pixel_size, p,
                                        a.min_nucleus_um2)
                per_pct[p]['n'].append(len(cents))
                if len(sizes):
                    per_pct[p]['area'].append(float(np.median(sizes)))
                for (r, c) in pts:
                    if len(cents):
                        d = np.hypot(cents[:, 0] - r, cents[:, 1] - c)
                        per_pct[p]['dist'].append(float(d.min())
                                                  * a.pixel_size)
                    else:
                        per_pct[p]['dist'].append(float('inf'))

    if not images:
        print("Nothing was scanned.")
        print()
        print(C.explain_empty(a.root, tps, a.image_subdir))
        sys.exit(1)

    print()
    print("%d images, %d picks" % (images, picks_seen))
    print()
    print("%6s %9s %12s %10s %10s %10s"
          % ('cut', 'blobs/img', 'median area', 'median d', '90th d',
             'within 4um'))
    for p in pcts:
        s = per_pct[p]
        d = np.asarray(s['dist'])
        finite = d[np.isfinite(d)]
        med_a = (np.median(s['area']) if s['area'] else float('nan'))
        within = float((d <= 4.0).mean()) if len(d) else 0.0
        print("%5.0f%% %9.0f %10.1f um2 %8.2f um %8.2f um %9.0f%%"
              % (p, np.mean(s['n']) if s['n'] else 0, med_a,
                 np.median(finite) if len(finite) else float('nan'),
                 np.percentile(finite, 90) if len(finite) else float('nan'),
                 100 * within))

    print()
    print("How to read this. A median nucleus is roughly 30-80 um2, and")
    print("a cortical field at this magnification holds hundreds of cells.")
    print("A row showing a handful of blobs per image with an area in the")
    print("thousands is the finder merging everything into a few regions,")
    print("and its distances say nothing about where nuclei are. A row with")
    print("hundreds of blobs of a plausible size, where your picks still sit")
    print("far from the nearest one, is the idea failing rather than the")
    print("finder -- and those are opposite conclusions.")


if __name__ == '__main__':
    main()
