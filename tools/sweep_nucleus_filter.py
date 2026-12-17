#!/usr/bin/env python3
"""What does requiring a nucleus cost, and what does it buy?

The stain proposes and the nuclear stain confirms: difference-of-Gaussians
on Iba1 is the best proposer measured on this study, about 94% of real
picks at eight candidates each, and its false alarms are mostly process
crossings and bright patches with nothing under them. Requiring nuclear
stain should cut those. It can also throw away real somas.

Which of those dominates is a question about this data, not about the
idea, so this measures both at once across a range of cuts, in ONE pass
over the images -- the detection and the nuclear scores are computed once
per image and only the cut is repeated.

An earlier version of this asked how far the nearest SEGMENTED nucleus
was, and reported that the requirement cost 62% of recall. That was the
segmentation failing, not the requirement: on a synthetic field of 300
nuclei it found between 7 and 22. Nothing here segments any more.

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
    ap.add_argument('--nucleus-radius-um', type=float, default=2.0,
                    help='radius of the disc the nuclear stain is read in')
    ap.add_argument('--score', default='fraction',
                    choices=('fraction', 'rank'),
                    help="which score the table sweeps. fraction = how much "
                         "of the disc is nuclear, which separates these "
                         "cells eight times better than the rank of the "
                         "disc mean and is the default for that reason")
    ap.add_argument('--ranks', default='0,0.3,0.5,0.6,0.7,0.8,0.9,0.95',
                    help='how nuclear a candidate must look, as a rank '
                         'within its own image. 0 means no requirement at '
                         'all, which is the baseline every other row is '
                         'read against')
    ap.add_argument('--limit', type=int, default=0,
                    help='stop after this many images')
    a = ap.parse_args()

    dists = [float(x) for x in a.ranks.split(',') if x.strip() != '']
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
    # The comparison that actually decides this: the nuclear score of
    # candidates that landed on a cell you picked, against the score of
    # candidates you did not pick. Recall against candidate count conflates
    # the two and can look flat while the signal is really there.
    hit_scores = []
    miss_scores = []
    hit_frac = []
    miss_frac = []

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

            # Once per image: propose, then score every candidate for how
            # nuclear it looks. Only the cut is repeated, so the whole
            # sweep costs one detection pass.
            raw = C.propose(sig, a.pixel_size, a.min_soma_um,
                            a.max_soma_um, a.threshold)
            raw = C.merge_near(raw, sig, a.pixel_size, a.nms_um)
            sup = C.dapi_support(dap, raw, a.pixel_size, a.nucleus_radius_um)
            frac = C.dapi_fraction(dap, raw, a.pixel_size,
                                   a.nucleus_radius_um)

            images += 1
            total_picks += len(pts)

            # Split the candidates by whether each one landed on a pick.
            if len(raw):
                for j, (cr, cc) in enumerate(raw):
                    on_pick = any(np.hypot(cr - r, cc - c) <= tol_px
                                  for (r, c) in pts)
                    if on_pick:
                        hit_scores.append(sup[j])
                        hit_frac.append(frac[j])
                    else:
                        miss_scores.append(sup[j])
                        miss_frac.append(frac[j])

            score = frac if a.score == 'fraction' else sup
            for d in dists:
                if d <= 0:
                    sub = raw
                else:
                    sub = raw[score >= d] if len(raw) else raw
                    if len(sub) == 0:
                        sub = np.empty((0, 2))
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
    print()
    print("%10s %9s %12s %10s %12s"
          % (('nuclear' if a.score == 'fraction' else 'dapi rank'),
             'recall', 'cands/pick', 'cands', 'vs baseline'))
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
              % (('none' if d == 0 else '%.2f' % d),
                 100 * rec, per, kept[d], note))
    if hit_scores and miss_scores:
        for label, hv, mv in (("rank of the disc mean",
                               hit_scores, miss_scores),
                              ("fraction of the disc that is nuclear",
                               hit_frac, miss_frac)):
            h = np.asarray(hv)
            m = np.asarray(mv)
            print()
            print("%s, split by whether the candidate is one of your cells"
                  % label)
            print("%-28s %7s %8s %8s %8s %10s"
                  % ('', 'n', 'p25', 'median', 'p75', 'separation'))
            print("%-28s %7d %8.3f %8.3f %8.3f"
                  % ('landed on a pick', len(h), np.percentile(h, 25),
                     np.median(h), np.percentile(h, 75)))
            print("%-28s %7d %8.3f %8.3f %8.3f %10.3f"
                  % ('did not', len(m), np.percentile(m, 25),
                     np.median(m), np.percentile(m, 75),
                     np.median(h) - np.median(m)))
            # How much of each group a cut at the other's median removes:
            # the number that says whether a usable cut exists at all.
            cut = float(np.median(m))
            print("%-28s a cut at %.3f keeps %.0f%% of your cells and "
                  "%.0f%% of the rest"
                  % ('', cut, 100 * (h >= cut).mean(),
                     100 * (m >= cut).mean()))

        hs = np.asarray(hit_frac if a.score == 'fraction' else hit_scores)
        ms = np.asarray(miss_frac if a.score == 'fraction' else miss_scores)
        sep = np.median(hs) - np.median(ms)
        print()
        if sep <= 0.02:
            print("The two are on top of each other: a candidate on one of")
            print("your cells looks no more nuclear than one that is not, so")
            print("no cut on this score can separate them.")
        else:
            print("The table above sweeps the %s score, which separates your"
                  % a.score)
            print("cells from the rest by %.3f at the median. Read down it"
                  % sep)
            print("for the row where recall is still acceptable and the")
            print("candidate count has dropped as far as it will go.")

    print()
    print("A row that holds recall while cutting candidates is the nuclear")
    print("requirement earning its place. A row that loses recall is it")
    print("throwing away real cells, and those are gone silently -- no")
    print("downstream number reveals a microglia that never entered the")
    print("study, which is why recall is the column to read first.")


if __name__ == '__main__':
    main()
