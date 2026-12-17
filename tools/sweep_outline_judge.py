#!/usr/bin/env python3
"""Can the soma model you already trained also decide WHICH candidates are cells?

The detector proposes about eight candidates per real cell and something
has to choose between them. The obvious answer is to train a judge, and
the labels for one already exist. But there may be no need: the soma
OUTLINE model is already trained, already loaded by MMPS, and already
returns a confidence for every soma it is pointed at.

Nobody has checked whether that confidence carries identity. It was built
to measure how sharply an outline is defined -- the overlap between the
mask at a loose threshold and at a strict one -- which is not the same
question as "is this a microglia". But a process crossing has no soma to
outline, so it may well come back with nothing or with a poor score, and
if it does then the judge is already in your hands and needs no training
at all.

This measures that, the same way the nuclear fraction was measured: run
the model at every candidate, split the results by whether the candidate
landed on a cell you picked, and report whether the two groups separate.

Note the model was fitted on RAW images -- `trained_on` in its own
metadata -- so point --image-subdir at the raw folder, not at the
processed one.

    python3 tools/sweep_outline_judge.py \\
        --root "/Volumes/.../TREM2 IBA1 Cortex CCI 63x" \\
        --timepoints 1d --image-subdir "<raw image folder>" \\
        --model soma_model.joblib
"""

import argparse
import importlib.util
import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_cspec = importlib.util.spec_from_file_location(
    "cands", os.path.join(ROOT, "check_soma_candidates.py"))
C = importlib.util.module_from_spec(_cspec)
sys.modules["cands"] = C
_cspec.loader.exec_module(C)

_aspec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
APP = importlib.util.module_from_spec(_aspec)
sys.modules["mmps_app"] = APP
_aspec.loader.exec_module(APP)

import tifffile                                             # noqa: E402


def quart(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return (float('nan'),) * 3
    return (float(np.percentile(v, 25)), float(np.median(v)),
            float(np.percentile(v, 75)))


def main():
    ap = argparse.ArgumentParser(
        description="Does the outline model's confidence identify cells?")
    ap.add_argument('--root', required=True)
    ap.add_argument('--timepoints', default='.')
    ap.add_argument('--image-subdir', required=True,
                    help='the RAW image folder; the model was fitted on raw')
    ap.add_argument('--model', default='soma_model.joblib')
    ap.add_argument('--pixel-size', type=float, default=0.104)
    ap.add_argument('--min-soma-um', type=float, default=6.0)
    ap.add_argument('--max-soma-um', type=float, default=12.0)
    ap.add_argument('--threshold', type=float, default=0.02)
    ap.add_argument('--nms-um', type=float, default=4.0)
    ap.add_argument('--soma-um', type=float, default=8.8)
    ap.add_argument('--limit', type=int, default=10,
                    help='images to measure; the model is slow per candidate')
    ap.add_argument('--nuclear-cuts', default='0,0.1,0.2,0.3,0.4,0.5',
                    help='nuclear fractions to pair with each confidence '
                         'cut. 0 means no nuclear filter, so that row is '
                         'the judge on its own. A fraction calibrated on '
                         'processed images is the wrong bar for raw ones, '
                         'where the background has not been suppressed, so '
                         'the cut is swept rather than assumed')
    ap.add_argument('--nucleus-radii', default='1,2',
                    help='how close the nuclear stain has to be, as the '
                         'radius of the disc sampled under each candidate. '
                         '2 um asks whether a nucleus is nearby; 1 um asks '
                         'whether one is under the candidate. Which is the '
                         'better question is measured, not assumed')
    ap.add_argument('--cuts', default='0,0.4,0.5,0.6,0.7,0.75,0.8,0.85',
                    help='confidence cuts to report recall and candidates '
                         'per pick for. 0 is the baseline every other row '
                         'is read against')
    a = ap.parse_args()

    path = a.model if os.path.isabs(a.model) else os.path.join(ROOT, a.model)
    if not os.path.exists(path):
        sys.exit("No model at %s. Pass --model with its path." % path)
    ml = APP._MLSomaOutliner(path)
    print("model: channel %s, extras %s, names %s, trained on %s"
          % (getattr(ml, 'channel', '?'), getattr(ml, 'extra_channels', '?'),
             getattr(ml, 'channel_names', '?'),
             getattr(ml, 'trained_on', '?')))
    if getattr(ml, 'trained_on', 'raw') == 'raw':
        print("      it wants RAW images; make sure --image-subdir is the "
              "raw folder")
    print()

    tol_px = (a.soma_um * 2.0 / 3.0) / a.pixel_size
    tps = [t.strip() for t in a.timepoints.split(',') if t.strip()]

    hit_conf, miss_conf = [], []
    hit_none, miss_none = 0, 0
    images = 0
    cuts = sorted(set([0.0] + [float(x) for x in a.cuts.split(',')
                               if x.strip() != '']))
    # Recall is per PICK, not per candidate: a cell counts as found if ANY
    # surviving candidate still lands on it. Counting candidates instead
    # would reward a cut that keeps three candidates on one cell and none
    # on another.
    ncuts = sorted(set([0.0] + [float(x) for x in a.nuclear_cuts.split(',')
                                if x.strip() != '']))
    radii = sorted(set(float(x) for x in a.nucleus_radii.split(',')
                       if x.strip() != '')) or [2.0]
    found = {c: 0 for c in cuts}
    kept = {c: 0 for c in cuts}
    # Every (confidence, nuclear) pair, so the two filters can be compared
    # on one frontier instead of at a single guessed nuclear cut.
    gfound = {(c, n, rad): 0
              for c in cuts for n in ncuts for rad in radii}
    gkept = {(c, n, rad): 0
             for c in cuts for n in ncuts for rad in radii}
    total_picks = 0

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
            p = C.lookup_image(bn, idx)
            if p is None:
                continue
            try:
                full = np.squeeze(np.asarray(tifffile.imread(p)))
                sig = C.load_channel(p, getattr(ml, 'channel', 1) or 1)
            except Exception as e:
                print("  %s: %s" % (bn, e))
                continue
            extras = []
            ok = True
            for ch in (getattr(ml, 'extra_channels', None) or []):
                try:
                    extras.append(C.load_channel(p, ch))
                except Exception:
                    ok = False
            if not ok:
                print("  %s: missing an extra channel the model needs" % bn)
                continue

            raw = C.merge_near(
                C.propose(sig, a.pixel_size, a.min_soma_um, a.max_soma_um,
                          a.threshold), sig, a.pixel_size, a.nms_um)
            images += 1
            total_picks += len(pts)
            # The nuclear channel is already loaded as the model's extra,
            # so the second filter costs nothing to evaluate here.
            dap = extras[0] if extras else None
            nuc = {}
            for rad in radii:
                nuc[rad] = (C.dapi_fraction(dap, raw, a.pixel_size, rad)
                            if dap is not None and len(raw)
                            else np.zeros(len(raw)))
            scored = []
            for ci, (cr, cc) in enumerate(raw):
                on_pick = any(np.hypot(cr - r, cc - c) <= tol_px
                              for (r, c) in pts)
                try:
                    points, conf = ml.outline(sig, (cr, cc), a.pixel_size,
                                              extras)
                except Exception:
                    points, conf = None, None
                if points is None or conf is None:
                    if on_pick:
                        hit_none += 1
                    else:
                        miss_none += 1
                    continue
                (hit_conf if on_pick else miss_conf).append(float(conf))
                scored.append((cr, cc, float(conf),
                               {rad: float(nuc[rad][ci]) for rad in radii}))

            for c in cuts:
                for n in ncuts:
                    for rad in radii:
                        keep = [(r, cc2) for (r, cc2, v, nv) in scored
                                if v >= c and nv[rad] >= n]
                        gkept[(c, n, rad)] += len(keep)
                        hits = sum(
                            1 for (pr, pc) in pts
                            if any(np.hypot(sr - pr, sc - pc) <= tol_px
                                   for (sr, sc) in keep))
                        gfound[(c, n, rad)] += hits
                        if n == 0.0 and rad == radii[0]:
                            kept[c] += len(keep)
                            found[c] += hits
            print("  %d images, %d scored" % (images,
                                              len(hit_conf) + len(miss_conf)))

    n_hit = len(hit_conf) + hit_none
    n_miss = len(miss_conf) + miss_none
    if not (n_hit and n_miss):
        # The raw folder is not the processed one and its name differs
        # between studies, so name the folders that do hold images rather
        # than asking the user to guess.
        print("Nothing measured.")
        print()
        print(C.explain_empty(a.root, tps, a.image_subdir))
        sys.exit(1)

    print()
    print("%d images, %d picks" % (images, total_picks))
    print()
    if total_picks:
        base_r = found[0.0] / total_picks
        base_k = kept[0.0]
        print("%10s %9s %12s %10s %12s"
              % ('confidence', 'recall', 'cands/pick', 'cands',
                 'vs baseline'))
        for c in cuts:
            rec = found[c] / total_picks
            per = kept[c] / total_picks
            if c == 0.0:
                note = 'baseline, no judge'
            else:
                cut_pct = 1.0 - (kept[c] / base_k if base_k else 1.0)
                note = ('%+.1f%% recall, %.0f%% fewer candidates'
                        % (-100 * (base_r - rec), 100 * cut_pct))
            print("%10s %9.1f%% %12.1f %10d  %s"
                  % (('none' if c == 0 else '%.2f' % c),
                     100 * rec, per, kept[c], note))
        print()

        # A pair is on the frontier when nothing else finds at least as
        # many cells with no more candidates. Everything off it is a
        # strictly worse setting, so the frontier is the whole decision.
        pts_all = []
        for c in cuts:
            for n in ncuts:
                for rad in radii:
                    # With no nuclear cut the radius is not consulted, so
                    # every radius gives the same point. Keep one.
                    if n == 0.0 and rad != radii[0]:
                        continue
                    pts_all.append((c, n, rad,
                                    gfound[(c, n, rad)] / total_picks,
                                    gkept[(c, n, rad)] / total_picks))
        front = []
        for (c, n, rad, rec, per) in pts_all:
            if not any(r2 >= rec and p2 <= per and (r2 > rec or p2 < per)
                       for (c2, n2, rad2, r2, p2) in pts_all
                       if (c2, n2, rad2) != (c, n, rad)):
                front.append((c, n, rad, rec, per))
        front.sort(key=lambda t: (t[4], -t[3]))
        print("The recall/candidate frontier over both filters:")
        print()
        print("%10s %9s %8s %9s %12s   %s"
              % ('confidence', 'nuclear', 'radius', 'recall', 'cands/pick',
                 'filter'))
        for (c, n, rad, rec, per) in front:
            print("%10s %9s %7.1f\u00b5m %8.1f%% %12.1f   %s"
                  % (('none' if c == 0 else '%.2f' % c),
                     ('none' if n == 0 else '%.2f' % n),
                     rad, 100 * rec, per,
                     'judge only' if n == 0 else 'both'))
        print()
        # The frontier alone would flatter the nuclear filter, which always
        # owns the cheapest corner however much recall it throws away. The
        # question that decides the app is the other way round: hold recall
        # at a level worth shipping, and see which setting is cheapest.
        print("Cheapest setting that still finds a given share of cells:")
        print()
        print("%8s %10s %9s %8s %12s   %s"
              % ('recall', 'confidence', 'nuclear', 'radius', 'cands/pick',
                 'verdict'))
        for floor in (0.99, 0.97, 0.95, 0.90):
            ok = [t for t in pts_all if t[3] >= floor]
            if not ok:
                print("%7.0f%% %10s %9s %8s %12s   not reached by any setting"
                      % (100 * floor, '-', '-', '-', '-'))
                continue
            best = min(ok, key=lambda t: (t[4], -t[3]))
            cheap_judge = min((t for t in ok if t[1] == 0.0),
                              key=lambda t: (t[4], -t[3]), default=None)
            if best[1] == 0.0:
                verdict = 'judge alone'
            elif cheap_judge is None:
                verdict = 'only the pair reaches it'
            else:
                saved = cheap_judge[4] - best[4]
                verdict = ('pair saves %.1f cands/pick' % saved
                           if saved > 0.05 else 'tie; judge alone is simpler')
            print("%7.0f%% %10s %9s %7.1f\u00b5m %12.1f   %s"
                  % (100 * floor,
                     ('none' if best[0] == 0 else '%.2f' % best[0]),
                     ('none' if best[1] == 0 else '%.2f' % best[1]),
                     best[2], best[4], verdict))
        print()

    print("%-28s %7s %9s %8s %8s %8s"
          % ('', 'n', 'no outline', 'p25', 'median', 'p75'))
    for label, conf, none_n, tot in (
            ('landed on a pick', hit_conf, hit_none, n_hit),
            ('did not', miss_conf, miss_none, n_miss)):
        q = quart(conf)
        print("%-28s %7d %8.0f%% %8.3f %8.3f %8.3f"
              % (label, tot, 100.0 * none_n / max(tot, 1), q[0], q[1], q[2]))

    print()
    # Two ways this can be a judge, and they are different. It can refuse
    # to outline a non-cell at all, or it can outline it with a low
    # confidence. Either is usable; report both rather than one.
    if miss_none > hit_none * 1.5 and miss_none > 0.2 * n_miss:
        print("The model REFUSES %.0f%% of the non-cells and only %.0f%% of"
              % (100.0 * miss_none / n_miss, 100.0 * hit_none / n_hit))
        print("your cells. Refusing to outline is itself the filter, and it")
        print("needs no threshold at all.")
    sep = (np.median(hit_conf) - np.median(miss_conf)
           if hit_conf and miss_conf else 0.0)
    if sep > 0.02:
        cut = float(np.median(miss_conf))
        h = np.asarray(hit_conf)
        m = np.asarray(miss_conf)
        print("Confidence separates by %.3f at the median. A cut at %.3f"
              % (sep, cut))
        print("keeps %.0f%% of your cells and %.0f%% of the rest."
              % (100 * (h >= cut).mean(), 100 * (m >= cut).mean()))
        print()
        print("If that beats the nuclear fraction, which keeps 95%% of cells")
        print("at half the candidates, then the judge you needed was already")
        print("trained and no new model is required.")
    else:
        print("Confidence does not separate them (%.3f at the median)." % sep)
        print("It measures how sharply an outline is defined, and it turns")
        print("out a bright patch of stain can be outlined just as sharply")
        print("as a cell. A judge would have to be trained after all.")


if __name__ == '__main__':
    main()
