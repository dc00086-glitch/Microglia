#!/usr/bin/env python3
"""Learn which candidate somas you would have picked.

Soma selection is propose-then-judge. check_soma_candidates.py measured the
proposing: a difference-of-Gaussians detector puts a candidate within two
thirds of a soma of 93-98% of real picks, at about fourteen candidates per
pick. This learns the judging -- which of those fourteen you would have taken.

The features are built to match the criteria actually used, rather than hoping
a general-purpose classifier infers them:

  clipped by the frame   distance from the candidate to the nearest border
  overexposed            saturated pixels in the soma core and around it
  fragmented             how many pieces the stain breaks into nearby, and
                         how much of it the largest piece holds
  not a cell             nuclear stain underneath, and how much
  too crowded to judge   distance to the next candidate

So a rejection can say WHICH test it failed, and a model that starts
disagreeing can be argued with.

One asymmetry shapes the whole thing. A spurious candidate is cheap: it gets
rejected at outlining or at mask QA. A missed cell is silent -- it never
enters the study, and no downstream number reveals its absence. So misses are
weighted heavier than false alarms, and the operating point is chosen on
recall rather than on accuracy.

    python3 train_soma_picker.py --root "<study>" --timepoints . \\
        --image-subdir "Image Storage Directory" \\
        --channel 1 --dapi-channel 3 --model both
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

try:
    import tifffile
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
except ImportError:
    sys.exit("Missing packages.  pip install tifffile scipy scikit-image")

try:
    from check_soma_candidates import (SOMA_RE, _norm, index_images,
                                       lookup_image, picks_by_image,
                                       load_channel, propose)
except ImportError:
    sys.exit("check_soma_candidates.py must sit beside this script -- the "
             "detector lives there, and two copies would drift apart.")

FEATURE_NAMES = [
    'edge_dist_um', 'blob_sigma_um',
    'core_area_um2', 'core_circularity', 'core_solidity',
    'sig_mean_core', 'sig_p90_core', 'sig_mean_ring', 'sig_contrast',
    'sat_frac_core', 'sat_frac_ring', 'sig_snr',
    'frag_pieces', 'frag_largest_frac', 'frag_fill',
    'dapi_mean_core', 'dapi_frac_core', 'dapi_peak_offset_um',
    'nn_dist_um', 'nn_dist2_um', 'n_within_3r',
]

_MODEL_NAMES = {'rf': 'random forest', 'hgb': 'gradient boosting'}


def _sk_version():
    try:
        import sklearn
        return sklearn.__version__
    except Exception:
        return None


def _disc(r):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (yy * yy + xx * xx) <= r * r


def candidate_features(sig, dapi, r, c, pixel_size_um, soma_um,
                       others, sat_level, bg_mean, bg_std, stain_mask,
                       sigma_um=0.0):
    """One candidate -> one feature vector. Order must match FEATURE_NAMES.

    Everything is measured on a crop around the candidate. The core is a disc
    of about one soma radius; the ring is the annulus just outside it, which is
    what makes contrast and fragmentation meaningful -- a soma is bright
    against its surroundings, debris often is not.
    """
    H, W = sig.shape
    core_r = max(int(round((soma_um / 2.0) / pixel_size_um)), 2)
    ring_r = int(round(core_r * 2.0))
    pad = ring_r + 2
    r0, r1 = max(int(r) - pad, 0), min(int(r) + pad + 1, H)
    c0, c1 = max(int(c) - pad, 0), min(int(c) + pad + 1, W)
    if r1 - r0 < 5 or c1 - c0 < 5:
        return None
    sub = sig[r0:r1, c0:c1].astype(np.float64)
    sub_d = (dapi[r0:r1, c0:c1].astype(np.float64)
             if dapi is not None else None)
    sub_m = stain_mask[r0:r1, c0:c1]
    ly, lx = int(r) - r0, int(c) - c0
    yy, xx = np.ogrid[:sub.shape[0], :sub.shape[1]]
    d2 = (yy - ly) ** 2 + (xx - lx) ** 2
    core = d2 <= core_r ** 2
    ring = (d2 > core_r ** 2) & (d2 <= ring_r ** 2)
    if not core.any() or not ring.any():
        return None

    f = []
    # --- clipped by the frame ---------------------------------------
    f.append(min(r, c, H - 1 - r, W - 1 - c) * pixel_size_um)
    f.append(sigma_um)

    # --- shape of the stained core ----------------------------------
    cm = sub_m & core
    n_core = int(cm.sum())
    area_um2 = n_core * pixel_size_um ** 2
    f.append(area_um2)
    if n_core >= 5:
        per = float(np.sum(cm ^ ndi.binary_erosion(cm))) * pixel_size_um
        f.append(float(4 * np.pi * area_um2 / (per ** 2)) if per > 0 else 0.0)
        ys, xs = np.nonzero(cm)
        box = ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
        f.append(n_core / box if box else 0.0)
    else:
        f += [0.0, 0.0]

    # --- brightness and overexposure --------------------------------
    cv, rv = sub[core], sub[ring]
    f.append(float(cv.mean()))
    f.append(float(np.percentile(cv, 90)))
    f.append(float(rv.mean()))
    f.append(float(cv.mean()) / (float(rv.mean()) + 1e-6))
    f.append(float((cv >= sat_level).mean()))
    f.append(float((rv >= sat_level).mean()))
    f.append((float(cv.mean()) - bg_mean) / (bg_std + 1e-6))

    # --- fragmentation ----------------------------------------------
    near = sub_m & (d2 <= ring_r ** 2)
    lab, n = ndi.label(near)
    f.append(float(n))
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        f.append(float(sizes.max()) / float(sizes.sum()))
    else:
        f.append(0.0)
    f.append(float(near.mean()))

    # --- a nucleus underneath ---------------------------------------
    if sub_d is not None:
        dc = sub_d[core]
        f.append(float(dc.mean()))
        thr_d = max(float(np.percentile(sub_d, 99)) * 0.35, 1e-6)
        f.append(float((dc >= thr_d).mean()))
        hot = sub_d >= thr_d
        if hot.any():
            hy, hx = np.nonzero(hot)
            f.append(float(np.hypot(hy.mean() - ly, hx.mean() - lx))
                     * pixel_size_um)
        else:
            f.append(float(ring_r) * pixel_size_um)
    else:
        f += [0.0, 0.0, 0.0]

    # --- crowding ----------------------------------------------------
    far = float(max(H, W)) * pixel_size_um
    if others is not None and len(others) > 1:
        d = np.hypot(others[:, 0] - r, others[:, 1] - c) * pixel_size_um
        d = np.sort(d)[1:]            # drop itself
        f.append(float(d[0]) if len(d) else far)
        f.append(float(d[1]) if len(d) > 1 else far)
        f.append(float((d <= 3 * (soma_um / 2.0)).sum()))
    else:
        f += [far, far, 0.0]

    return np.asarray(f, dtype=np.float32)


def image_context(sig, sat_pct=99.5):
    """Per-image values every candidate in it shares."""
    pos = sig[sig > 0]
    sat = float(np.percentile(pos, sat_pct)) if pos.size else 1.0
    # Background: below the Otsu split, which is most of a tissue section.
    try:
        t = float(threshold_otsu(pos)) if pos.size and pos.min() < pos.max() \
            else float(sig.mean())
    except Exception:
        t = float(sig.mean())
    bg = sig[sig <= t]
    bg_mean = float(bg.mean()) if bg.size else 0.0
    bg_std = float(bg.std()) if bg.size else 1.0
    return sat, bg_mean, bg_std, sig > t


def build(root, timepoints, image_subdir, channel, dapi_channel, pixel_size,
          soma_um, match_um, min_um, max_um, threshold, limit=0,
          verbose_every=10):
    X, y, groups, meta = [], [], [], []
    for tp in timepoints:
        somas_dir = os.path.join(root, tp, 'Output', 'somas')
        img_idx = index_images(os.path.join(root, tp, image_subdir))
        picks = picks_by_image(somas_dir)
        if not picks:
            print(f"  [{tp}] no somas folder at {somas_dir}")
            continue
        print(f"  [{tp}] {sum(len(v) for v in picks.values())} picks across "
              f"{len(picks)} images")
        for i, (base, pts) in enumerate(sorted(picks.items())):
            if limit and i >= limit:
                break
            path = lookup_image(base, img_idx)
            if path is None:
                continue
            try:
                sig = load_channel(path, channel)
                dapi = (load_channel(path, dapi_channel)
                        if dapi_channel else None)
            except Exception as e:
                print(f"    {base}: {e}")
                continue
            cands = propose(sig, pixel_size, min_um, max_um, threshold)
            if not len(cands):
                continue
            sat, bgm, bgs, mask = image_context(sig)
            tol_px = match_um / pixel_size
            pts_a = np.asarray(pts, dtype=float)
            for (cr, cc) in cands:
                v = candidate_features(sig, dapi, cr, cc, pixel_size, soma_um,
                                       cands, sat, bgm, bgs, mask)
                if v is None:
                    continue
                d = np.hypot(pts_a[:, 0] - cr, pts_a[:, 1] - cc)
                X.append(v)
                y.append(1 if d.min() <= tol_px else 0)
                groups.append(base)
                meta.append((base, float(cr), float(cc)))
            if verbose_every and (i + 1) % verbose_every == 0:
                print(f"    {i + 1} images, {len(X)} candidates, "
                      f"{int(np.sum(y))} of them yours")
    if not X:
        sys.exit("No candidates built — check --root and the folder names.")
    return (np.vstack(X), np.asarray(y, dtype=np.int32), np.asarray(groups),
            meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--timepoints', nargs='*', default=['.'])
    ap.add_argument('--image-subdir', default='Image Storage Directory')
    ap.add_argument('--channel', type=int, default=1)
    ap.add_argument('--dapi-channel', type=int, default=3,
                    help='0 to train without a nuclear channel')
    ap.add_argument('--pixel-size', type=float, default=0.1046)
    ap.add_argument('--soma-um', type=float, default=8.8,
                    help='typical soma diameter; check_soma_candidates.py '
                         '--diagnose measures it from your own outlines')
    ap.add_argument('--match-um', type=float, default=0.0,
                    help='how close a candidate must land to count as one of '
                         'your picks. 0 uses two thirds of --soma-um, the '
                         'distance at which it is the same cell')
    ap.add_argument('--min-soma-um', type=float, default=5.0)
    ap.add_argument('--max-soma-um', type=float, default=14.0)
    ap.add_argument('--threshold', type=float, default=0.02)
    ap.add_argument('--recall-target', type=float, default=0.95,
                    help="the share of your cells the model must find. The "
                         "operating point is the strictest threshold that "
                         "still reaches it, so it proposes as little as "
                         "possible while meeting the requirement. Set 0 to "
                         "choose by --miss-cost instead.")
    ap.add_argument('--miss-cost', type=float, default=4.0,
                    help='how much worse missing one of your cells is than '
                         'proposing a spurious one. A spurious candidate is '
                         'rejected later; a missed cell never enters the '
                         'study and nothing downstream says so.')
    ap.add_argument('--model', default='rf', choices=('rf', 'hgb', 'both'))
    ap.add_argument('--trees', type=int, default=400)
    ap.add_argument('--min-leaf', type=int, default=4)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='soma_picker_model.joblib')
    a = ap.parse_args()

    if a.match_um <= 0:
        a.match_um = 0.6 * a.soma_um
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.metrics import roc_auc_score
    except ImportError:
        sys.exit("Missing scikit-learn.  pip install scikit-learn joblib")

    print(f"Matching a candidate to a pick within {a.match_um:.1f} µm "
          f"(soma {a.soma_um:g} µm)\n")

    X = y = groups = None
    if a.cache and os.path.exists(a.cache):
        z = np.load(a.cache, allow_pickle=True)
        if z['X'].shape[1] == len(FEATURE_NAMES):
            X, y, groups = z['X'], z['y'], z['groups']
            print(f"Reusing features from {a.cache} "
                  f"({X.shape[0]:,} candidates x {X.shape[1]} features)\n")
        else:
            print(f"\n{a.cache} holds {z['X'].shape[1]} features but this "
                  f"version builds {len(FEATURE_NAMES)} — rebuilding.\n")
    if X is None:
        print("Proposing candidates and measuring them…")
        X, y, groups, _ = build(
            a.root, a.timepoints, a.image_subdir, a.channel, a.dapi_channel,
            a.pixel_size, a.soma_um, a.match_um, a.min_soma_um, a.max_soma_um,
            a.threshold, a.limit)
        if a.cache:
            np.savez_compressed(a.cache, X=X, y=y, groups=groups)
            print(f"  cached to {a.cache}")

    n_pos = int(y.sum())
    print(f"\n{X.shape[0]:,} candidates, {n_pos:,} of them yours "
          f"({100 * n_pos / len(y):.1f}%)")
    print(f"  so the model must reject "
          f"{100 * (1 - n_pos / len(y)):.0f}% of what it sees\n")
    if n_pos == 0 or n_pos == len(y):
        sys.exit(
            "Only one kind of candidate here, so there is nothing to learn: "
            + ("every candidate matches a pick." if n_pos == len(y)
               else "no candidate matches any pick.")
            + "\n  If everything matches, the detector is proposing only the "
              "cells you took and\n  a classifier has no work to do -- lower "
              "--threshold so it proposes the ones\n  you rejected too. If "
              "nothing matches, check --match-um against --soma-um, and that\n"
              "  --channel holds the stain.")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    tr, te = next(gss.split(X, y, groups))
    print(f"train: {len(tr):,} candidates from "
          f"{len(set(groups[tr]))} images")
    print(f"test : {len(te):,} candidates from "
          f"{len(set(groups[te]))} images (held out entirely)\n")

    # Weight a miss heavier than a false alarm. A spurious candidate costs a
    # click; a missed cell is absent from the study with nothing to show it.
    w = {1: len(tr) / (2.0 * max(int((y[tr] == 1).sum()), 1)) * a.miss_cost,
         0: len(tr) / (2.0 * max(int((y[tr] == 0).sum()), 1))}
    print(f"class weights: yours {w[1]:.2f}, not-yours {w[0]:.2f} "
          f"(miss-cost {a.miss_cost})")

    def _fit(kind):
        if kind == 'rf':
            print(f"\nRandom forest ({a.trees} trees, leaf {a.min_leaf})…")
            clf = RandomForestClassifier(
                n_estimators=a.trees, min_samples_leaf=a.min_leaf,
                n_jobs=-1, random_state=0, class_weight=w)
            clf.fit(X[tr], y[tr])
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier
            print(f"\nGradient boosting (max {a.trees} rounds, "
                  f"leaf {a.min_leaf})…")
            sw = np.where(y[tr] == 1, w[1], w[0]).astype(float)
            clf = HistGradientBoostingClassifier(
                max_iter=a.trees, min_samples_leaf=a.min_leaf,
                early_stopping=True, validation_fraction=0.1, random_state=0)
            clf.fit(X[tr], y[tr], sample_weight=sw)
        p = clf.predict_proba(X[te])[:, 1]
        try:
            print(f"  ROC AUC {roc_auc_score(y[te], p):.3f}")
        except ValueError:
            pass
        print(f"  {'cut':>5} {'recall':>8} {'precision':>10} "
              f"{'kept/image':>11} {'cost':>7}")
        n_img = max(len(set(groups[te])), 1)
        best, rows = None, []
        for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            pred = p >= cut
            tp_ = int((pred & (y[te] == 1)).sum())
            fp_ = int((pred & (y[te] == 0)).sum())
            fn_ = int((~pred & (y[te] == 1)).sum())
            rec = tp_ / max(tp_ + fn_, 1)
            prec = tp_ / max(tp_ + fp_, 1)
            cost = (a.miss_cost * fn_ + fp_) / max(len(te), 1)
            row = dict(cut=cut, cost=cost, recall=rec, precision=prec,
                       kept=(tp_ + fp_) / n_img)
            rows.append(row)
            mark = ''
            if a.recall_target > 0:
                # The strictest cut that still finds enough. Choosing by a
                # cost instead let an arbitrary weight pick the end of a flat
                # curve -- on real data it took the LOWEST recall available,
                # which is the opposite of what the weight was meant to buy.
                if rec >= a.recall_target and (
                        best is None or cut > best['cut']):
                    best = row
                    mark = '  <-'
            elif best is None or cost < best['cost']:
                best = row
                mark = '  <-'
            print(f"  {cut:>5} {100 * rec:7.1f}% {100 * prec:9.1f}% "
                  f"{(tp_ + fp_) / n_img:10.1f} {cost:7.4f}{mark}")
        if best is None:
            # Nothing reached the target. Say so, and fall back to the best
            # recall available rather than silently picking something else.
            best = max(rows, key=lambda r: r['recall'])
            print(f"  no threshold reaches {100 * a.recall_target:.0f}% "
                  f"recall; the best available is "
                  f"{100 * best['recall']:.1f}% at cut {best['cut']}")
        return dict(kind=kind, clf=clf, p=p, best=best, rows=rows)

    kinds = ('rf', 'hgb') if a.model == 'both' else (a.model,)
    runs = [_fit(k) for k in kinds]
    # Among models reaching the target, prefer the one proposing least.
    if a.recall_target > 0:
        runs.sort(key=lambda r: (-(r['best']['recall'] >= a.recall_target),
                                 r['best']['kept']))
    else:
        runs.sort(key=lambda r: r['best']['cost'])
    won = runs[0]
    clf, p, best = won['clf'], won['p'], won['best']
    if len(runs) > 1:
        print("\n" + "=" * 60)
        if a.recall_target > 0:
            print(f"Model comparison — at {100 * a.recall_target:.0f}% recall, "
                  f"fewest proposals wins")
            for r in runs:
                b = r['best']
                ok = '' if b['recall'] >= a.recall_target else '  (short of '\
                     'the target)'
                print(f"  {_MODEL_NAMES[r['kind']]:<18} "
                      f"{b['kept']:5.1f} per image   "
                      f"recall {100 * b['recall']:5.1f}%   "
                      f"precision {100 * b['precision']:5.1f}%{ok}")
        else:
            print("Model comparison — weighted error (lower is better)")
            for r in runs:
                print(f"  {_MODEL_NAMES[r['kind']]:<18} "
                      f"{r['best']['cost']:.4f}  "
                      f"recall {100 * r['best']['recall']:5.1f}%  "
                      f"precision {100 * r['best']['precision']:5.1f}%")
        print(f"\n  Keeping {_MODEL_NAMES[won['kind']]}.")
        print("=" * 60)

    print(f"\nChosen: cut {best['cut']}"
          + (f" — the strictest reaching {100 * a.recall_target:.0f}% recall"
             if a.recall_target > 0 else " — lowest weighted error"))
    print(f"  finds {100 * best['recall']:.1f}% of the cells you picked")
    print(f"  {100 * best['precision']:.1f}% of what it proposes is one you took")
    print(f"  proposes {best['kept']:.1f} per image")

    # Does it pick as many cells per image as you do? An average can look fine
    # while the model takes twice as many from easy images and none from hard
    # ones, and that would change which cells the study is built on.
    pred = p >= best['cut']
    per_img = {}
    for i, g in enumerate(groups[te]):
        d = per_img.setdefault(g, [0, 0])
        d[0] += int(y[te][i] == 1)
        d[1] += int(pred[i])
    yours = np.array([v[0] for v in per_img.values()], dtype=float)
    mine = np.array([v[1] for v in per_img.values()], dtype=float)
    print(f"\nPer image, across {len(per_img)} held-out images:")
    print(f"  you picked  median {np.median(yours):.0f}  "
          f"range {yours.min():.0f}–{yours.max():.0f}")
    print(f"  it proposes median {np.median(mine):.0f}  "
          f"range {mine.min():.0f}–{mine.max():.0f}")
    if len(yours) > 2 and yours.std() > 0 and mine.std() > 0:
        print(f"  correlation between them: "
              f"{float(np.corrcoef(yours, mine)[0, 1]):.2f}  "
              f"(1.0 would mean it takes more where you did)")

    if hasattr(clf, 'feature_importances_'):
        imp = sorted(zip(FEATURE_NAMES, clf.feature_importances_),
                     key=lambda z: -z[1])[:10]
        print("\nMost useful features")
        for n, v in imp:
            print(f"  {v:.3f}  {n}")

    joblib.dump({'model': clf, 'meta': dict(
        features=FEATURE_NAMES, pixel_size_um=a.pixel_size,
        channel=a.channel, dapi_channel=a.dapi_channel,
        soma_um=a.soma_um, match_um=a.match_um,
        min_soma_um=a.min_soma_um, max_soma_um=a.max_soma_um,
        blob_threshold=a.threshold, prob_cut=best['cut'],
        miss_cost=a.miss_cost, model_kind=won['kind'],
        sklearn_version=_sk_version())}, a.out, compress=3)
    print(f"\nSaved -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")

    print("\nHow to read this:")
    print("  Recall is the number that matters. A candidate it proposes that")
    print("  you would not have picked costs you a click to delete; a cell it")
    print("  misses is simply absent from the study, and no later step says")
    print("  so. That is why misses are weighted heavier here.")
    print("  Per-image counts matter as much as the averages. Soma picking")
    print("  decides which cells the study is built on, so a model that takes")
    print("  plenty from clean images and few from difficult ones shifts the")
    print("  sample even while its overall recall looks good.")


if __name__ == '__main__':
    main()
