#!/usr/bin/env python3
"""Fail if the app cannot use a gradient-boosted model.

Both trainers can now fit a random forest or a gradient-boosted model and keep
whichever scores better. The app loads whatever was kept, so it has to work
with either -- and the ways they differ are easy to depend on by accident:

  * a forest has .estimators_ with node counts; boosting has neither
  * a forest has .feature_importances_; boosting does not

Both wrappers only ever call predict_proba, which is the point -- but a future
change that reaches for a forest-only attribute would break the app for half
the models it can be given, and only for people who happened to train the
other kind.

    python3 tools/test_learner_choice.py
"""
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, 'MMPSv2.12.py')


def check_trainers():
    """Both trainers must offer the choice, and guard the forest-only bits."""
    ok = True
    for name in ('train_soma_model.py', 'train_mask_qa.py'):
        src = open(os.path.join(ROOT, name)).read()
        if "'--model'" not in src:
            print(f"  {name}: no --model option")
            ok = False
        if 'HistGradientBoostingClassifier' not in src:
            print(f"  {name}: never fits a gradient-boosted model")
            ok = False
        if 'model_kind' not in src:
            print(f"  {name}: does not record which learner it kept")
            ok = False
        # Forest-only attributes must be reached for defensively.
        for attr in ('feature_importances_', 'estimators_'):
            for m in re.finditer(rf'\.{attr}\b', src):
                # Look both ways: the guard is often part of the same
                # statement and reads AFTER the attribute it protects,
                # as in `x if hasattr(clf, 'estimators_') else 0`.
                window = src[max(0, m.start() - 400):m.start() + 400]
                if f"hasattr(clf, '{attr}')" in window:
                    continue
                ln = src[:m.start()].count('\n') + 1
                print(f"  {name}:{ln}: uses .{attr} without checking it "
                      f"exists — boosting has no such attribute")
                ok = False
    if ok:
        print("  trainers        offer --model, record it, and guard the "
              "forest-only attributes")
    return ok


def app_class(class_name, helper_names, tail):
    """Pull one model wrapper out of MMPS with the helpers it calls."""
    import cv2
    from scipy import ndimage
    src = open(TARGET).read()
    parts = []
    m = re.search(r'^_MQ_FEATURE_NAMES = \[.*?^\]', src, re.S | re.M)
    if m:
        parts.append(m.group(0))
    for n in helper_names:
        mm = re.search(rf'^def {n}\(.*?(?=\n\ndef |\n\nclass |\n\n# )',
                       src, re.S | re.M)
        if mm:
            parts.append(mm.group(0))
    mm = re.search(rf'^class {class_name}:.*?(?={tail})', src, re.S | re.M)
    if not mm:
        sys.exit(f"FAIL: {class_name} is missing from MMPS")
    parts.append(mm.group(0))
    ns = {'np': np, 'cv2': cv2, 'ndi': ndimage, 'ndimage': ndimage,
          'os': os, 'sys': sys, '_ML_DIAG': {'done': True},
          'MIN_OUTLINE_POINTS': 3, '_ML_LOAD_MESSAGES': []}
    try:
        from skimage.morphology import skeletonize
        ns['skeletonize'] = skeletonize
    except Exception:
        pass
    exec(compile("\n\n".join(parts), TARGET, 'exec'), ns)
    return ns


def boosted(n_features, seed=0):
    """A tiny gradient-boosted classifier over n_features columns."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    X = rng.random((400, n_features))
    y = (X[:, 0] + rng.normal(0, 0.1, 400) > 0.5).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=12, random_state=0)
    clf.fit(X, y)
    return clf


def main():
    import tempfile
    import joblib
    ok = check_trainers()
    fails = 0 if ok else 1

    with tempfile.TemporaryDirectory() as d:
        # ---- mask QA ------------------------------------------------
        ns = app_class('_MaskQAModel',
                       ['_mq_image_stats', '_mq_mask_features', '_mq_pick',
                        '_mq_soma_confidence'],
                       r'\n\n_MQ_MODEL = ')
        feats = ns['_MQ_FEATURE_NAMES']
        p = os.path.join(d, 'qa.joblib')
        joblib.dump({'model': boosted(len(feats)),
                     'meta': dict(features=feats, pixel_size_um=0.104,
                                  signal_channel=1, dapi_channel=3,
                                  prob_cut=0.5, select_rule='band',
                                  model_kind='hgb')}, p)
        mq = ns['_MaskQAModel'](p)
        if not mq.usable():
            print("  mask QA: refused a gradient-boosted model")
            fails += 1
        else:
            H = W = 160
            yy, xx = np.ogrid[:H, :W]
            cy, cx = 80, 80
            d2 = (yy - cy) ** 2 + (xx - cx) ** 2
            soma = d2 < 9 ** 2
            sig = np.exp(-d2 / (2 * 18.0 ** 2)) * 160 + 28
            dapi = np.exp(-d2 / (2 * 7.0 ** 2)) * 120 + 16
            ladder = [(a, d2 < int(np.sqrt(a / np.pi) * 3.2) ** 2)
                      for a in (150, 200, 250)]
            chosen, conf, per = mq.score_soma(ladder, sig, dapi, soma, 0.104,
                                              (cy, cx), [(cy, cx)])
            if conf is None or len(per) != len(ladder):
                print(f"  mask QA: score_soma returned {chosen}, {conf}, "
                      f"{len(per)} rungs")
                fails += 1
            else:
                print(f"  mask QA         boosted model sized a cell "
                      f"({chosen}, confidence {conf:.2f})")

        # ---- soma outlining ------------------------------------------
        ns = app_class('_MLSomaOutliner',
                       ['_ml_pixel_features', '_ml_radial_contour', '_ml_disk',
                        '_ml_patch_around', '_ml_mask_from_prob', '_ml_otsu',
                        '_simplify_contour', '_ml_note'],
                       r'\n\n_ML_OUTLINER = ')
        scales = (1.0, 2.0, 4.0)
        n_feat = 1 + 3 + 6 * len(scales) + 1 * (len(scales) + 2)
        p = os.path.join(d, 'soma.joblib')
        joblib.dump({'model': boosted(n_feat),
                     'meta': dict(scales=scales, half=40, prob_cut=0.5,
                                  open_r=0, mode='cc', pixel_size_um=0.104,
                                  channel=1, extra_channels=[3],
                                  channel_names=['iba1', 'dapi'],
                                  trained_on='raw', model_kind='hgb')}, p)
        ml = ns['_MLSomaOutliner'](p)
        roles = ml.channel_roles()
        if roles != [('iba1', 1), ('dapi', 3)]:
            print(f"  soma: channel roles came back {roles}")
            fails += 1
        H = W = 200
        yy, xx = np.ogrid[:H, :W]
        cy, cx = 100, 100
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        sig = np.exp(-d2 / (2 * 18.0 ** 2)) * 160 + 28
        dapi = np.exp(-d2 / (2 * 7.0 ** 2)) * 120 + 16
        pts, conf = ml.outline(sig, (cy, cx), 0.104, [dapi])
        if pts is None:
            print("  soma: a boosted model produced no outline at all")
            fails += 1
        else:
            print(f"  soma outlining  boosted model outlined a cell "
                  f"({len(pts)} points)")

    if fails:
        sys.exit(f"\nFAIL: {fails} problem(s). The app must work with either "
                 f"learner — whichever the trainer kept is what it gets.")
    print("PASS: both wrappers drive a gradient-boosted model, and the "
          "trainers guard the forest-only attributes.")


if __name__ == '__main__':
    main()
