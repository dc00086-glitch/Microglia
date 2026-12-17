#!/usr/bin/env python3
"""The stain proposes, the nuclear stain confirms.

Difference-of-Gaussians on the cell stain is the best proposer measured on
this study -- about 94% of real picks at eight candidates each -- and its
false alarms are mostly process crossings and bright patches. Those have
no nucleus under them; a microglia does. So the stain says where to look
and the nuclear channel says what is a cell.

The first version of this SEGMENTED the nuclei and asked how far the
nearest one was. On real data that cost 62% of recall, and the segmenting
was why: on a synthetic field of 300 nuclei it found between 7 and 22,
because a global percentile cut takes only the peak off each nucleus and
the 10 um2 size floor then discards those peaks -- 10 um2 at 0.104 um/px
is a disc of radius 1.8 um, larger than what the cut leaves. Section 5
keeps that failure on the record.

Nothing here segments now. The question is not "where are all the nuclei"
but "is there one under this point", and the second needs no threshold,
no labelling and no size floor.

    python3 tools/test_nucleus_proposer.py
"""

import importlib.util
import os
import sys
import warnings

warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from scipy import ndimage

spec = importlib.util.spec_from_file_location(
    "cands", os.path.join(ROOT, "check_soma_candidates.py"))
C = importlib.util.module_from_spec(spec)
sys.modules["cands"] = C
spec.loader.exec_module(C)

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


P = 0.104
SHAPE = (400, 400)


def blob(img, cy, cx, radius_um, peak=1.0):
    r = radius_um / P
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    img += peak * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2)
                         / (2.0 * (r / 2.0) ** 2))
    return img


def near(found, want, tol_um=2.0):
    if len(found) == 0:
        return False
    d = np.hypot(found[:, 0] - want[0], found[:, 1] - want[1]) * P
    return bool(d.min() <= tol_um)


CELLS = [(100, 100), (100, 300)]
DECOY = (300, 200)

sig = np.zeros(SHAPE)
dapi = np.zeros(SHAPE)
for (cy, cx) in CELLS:
    blob(sig, cy, cx, 4.4)
    blob(dapi, cy, cx, 2.5)
blob(sig, DECOY[0], DECOY[1], 4.4)      # stain with no nucleus under it
dapi += 0.02 * np.random.RandomState(0).rand(*SHAPE)   # dim background

print("\n1. the stain proposes all three, decoy included")
raw = C.propose(sig, P, 6.0, 12.0, 0.02)
for c in CELLS + [DECOY]:
    check("stain proposes %s" % (c,), near(raw, c))

print("\n2. the nuclear score separates cells from the decoy")
sup = C.dapi_support(dapi, raw, P, 2.0)
cell_scores, decoy_scores = [], []
for (r, c), v in zip(raw, sup):
    if min(np.hypot(r - a, c - b) for a, b in CELLS) < 30:
        cell_scores.append(v)
    else:
        decoy_scores.append(v)
check("cells score high", min(cell_scores) > 0.9,
      '%.3f' % min(cell_scores))
check("the decoy scores low", max(decoy_scores) < 0.7,
      '%.3f' % max(decoy_scores))
check("and they do not overlap", min(cell_scores) > max(decoy_scores))

print("\n3. the cut keeps the cells and drops the decoy")
got = C.propose_iba1_nucleus(sig, dapi, P, 6.0, 12.0, 0.02, dapi_rank=0.80)
for c in CELLS:
    check("kept %s" % (c,), near(got, c))
check("dropped the decoy", not near(got, DECOY))

print("\n4. the cut is a dial, and a rank means the same at any exposure")
loose = C.propose_iba1_nucleus(sig, dapi, P, 6.0, 12.0, 0.02, dapi_rank=0.0)
strict = C.propose_iba1_nucleus(sig, dapi, P, 6.0, 12.0, 0.02,
                                dapi_rank=0.999)
check("no cut keeps everything", len(loose) == len(raw))
check("an impossible cut keeps nothing", len(strict) == 0)
# The same scene at a different exposure must score the same, which is the
# whole reason the score is a rank and not a raw intensity.
bright = C.dapi_support(dapi * 7.0, raw, P, 2.0)
check("scores are unchanged by exposure",
      float(np.abs(bright - sup).max()) < 1e-9,
      '%.3g' % float(np.abs(bright - sup).max()))

print("\n5. the segmenting it replaced really did lose nuclei")
# 300 well separated nuclei on a dark field. Anything claiming to find
# nuclei should find most of them.
# At a realistic density. A 600 px field at 0.104 um/px is 62 um across,
# which holds a few dozen cells, not hundreds -- an earlier version of
# this packed 300 nuclei into it, leaving no gap anywhere and making the
# scores meaningless. Nuclei here sit about 8 um apart, on a jittered
# grid rather than by rejection sampling, which at any useful density
# spins forever.
field = np.zeros((600, 600))
rng = np.random.RandomState(1)
step = int(round(8.0 / P))
placed = [(gy + rng.randint(-6, 7), gx + rng.randint(-6, 7))
          for gy in range(40, 560, step)
          for gx in range(40, 560, step)]
yy, xx = np.ogrid[:600, :600]
sig2 = ((2.5 / P) / 2.0) ** 2
for cy, cx in placed:
    field += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig2))
seg = C.nucleus_centres(field, P, min_nucleus_um2=10.0, pct=90.0)
check("the old segmenting misses most of them",
      len(seg) < 0.6 * len(placed),
      '%d of %d' % (len(seg), len(placed)))
# The replacement does not count nuclei at all, so ask it the question it
# is actually for: does each nucleus centre look nuclear?
score = C.dapi_support(field, np.array(placed, dtype=float), P, 2.0)
check("every real nucleus scores above 0.8",
      float(score.min()) > 0.8, 'worst %.3f' % float(score.min()))
# And somewhere with no nucleus does not.
# Midway between four neighbours is as far from a nucleus as this field
# gets, and is where a false candidate would sit.
half = step // 2
gaps = [(gy + half, gx + half) for gy in range(40, 560 - step, step)
        for gx in range(40, 560 - step, step)][:50]
gap_score = C.dapi_support(field, np.array(gaps, dtype=float), P, 2.0)
check("empty places score below 0.8",
      float(gap_score.max()) < 0.8, 'worst %.3f' % float(gap_score.max()))

print("\n6. nothing in a channel is not a crash")
empty = np.zeros(SHAPE)
check("no nuclear stain", len(C.propose_iba1_nucleus(
    sig, empty, P, 6.0, 12.0, 0.02)) == 0)
check("no cell stain", len(C.propose_iba1_nucleus(
    empty, dapi, P, 6.0, 12.0, 0.02)) == 0)
check("both empty", len(C.propose_iba1_nucleus(
    empty, empty, P, 6.0, 12.0, 0.02)) == 0)
check("no candidates means no scores",
      len(C.dapi_support(dapi, np.empty((0, 2)), P, 2.0)) == 0)

print("\n7. a candidate at the edge of the frame is scored, not skipped")
edge = np.array([[2.0, 2.0], [SHAPE[0] - 3.0, SHAPE[1] - 3.0]])
es = C.dapi_support(dapi, edge, P, 2.0)
check("both edge candidates got a score", len(es) == 2 and np.isfinite(es).all())

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
