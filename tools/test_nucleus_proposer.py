#!/usr/bin/env python3
"""The stain proposes, the nucleus confirms.

Difference-of-Gaussians on the cell stain is the best proposer measured on
this study -- about 92% of real picks at eleven candidates each -- and its
false alarms are mostly process crossings and bright patches of stain.
Those have no nucleus under them; a microglia does. So the stain says
where to look and the nuclear channel says what is a cell.

That is the opposite of asking the nuclear channel to find microglia among
every nucleus in a cortical section, which measured 29% here. The
difference is which channel is doing which job.

This checks the filter does what it claims on images where the answer is
known by construction, before anyone spends a run on real data.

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

spec = importlib.util.spec_from_file_location(
    "cands", os.path.join(ROOT, "check_soma_candidates.py"))
cands = importlib.util.module_from_spec(spec)
sys.modules["cands"] = cands
spec.loader.exec_module(cands)

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


P = 0.104          # µm per pixel, as in the study
SHAPE = (400, 400)


def blob(img, cy, cx, radius_um, peak=1.0):
    r = radius_um / P
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    img += peak * np.exp(-d2 / (2.0 * (r / 2.0) ** 2))
    return img


def near(found, want, tol_um=2.0):
    """Is there a candidate within tol of this point?"""
    if len(found) == 0:
        return False
    d = np.hypot(found[:, 0] - want[0], found[:, 1] - want[1]) * P
    return bool(d.min() <= tol_um)


# A scene with three things in it: two real cells (stain + nucleus) and one
# bright patch of stain with nothing under it, which is what a process
# crossing looks like to a blob detector.
CELLS = [(100, 100), (100, 300)]
DECOY = (300, 200)

sig = np.zeros(SHAPE)
dapi = np.zeros(SHAPE)
for (cy, cx) in CELLS:
    blob(sig, cy, cx, 4.4)          # soma, ~8.8 µm across
    blob(dapi, cy, cx, 2.5)         # its nucleus
blob(sig, DECOY[0], DECOY[1], 4.4)  # stain with no nucleus

print("\n1. nuclei are found where they were put")
nuc = cands.nucleus_centres(dapi, P, min_nucleus_um2=5.0, pct=90.0)
check("two nuclei", len(nuc) == 2, str(len(nuc)))
for c in CELLS:
    check("a nucleus at %s" % (c,), near(nuc, c))
check("none at the decoy", not near(nuc, DECOY))

print("\n2. the stain alone proposes all three, decoy included")
raw = cands.propose(sig, P, 6.0, 12.0, 0.02)
for c in CELLS + [DECOY]:
    check("stain proposes %s" % (c,), near(raw, c))

print("\n3. the nucleus requirement drops the decoy and keeps the cells")
ex = {}
got = cands.propose_iba1_nucleus(sig, dapi, P, 6.0, 12.0, 0.02,
                                 nucleus_um=4.0, min_nucleus_um2=5.0,
                                 dapi_pct=90.0, explain=ex)
for c in CELLS:
    check("kept %s" % (c,), near(got, c))
check("dropped the decoy", not near(got, DECOY))
check("the explanation counts match",
      ex.get('candidates', 0) >= 3 and ex.get('kept') == len(got),
      str(ex))

print("\n4. the distance is the dial, and it behaves")
# Nudge a nucleus away from its soma centre and watch the cell drop out as
# the tolerance tightens. This is the failure that matters: the stain
# centre and the nucleus centre are not the same point on a real cell, so
# too tight a tolerance throws away real somas.
off = np.zeros(SHAPE)
blob(off, CELLS[0][0], CELLS[0][1], 2.5)              # nucleus on centre
blob(off, CELLS[1][0] + 29, CELLS[1][1], 2.5)         # ~3 µm off centre
tight = cands.propose_iba1_nucleus(sig, off, P, 6.0, 12.0, 0.02,
                                   nucleus_um=1.5, min_nucleus_um2=5.0)
loose = cands.propose_iba1_nucleus(sig, off, P, 6.0, 12.0, 0.02,
                                   nucleus_um=5.0, min_nucleus_um2=5.0)
check("tight tolerance loses the offset cell", not near(tight, CELLS[1]))
check("loose tolerance keeps it", near(loose, CELLS[1]))
check("the on-centre cell survives either way",
      near(tight, CELLS[0]) and near(loose, CELLS[0]))
check("the decoy stays out at both", not near(tight, DECOY)
      and not near(loose, DECOY))

print("\n5. nothing in a channel is not a crash")
empty = np.zeros(SHAPE)
check("no nuclei at all", len(cands.propose_iba1_nucleus(
    sig, empty, P, 6.0, 12.0, 0.02)) == 0)
check("no stain at all", len(cands.propose_iba1_nucleus(
    empty, dapi, P, 6.0, 12.0, 0.02)) == 0)
check("both empty", len(cands.propose_iba1_nucleus(
    empty, empty, P, 6.0, 12.0, 0.02)) == 0)

print("\n6. a nucleus too small to believe is ignored")
speck = np.zeros(SHAPE)
blob(speck, DECOY[0], DECOY[1], 0.4, peak=1.0)   # a dot, not a nucleus
with_speck = cands.propose_iba1_nucleus(sig, speck, P, 6.0, 12.0, 0.02,
                                        nucleus_um=4.0,
                                        min_nucleus_um2=10.0)
check("a speck does not qualify the decoy", not near(with_speck, DECOY))

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
