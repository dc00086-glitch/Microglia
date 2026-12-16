#!/usr/bin/env python3
"""Touching somas must not come out of Automatic mode overlapping.

The model outlines one soma at a time with no sight of its neighbours, so
two microglia whose cell bodies touch can both claim the same pixels. The
DAPI route never has this problem because it grows every soma at once
from a shared queue; Automatic needs the equivalent applied afterwards.

The rule: a contested pixel goes to the nearest seed centre, which is
where competitive growth lands when all seeds start together and advance
at the same rate. A pixel only one soma claims is never touched, so a
cell with nothing near it comes through unchanged.

    python3 tools/test_outline_overlap.py
"""

import importlib.util
import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

spec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
app = importlib.util.module_from_spec(spec)
sys.modules["mmps_app"] = app
spec.loader.exec_module(app)

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


# The analyser class, borrowed for its two geometry methods only.
CLS = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, '_resolve_outline_overlaps'):
        CLS = o
        break


class Stub(object):
    """Just enough object to call the two methods under test."""
    _polygon_to_mask = CLS._polygon_to_mask
    _resolve_outline_overlaps = CLS._resolve_outline_overlaps


stub = Stub()
SHAPE = (160, 160)


def disc(cy, cx, r, n=64):
    """A circular outline as (row, col) points, the way MMPS stores them."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cy + r * np.sin(a), cx + r * np.cos(a)) for a in t]


def area(points):
    return int((stub._polygon_to_mask(points, SHAPE) > 0).sum())


def overlap(a, b):
    ma = stub._polygon_to_mask(a, SHAPE) > 0
    mb = stub._polygon_to_mask(b, SHAPE) > 0
    return int((ma & mb).sum())


print("\n1. two overlapping somas are separated")
# Centres 24 px apart with radius 18 each: they overlap substantially.
a = disc(80, 68, 18)
b = disc(80, 92, 18)
before = overlap(a, b)
check("they do overlap to begin with", before > 100, '%d px' % before)
items = [('A', a, (80, 68)), ('B', b, (80, 92))]
changed = stub._resolve_outline_overlaps(items, SHAPE)
check("both outlines were changed", set(changed) == {'A', 'B'},
      str(sorted(changed)))
after = overlap(changed.get('A', a), changed.get('B', b))
check("the overlap is gone or nearly so", after <= 2, '%d px' % after)

print("\n2. nothing is thrown away that did not have to be")
kept = area(changed['A']) + area(changed['B'])
orig = area(a) + area(b)
check("the pair keeps all the area it did not share",
      kept >= orig - before - 60, 'kept %d of %d, shared %d'
      % (kept, orig, before))
check("neither soma is emptied",
      area(changed['A']) > 0.5 * area(a)
      and area(changed['B']) > 0.5 * area(b))

print("\n3. the split follows the nearer centre")
# A pixel on the midline between them should go to whichever is nearer;
# a pixel deep inside A must stay with A.
ma = stub._polygon_to_mask(changed['A'], SHAPE) > 0
mb = stub._polygon_to_mask(changed['B'], SHAPE) > 0
check("a pixel deep inside A is still A's", ma[80, 62] and not mb[80, 62])
check("a pixel deep inside B is still B's", mb[80, 98] and not ma[80, 98])

print("\n4. somas that do not touch are left exactly alone")
far_a = disc(40, 40, 15)
far_b = disc(120, 120, 15)
check("they do not overlap", overlap(far_a, far_b) == 0)
none = stub._resolve_outline_overlaps(
    [('A', far_a, (40, 40)), ('B', far_b, (120, 120))], SHAPE)
check("nothing is reported as changed", none == {}, str(sorted(none)))

print("\n5. a single soma, or none, is a no-op")
check("one soma", stub._resolve_outline_overlaps(
    [('A', a, (80, 68))], SHAPE) == {})
check("no somas", stub._resolve_outline_overlaps([], SHAPE) == {})
check("a degenerate outline is skipped, not crashed on",
      stub._resolve_outline_overlaps(
          [('A', [(1.0, 1.0), (2.0, 2.0)], (1, 1)),
           ('B', far_b, (120, 120))], SHAPE) == {})

print("\n6. three in a row each keep their own territory")
t = [('L', disc(80, 55, 16), (80, 55)),
     ('M', disc(80, 78, 16), (80, 78)),
     ('R', disc(80, 101, 16), (80, 101))]
ch = stub._resolve_outline_overlaps(t, SHAPE)
got = {k: ch.get(k, dict(((x[0], x[1]) for x in t))[k]) for k in 'LMR'}
pairs = [('L', 'M'), ('M', 'R'), ('L', 'R')]
worst = max(overlap(got[x], got[y]) for x, y in pairs)
check("no pair still overlaps", worst <= 2, '%d px' % worst)
check("the middle one survives", area(got['M']) > 0.25 * area(t[1][1]),
      '%d px' % area(got['M']))

print("\n7. each result is a single blob, not a pinched pair")
from scipy import ndimage as ndi                               # noqa: E402
for k in 'LMR':
    m = stub._polygon_to_mask(got[k], SHAPE) > 0
    _lab, n = ndi.label(m)
    check("%s is one connected piece" % k, n == 1, '%d pieces' % n)

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
