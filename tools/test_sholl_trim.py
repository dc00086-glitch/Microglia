#!/usr/bin/env python3
"""Pin the two Sholl faults that 187 real cells exposed.

The first is `trimZeroCounts`, whose name says the opposite of what it
does. The second is a floating-point round trip that moves the circles.

    profile.removeIf(entry -> entry.radius == 0 || entry.count == 0);

It is a filter, not a trim: every zero-count radius goes, wherever it
sits, so a surviving profile need not be an arithmetic run and can have
holes in the middle. Reading it as "trim the ends" leaves interior zeros
in, and every statistic that divides by the number of entries then comes
out low by exactly the fraction of radii that should not be there.

That is not a hypothetical. Nine profiles exported by SNT itself were
checked: not one contains a single zero count, and one spans 100 radius
slots in 98 rows. Before this was fixed, the mean, median, skewness,
kurtosis, centroid and both regressions disagreed with SNT on about a
third of 187 real cells.

    python3 tools/test_sholl_trim.py
"""

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmps_ij import sholl_port as sp

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-60s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


RAD = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])
CNT = np.array([0.0, 3.0, 0.0, 0.0, 5.0, 2.0, 0.0, 0.0])

print("\n1. zeros go from everywhere, not just the ends")
r, c = sp.trim_zero_counts(RAD, CNT)
check("only the non-zero counts survive", list(c) == [3.0, 5.0, 2.0],
      str(list(c)))
check("their radii come with them",
      [round(x, 6) for x in r] == [1.1, 1.4, 1.5], str(list(r)))
check("the result is NOT a contiguous run",
      abs((r[1] - r[0]) - (r[2] - r[1])) > 1e-9)

print("\n2. the statistics are computed on what survives")
stats = sp.linear_stats(RAD, CNT)
check("mean is 10/3, not 10/5", abs(stats['mean_of_intersections']
                                   - 10.0 / 3.0) < 1e-12,
      '%r' % stats['mean_of_intersections'])
check("sum is unchanged by the filter",
      stats['sum_of_intersections'] == 10.0)
check("median is of the three survivors",
      stats['median_of_intersections'] == 3.0)
check("intersecting_radii counts the survivors",
      stats['intersecting_radii'] == 3)
check("enclosing_radius is the last surviving radius",
      abs(stats['enclosing_radius'] - 1.5) < 1e-12,
      '%r' % stats['enclosing_radius'])
check("primary_branches is the first surviving count",
      stats['primary_branches'] == 3.0)
check("centroid_radius averages the surviving radii",
      abs(stats['centroid_radius'] - np.mean([1.1, 1.4, 1.5])) < 1e-12)

print("\n3. a profile with no interior zeros is untouched")
# This is the case that let the fault hide: on such a profile the wrong
# reading and the right one agree exactly, and two cells checked against
# SNT's own profiles were both of this kind.
rad = np.arange(1.0, 2.0, 0.1)
cnt = np.array([0.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0])[:len(rad)]
r2, c2 = sp.trim_zero_counts(rad, cnt)
ends_only = cnt[np.nonzero(cnt)[0][0]:np.nonzero(cnt)[0][-1] + 1]
check("filtering and end-trimming agree here",
      list(c2) == list(ends_only), '%s vs %s' % (list(c2), list(ends_only)))

print("\n4. an all-zero profile yields nothing, and does not raise")
r3, c3 = sp.trim_zero_counts(np.array([1.0, 2.0]), np.array([0.0, 0.0]))
check("empty result", len(r3) == 0 and len(c3) == 0)
check("linear_stats returns an empty dict",
      sp.linear_stats(np.array([1.0, 2.0]), np.array([0.0, 0.0])) == {})

print("\n5. the regressions use the filtered profile too")
n1 = sp.normalized_stats(RAD, CNT)
check("normalized_stats produces its four columns",
      all(k in n1 for k in ('regression_coeff_semi_log',
                            'regression_coeff_log_log',
                            'regression_intercept_semi_log',
                            'regression_intercept_log_log')))
# Padding the same profile with extra interior zeros must not move the fit,
# because those radii are removed before anything is fitted.
rad_pad = np.array([1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])
cnt_pad = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0, 2.0, 0.0, 0.0])
n2 = sp.normalized_stats(rad_pad, cnt_pad)
same = all(abs(n1[k] - n2[k]) < 1e-12 for k in n1
           if isinstance(n1.get(k), float) and isinstance(n2.get(k), float))
check("extra interior zeros do not move the regressions", same)

print("\n6. the circle centre survives SNT's calibrated round trip")
# The Fiji script hands SNT a CALIBRATED centre, cx * pixelSize, and SNT
# converts it back with `xc = (int) center.rawX(cal)` -- a division by the
# same pixel size and a CAST, which truncates. In IEEE 754 that does not
# always return the integer it started from, so the circles end up one
# pixel to the left of the centroid on some cells, in one axis, depending
# only on how the arithmetic falls.
P = 0.104
check("204 is lost to 203 by the round trip",
      int(204 * P / P) == 203, str(int(204 * P / P)))
check("260 survives as 260", int(260 * P / P) == 260)
check("1329 is lost to 1328", int(1329 * P / P) == 1328)

# A soma whose centroid lands on a pixel the round trip loses.
soma = np.zeros((520, 420), bool)
soma[256:264, 200:208] = True          # centroid x 203.5, y 259.5
centre, start, area = sp.soma_centre_and_start(soma, P)
check("the centre is the round-tripped centroid, not the centroid",
      centre == (203, 260), str(centre))
check("the start radius is unaffected by any of it",
      abs(start - math.sqrt(area / math.pi)) < 1e-12)

print("\n7. halves round away from zero, as Java and Jython do")
# getSomaCentroid does int(round(stats.xCenterOfMass)), and ImageJ's centre
# of mass is the mean index plus half a pixel -- so whenever a soma's mean
# index is a whole number the argument is exactly k + 0.5. Jython rounds
# every one of those up; Python 3 rounds the EVEN ones down. Same class of
# fault as the round trip above, same columns affected.
check("202.5 goes up, not down", sp._java_round(202.5) == 203,
      str(sp._java_round(202.5)))
check("204.5 goes up, not down", sp._java_round(204.5) == 205,
      str(sp._java_round(204.5)))
check("python 3 would have given 202 and 204",
      round(202.5) == 202 and round(204.5) == 204)
check("ordinary values are unaffected",
      sp._java_round(203.624) == 204 and sp._java_round(259.612) == 260)

# A soma whose x mean is an even whole number: the case Python 3 gets wrong.
soma = np.zeros((40, 40), bool)
soma[10:13, 9:12] = True               # x mean 10.0, y mean 11.0
centre, _st, _ar = sp.soma_centre_and_start(soma, P)
check("centroid of an even-mean soma rounds Jython's way",
      centre == (11, 12), str(centre))

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
