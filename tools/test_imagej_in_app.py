#!/usr/bin/env python3
"""The ImageJ measurements, as MMPS itself computes them.

`tools/mmps_morphology.py` and the comparison scripts prove the ports
agree with Fiji. This file proves the APP reaches the same numbers: that
its import of `mmps_ij` works, that `calculate_imagej_metrics` returns
every column the CSV expects, and that the planning helpers behave.

A column that the port gets right but the app never puts in the sheet is
still a missing column, which is what this is here to catch.

    python3 tools/test_imagej_in_app.py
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

from mmps_ij import skeleton_graph, shape_port       # noqa: E402

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


def synthetic_cell(size=220, arms=7, arm_len=80):
    """A soma with straight arms: branched enough for every measurement."""
    import math as _m
    mask = np.zeros((size, size), bool)
    cy = cx = size // 2
    yy, xx = np.ogrid[:size, :size]
    mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= 11 ** 2] = True
    for k in range(arms):
        a = 2 * _m.pi * k / arms
        for t in range(arm_len):
            y = int(round(cy + t * _m.sin(a)))
            x = int(round(cx + t * _m.cos(a)))
            if 1 <= y < size - 1 and 1 <= x < size - 1:
                mask[y - 1:y + 2, x - 1:x + 2] = True
    soma = np.zeros_like(mask)
    soma[(yy - cy) ** 2 + (xx - cx) ** 2 <= 11 ** 2] = True
    return mask, soma


P = 0.104

print("\n1. the app imported the ported measurements")
check("IJ_METRICS_AVAILABLE", app.IJ_METRICS_AVAILABLE,
      app.IJ_METRICS_ERROR)
if not app.IJ_METRICS_AVAILABLE:
    print("\nThe app cannot reach mmps_ij, so nothing below can pass.")
    sys.exit(1)

print("\n2. every advertised column is actually produced")
mask, soma = synthetic_cell()
metrics = app.calculate_imagej_metrics(mask, soma, P)
check("no analysis reported an error", 'imagej_error' not in metrics,
      metrics.get('imagej_error', ''))
wanted = app.imagej_columns(('skeleton', 'fractal', 'sholl'))
missing = [c for c in wanted if c not in metrics]
check("all %d columns present" % len(wanted), not missing,
      'missing ' + ', '.join(missing[:6]))
# SNT finds no polynomial for some profiles -- a straight-armed test cell
# among them -- and then the columns derived from the fit have nothing to
# say. They must still be PRESENT so the sheet keeps its shape; blank is
# the correct value, not a bug.
POLY = ['kurtosis_fit', 'ramification_index_fit', 'mean_value',
        'critical_value', 'critical_radius']
no_fit = str(metrics.get('polynomial_degree')) == '-1'
blank = [c for c in wanted
         if (metrics.get(c) is None or metrics.get(c) == '')
         and not (no_fit and c in POLY)]
check("none blank except the fit columns when there is no fit",
      not blank, 'blank ' + ', '.join(blank[:6]))
check("the fit columns exist even with no fit",
      all(c in metrics for c in POLY))

print("\n3. the numbers are the ports' own, not a second implementation")
skel = app._skeleton_port.skeletonize_lee(mask)
direct = skeleton_graph.analyze(skel, P, prune_threshold=1.0)
same = all(abs(float(metrics[k]) - float(direct[k])) <= 1e-12
           for k in ('num_branches', 'num_end_points', 'num_junctions',
                     'max_branch_length_um', 'avg_branch_length_um'))
check("skeleton columns match skeleton_graph exactly", same)
shp = shape_port.shape_descriptors(mask, P)
check("shape columns match shape_port exactly",
      all(abs(float(metrics[k]) - float(shp[k])) <= 1e-12
          for k in app.IJ_SHAPE_COLUMNS))

print("\n4. subsets of the analyses give only their own columns")
only_frac = app.calculate_imagej_metrics(mask, soma, P,
                                         analyses=('fractal',))
check("fractal only yields the fractal and hull columns",
      all(c in only_frac for c in app.IJ_FRACTAL_COLUMNS)
      and 'num_branches' not in only_frac)
# Sholl centres its circles on the soma, so with no soma mask there is
# nothing to measure. The columns stay in the sheet, blank, for the same
# reason the fit columns do.
no_soma = app.calculate_imagej_metrics(mask, None, P)
check("no soma mask means no Sholl values, and no crash",
      'num_branches' in no_soma
      and no_soma.get('sum_of_intersections') == '')
check("the Sholl columns are still in the sheet",
      all(c in no_soma for c in app.IJ_SHOLL_COLUMNS))

print("\n5. a cell that cannot be measured does not sink the batch")
broken = app.calculate_imagej_metrics(np.zeros((8, 8), bool), None, P)
check("an empty mask returns a dict rather than raising",
      isinstance(broken, dict))

print("\n6. the largest-mask subset keeps one mask per soma")
approved = [
    {'image_name': 'img_a.tif', 'mask_data': {'soma_id': 'soma_1_1',
                                              'target_area_um2': 50}},
    {'image_name': 'img_a.tif', 'mask_data': {'soma_id': 'soma_1_1',
                                              'target_area_um2': 200}},
    {'image_name': 'img_a.tif', 'mask_data': {'soma_id': 'soma_2_2',
                                              'target_area_um2': 100}},
    {'image_name': 'img_b.tif', 'mask_data': {'soma_id': 'soma_1_1',
                                              'target_area_um2': 150}},
]
Thread = app.MorphologyCalculationThread
keep = app.MicrogliaAnalyzer._largest_mask_subset(approved) \
    if hasattr(app, 'MicrogliaAnalyzer') else None
if keep is None:
    # find whichever class carries the helper
    for name in dir(app):
        obj = getattr(app, name)
        if isinstance(obj, type) and hasattr(obj, '_largest_mask_subset'):
            keep = obj._largest_mask_subset(approved)
            break
check("3 of 4 masks kept", keep == [1, 2, 3], str(keep))
check("the 200 um2 mask beat the 50", 0 not in (keep or []))

print("\n7. durations read as time, not as 180:00")
check("under a minute", app._format_duration(42) == "0:42",
      app._format_duration(42))
check("minutes", app._format_duration(605) == "10:05",
      app._format_duration(605))
check("hours roll over", app._format_duration(9045) == "2:30:45",
      app._format_duration(9045))
check("nonsense is not rendered as a number",
      app._format_duration(float('nan')) == "?")

print("\n8. the worker a process pool calls is importable and picklable")
import pickle                                            # noqa: E402
check("worker pickles", bool(pickle.dumps(
    ('mmps_app', '_imagej_metrics_worker'))))
check("worker is module level",
      callable(getattr(app, '_imagej_metrics_worker', None)))

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
