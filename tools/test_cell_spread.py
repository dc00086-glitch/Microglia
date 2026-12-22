#!/usr/bin/env python3
"""Cell spread: what a mask does against the masks it TOUCHES.

Four numbers, because spread was four questions:

  spread_touching_cells    how many other cells this mask touches
  spread_shared_area_um2   how much of it is contested, and _fraction
  spread_reach_um          how far from the soma before it meets one
  spread_group_*           the cluster of touching cells, and its extent

This is NOT avg_centroid_distance, which measures one cell's own reach from
its own centroid and knows nothing about its neighbours. The generated
cluster script used to call that one "cell_spread", which is what made the
two look like one metric.

Built on real mask TIFFs written to a temporary folder, because the
measurement is about how masks sit against each other on a frame and a
mocked array would not exercise the bounding boxes or the dilation.

    python3 tools/test_cell_spread.py
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                               # noqa: E402

spec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
app = importlib.util.module_from_spec(spec)
sys.modules["mmps_app"] = app
spec.loader.exec_module(app)

from PyQt5.QtWidgets import QApplication                         # noqa: E402

_qapp = QApplication.instance() or QApplication([])

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


PX = 0.5          # um per pixel, both axes, so areas are 0.25 um2 a pixel
SHAPE = (120, 200)


class Bench:
    """The window, cut down to what the spread pass actually touches."""

    SPREAD_TOUCH_SLACK_PX = app.MicrogliaAnalysisGUI.SPREAD_TOUCH_SLACK_PX
    SPREAD_BLANK = app.MicrogliaAnalysisGUI.SPREAD_BLANK
    _spread_masks_for_image = app.MicrogliaAnalysisGUI._spread_masks_for_image
    _spread_pair = app.MicrogliaAnalysisGUI._spread_pair
    _compute_cell_spread = app.MicrogliaAnalysisGUI._compute_cell_spread
    _mask_array_from_tiff = app.MicrogliaAnalysisGUI._mask_array_from_tiff

    def __init__(self, masks_dir):
        self.masks_dir = masks_dir
        self.images = {'img.tif': {}}
        self.logged = []

    def log(self, m):
        self.logged.append(m)

    def _get_pixel_size_xy(self, _name):
        return (PX, PX)


def write_mask(masks_dir, soma_id, area, rows, cols):
    """One rectangular mask, as a full-frame TIFF the way MMPS writes them."""
    m = np.zeros(SHAPE, dtype=np.uint8)
    m[rows[0]:rows[1], cols[0]:cols[1]] = 255
    path = os.path.join(masks_dir,
                        app._mask_tif_name('img', soma_id, area))
    try:
        import tifffile
        tifffile.imwrite(path, m)
    except ImportError:
        from PIL import Image
        Image.fromarray(m).save(path)
    return path


def run(cells):
    """cells: {soma_id: (rowspan, colspan)} -> {soma_id: row}"""
    d = tempfile.mkdtemp()
    try:
        rows = []
        for sid, (rs, cs) in cells.items():
            write_mask(d, sid, 100, rs, cs)
            rows.append({'image_name': 'img', 'soma_id': sid,
                         'target_area_um2': 100})
        b = Bench(d)
        b._compute_cell_spread(rows)
        return {r['soma_id']: r for r in rows}, b
    finally:
        shutil.rmtree(d, ignore_errors=True)


print("\ntwo masks that overlap")
# 20x20 each, sharing a 20x10 block.
out, _ = run({'soma_10_10': ((10, 30), (10, 30)),
              'soma_10_25': ((10, 30), (20, 40))})
a = out['soma_10_10']
check("each one counts the other", a['spread_touching_cells'] == 1,
      repr(a['spread_touching_cells']))
check("the shared block is 200 px -> 50 um2",
      abs(a['spread_shared_area_um2'] - 200 * PX * PX) < 1e-6,
      repr(a['spread_shared_area_um2']))
check("which is half of a 400 px mask",
      abs(a['spread_shared_fraction'] - 0.5) < 1e-6,
      repr(a['spread_shared_fraction']))
check("both are in one group", a['spread_group_cells'] == 2)
check("and both carry the same group id",
      a['spread_group_id'] == out['soma_10_25']['spread_group_id'])

print("\ntwo masks that only touch, sharing no pixel")
# Columns 10-29 and 30-49: adjacent, never overlapping.
out, _ = run({'soma_10_10': ((10, 30), (10, 30)),
              'soma_10_40': ((10, 30), (30, 50))})
a = out['soma_10_10']
check("touching is still touching", a['spread_touching_cells'] == 1,
      repr(a['spread_touching_cells']))
check("with nothing contested", a['spread_shared_area_um2'] == 0,
      repr(a['spread_shared_area_um2']))
check("and a reach to where they meet", a['spread_reach_um'] != '',
      repr(a['spread_reach_um']))

print("\ntwo masks far apart")
out, _ = run({'soma_10_10': ((10, 30), (10, 30)),
              'soma_10_150': ((10, 30), (140, 160))})
a = out['soma_10_10']
check("touches nobody", a['spread_touching_cells'] == 0)
check("contests nothing", a['spread_shared_area_um2'] == 0)
check("reach is BLANK, not 0 -- there is no contact to reach",
      a['spread_reach_um'] == '', repr(a['spread_reach_um']))
check("it is its own group of one", a['spread_group_cells'] == 1)

print("\nreach is measured from the soma, not from the mask edge")
# Soma at row 20 col 10; the mask runs to col 30 where the neighbour starts.
# 20 columns at 0.5 um = 10 um.
out, _ = run({'soma_20_10': ((10, 30), (10, 30)),
              'soma_20_40': ((10, 30), (30, 50))})
a = out['soma_20_10']
check("about 10 um to the contact", abs(a['spread_reach_um'] - 10.0) <= 0.75,
      repr(a['spread_reach_um']))

print("\na chain of three joins one group")
out, _ = run({'soma_20_10': ((10, 30), (10, 30)),
              'soma_20_40': ((10, 30), (30, 50)),
              'soma_20_70': ((10, 30), (50, 70))})
check("the end cell touches only its neighbour",
      out['soma_20_10']['spread_touching_cells'] == 1)
check("the middle one touches both",
      out['soma_20_40']['spread_touching_cells'] == 2,
      repr(out['soma_20_40']['spread_touching_cells']))
check("all three are one group",
      {out[s]['spread_group_cells'] for s in out} == {3})
check("the group spans the three masks, not one",
      out['soma_20_10']['spread_group_span_um'] > 25,
      repr(out['soma_20_10']['spread_group_span_um']))

print("\ntwo separate pairs are two groups")
out, _ = run({'soma_20_10': ((10, 30), (10, 30)),
              'soma_20_40': ((10, 30), (30, 50)),
              'soma_90_10': ((80, 100), (10, 30)),
              'soma_90_40': ((80, 100), (30, 50))})
ids = {out[s]['spread_group_id'] for s in out}
check("two group ids", len(ids) == 2, repr(ids))
check("two cells in each", {out[s]['spread_group_cells'] for s in out} == {2})

print("\nevery rung of a cell carries the cell's numbers")
d = tempfile.mkdtemp()
try:
    write_mask(d, 'soma_20_10', 100, (10, 30), (10, 30))
    write_mask(d, 'soma_20_40', 100, (10, 30), (30, 50))
    rows = [{'image_name': 'img', 'soma_id': 'soma_20_10',
             'target_area_um2': 50},
            {'image_name': 'img', 'soma_id': 'soma_20_10',
             'target_area_um2': 100},
            {'image_name': 'img', 'soma_id': 'soma_20_40',
             'target_area_um2': 100}]
    Bench(d)._compute_cell_spread(rows)
    check("the smaller rung gets them too",
          rows[0]['spread_touching_cells'] == 1,
          repr(rows[0].get('spread_touching_cells')))
    check("and they match the largest rung's",
          rows[0]['spread_group_id'] == rows[1]['spread_group_id'])
finally:
    shutil.rmtree(d, ignore_errors=True)

print("\nno masks folder blanks the columns, it does not invent zeros")
b = Bench('/does/not/exist')
rows = [{'image_name': 'img', 'soma_id': 'soma_1_1', 'target_area_um2': 100}]
b._compute_cell_spread(rows)
check("every spread column is blank",
      all(rows[0][k] == '' for k in Bench.SPREAD_BLANK), repr(rows[0]))
check("'touches nobody' is not claimed",
      rows[0]['spread_touching_cells'] != 0)

print("\na missing mask file is skipped, not fatal")
d = tempfile.mkdtemp()
try:
    write_mask(d, 'soma_20_10', 100, (10, 30), (10, 30))
    rows = [{'image_name': 'img', 'soma_id': 'soma_20_10',
             'target_area_um2': 100},
            {'image_name': 'img', 'soma_id': 'soma_99_99',
             'target_area_um2': 100}]      # no file written
    Bench(d)._compute_cell_spread(rows)
    check("the mask that exists is measured",
          rows[0]['spread_touching_cells'] == 0,
          repr(rows[0].get('spread_touching_cells')))
    check("the one that does not is blank",
          rows[1]['spread_touching_cells'] == '',
          repr(rows[1].get('spread_touching_cells')))
finally:
    shutil.rmtree(d, ignore_errors=True)

print("\nan empty result list does not crash")
Bench('/tmp')._compute_cell_spread([])
check("returns quietly", True)

print("\n" + "=" * 62)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("OK")
