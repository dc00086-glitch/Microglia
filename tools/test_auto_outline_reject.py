#!/usr/bin/env python3
"""Automatic outlining deletes somas it could not outline as a cell body.

Two rules, both about the outline rather than the model's opinion of it: an
outline under 20 um2 is not a soma, and one touching the frame belongs to a
cell that is partly outside it, whose area and branches are wrong in a way
nothing downstream can detect.

Deleting is the easy half. The hard half is that queue positions, the
held-candidate map, the failed list and the review list are ALL keyed by
position, and removing a soma from the middle of an image shifts every soma
above it. Get that wrong and the review screen opens the wrong cell, or a
held outline is attached to its neighbour.

    python3 tools/test_auto_outline_reject.py
"""

import importlib.util
import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

spec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
app = importlib.util.module_from_spec(spec)
sys.modules["mmps_app"] = app
spec.loader.exec_module(app)

from PyQt5.QtWidgets import QApplication, QWidget                # noqa: E402

_qapp = QApplication.instance() or QApplication([])

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


PX = 0.104


def square(cy, cx, side_um, px=PX):
    """A square outline of a known area, as (row, col) points."""
    h = (side_um / px) / 2.0
    return [(cy - h, cx - h), (cy - h, cx + h),
            (cy + h, cx + h), (cy + h, cx - h)]


print("\n1. the area is the area")
a = app._outline_area_um2(square(200, 200, 10.0), PX)
check("a 10 um square measures 100 um2", abs(a - 100.0) < 0.5, "%.3f" % a)
a5 = app._outline_area_um2(square(200, 200, 5.0), PX)
check("a 5 um square measures 25 um2", abs(a5 - 25.0) < 0.3, "%.3f" % a5)
check("direction does not matter",
      abs(app._outline_area_um2(list(reversed(square(200, 200, 10.0))), PX)
          - 100.0) < 0.5)
for bad in (None, [], [(1, 1)], [(1, 1), (2, 2)]):
    check("too few points measure nothing (%r)" % (bad,),
          app._outline_area_um2(bad, PX) == 0.0)

print("\n2. the border test looks at the frame it was given")
shape = (400, 400)
check("a central outline does not touch",
      not app._outline_touches_border(square(200, 200, 10.0), shape))
check("one at the top edge touches",
      app._outline_touches_border([(0, 100), (0, 120), (20, 120)], shape))
check("one at the right edge touches",
      app._outline_touches_border([(100, 399), (120, 399), (120, 380)],
                                  shape))
check("one just inside does not",
      not app._outline_touches_border([(5, 100), (5, 120), (25, 120)],
                                      shape))
check("no shape means no verdict",
      not app._outline_touches_border(square(1, 1, 1.0), None))


CLS = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, '_drop_bad_auto_outlines'):
        CLS = o
        break
check("the rejection is a method on the window", CLS is not None)


class Win(QWidget):
    _drop_bad_auto_outlines = CLS._drop_bad_auto_outlines
    _requeue_after_drops = CLS._requeue_after_drops
    _remove_soma = CLS._remove_soma
    _drop_ml_confidence_at = CLS._drop_ml_confidence_at

    def __init__(self, n=4):
        QWidget.__init__(self)
        self.images = {'a.tif': {
            'somas': [(100 * (i + 1), 100) for i in range(n)],
            'soma_ids': ['soma_%d' % i for i in range(n)],
            'soma_groups': [''] * n,
            'soma_outlines': [],
            'status': 'somas_picked',
            'selected': True,
        }}
        self.outlining_queue = [('a.tif', i) for i in range(n)]
        self.auto_outlined_points = {}
        self.failed_auto_outlines = []
        self.ml_confidence = {('a.tif', i): 0.5 + 0.1 * i for i in range(n)}
        self.logs = []

    def _get_pixel_size(self, name=None):
        return PX

    def _update_file_list_item(self, name):
        pass

    def log(self, m):
        self.logs.append(str(m))


print("\n3. a small outline and an edge outline are both deleted")
w = Win(4)
# soma 0 fine, soma 1 too small, soma 2 on the border, soma 3 fine
# soma 2's outline is BIG and on the edge, so the border rule is the only
# one it breaks. A small outline on the edge breaks both, and section 3b
# pins which reason gets reported then.
produced = {'a.tif': [
    (0, 0, square(100, 100, 10.0), True),
    (1, 1, square(200, 100, 4.0), True),
    (2, 2, square(0, 300, 20.0), False),
    (3, 3, square(300, 100, 12.0), False),
]}
n = w._drop_bad_auto_outlines(produced, {'a.tif': (400, 400)}, {}, PX)
check("two were rejected", n == 2, str(n))
why = {r['soma_id']: r['reason'] for r in w.auto_outline_rejected}
check("the small one names its area",
      'soma_1' in why and '\u00b5m' in why['soma_1'], str(why))
check("the edge one names the border",
      'soma_2' in why and 'border' in why['soma_2'], str(why))
check("the good ones are untouched",
      'soma_0' not in why and 'soma_3' not in why, str(why))

print("\n3b. small AND on the edge is reported as the edge")
# A cell cut off by the frame is usually small because it is cut off, so
# naming the area would name the symptom and hide the cause.
wb = Win(1)
wb._drop_bad_auto_outlines(
    {'a.tif': [(0, 0, [(0, 300), (0, 320), (20, 320)], False)]},
    {'a.tif': (400, 400)}, {}, PX)
check("one rejection", len(wb.auto_outline_rejected) == 1)
check("the border is the reason given",
      'border' in wb.auto_outline_rejected[0]['reason'],
      wb.auto_outline_rejected[0]['reason'])
check("its area is still recorded",
      wb.auto_outline_rejected[0]['area_um2'] < 5.0,
      str(wb.auto_outline_rejected[0]['area_um2']))

print("\n4. the separated outline is what gets judged")
w2 = Win(2)
# Passes on the model's own shape, fails on the one overlap resolution kept.
prod = {'a.tif': [(0, 0, square(100, 100, 10.0), True),
                  (1, 1, square(200, 100, 10.0), True)]}
moved = {1: square(200, 100, 3.0)}
n2 = w2._drop_bad_auto_outlines(prod, {'a.tif': (400, 400)}, moved, PX)
check("the shrunken one is caught", n2 == 1, str(n2))
check("and it is the one that was moved",
      w2.auto_outline_rejected[0]['soma_idx'] == 1,
      str(w2.auto_outline_rejected[0]))

print("\n5. everything keyed by position moves with the deletion")
w3 = Win(5)
# Hold candidates for 1, 3, 4; fail 0; review 3 and 4.
w3.auto_outlined_points = {1: 'p1', 3: 'p3', 4: 'p4'}
w3.failed_auto_outlines = [0]
needs = [(3, 0.6), (4, 0.7)]
w3.auto_outline_rejected = [
    {'image': 'a.tif', 'soma_idx': 1, 'soma_id': 'soma_1',
     'reason': 'outline only 4.0 \u00b5m\u00b2', 'area_um2': 4.0,
     'was_accepted': False, 'queue_idx': 1},
    {'image': 'a.tif', 'soma_idx': 2, 'soma_id': 'soma_2',
     'reason': 'outline touches the image border', 'area_um2': 50.0,
     'was_accepted': True, 'queue_idx': 2},
]
out = w3._requeue_after_drops(needs)
d = w3.images['a.tif']
check("two somas are gone", len(d['somas']) == 3, str(len(d['somas'])))
check("the right ones went",
      d['soma_ids'] == ['soma_0', 'soma_3', 'soma_4'], str(d['soma_ids']))
check("the queue is rebuilt to match",
      w3.outlining_queue == [('a.tif', 0), ('a.tif', 1), ('a.tif', 2)],
      str(w3.outlining_queue))
check("soma_3 and soma_4 are now queue 1 and 2",
      out == [(1, 0.6), (2, 0.7)], str(out))
check("their held outlines followed them",
      w3.auto_outlined_points == {1: 'p3', 2: 'p4'},
      str(w3.auto_outlined_points))
check("the deleted soma's held outline is gone",
      'p1' not in w3.auto_outlined_points.values(),
      str(w3.auto_outlined_points))
check("the failed one is still queue 0",
      w3.failed_auto_outlines == [0], str(w3.failed_auto_outlines))
check("confidences renumbered too",
      sorted(w3.ml_confidence) == [('a.tif', 0), ('a.tif', 1),
                                   ('a.tif', 2)],
      str(sorted(w3.ml_confidence)))

print("\n6. nothing rejected changes nothing")
w4 = Win(3)
w4.auto_outline_rejected = []
same = w4._requeue_after_drops([(1, 0.5)])
check("the review list is handed straight back", same == [(1, 0.5)],
      str(same))
check("the somas are untouched", len(w4.images['a.tif']['somas']) == 3)

print("\n7. the report adds up")
RP = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, '_pipeline_report_rows'):
        RP = o
        break


class Rep(QWidget):
    _pipeline_report_rows = RP._pipeline_report_rows


tally = dict(images=4, marked=30, dropped_small=5, dropped_border=3,
             outlined=28, accepted=20, held_outline=5, failed_outline=2,
             masks=60, approved=40, held_mask=10, rejected_mask=10,
             conf_sum=17.0, conf_n=20, outline_conf=0.84, elapsed=3725)
rows = Rep()._pipeline_report_rows(tally)
flat = {(a, b): c for a, b, c in rows}
check("marks are reported", flat.get(('Finding cells',
                                     'somas marked automatically')) == 30)
check("the two deletion reasons are separate rows",
      any('under' in b for _a, b, _c in rows) and
      any('border' in b for _a, b, _c in rows), '')
check("deletions are totalled",
      flat.get(('Total', 'somas marked then deleted')) == 8, str(flat))
check("the kept share is right",
      abs(flat.get(('Total', 'share of marks kept')) - 0.733) < 0.002,
      str(flat.get(('Total', 'share of marks kept'))))
check("mean confidence of accepted cells",
      flat.get(('Sizing cells',
                'mean confidence of accepted cells')) == 0.85, str(flat))
check("mean outline confidence",
      flat.get(('Outlining', 'mean outline confidence')) == 0.84)
check("run time is readable",
      flat.get(('Total', 'run time')) == '1:02:05',
      str(flat.get(('Total', 'run time'))))
check("every row has three fields", all(len(r) == 3 for r in rows))
empty = Rep()._pipeline_report_rows({})
check("an empty run still reports", len(empty) >= 10, str(len(empty)))
# "accepted on confidence" is a count and is always reported; what must not
# appear is an AVERAGE of confidences that were never recorded.
check("and claims no average it does not have",
      not any(b.startswith('mean ') for _a, b, _c in empty),
      str([b for _a, b, _c in empty if b.startswith('mean ')]))

print("\n8. the one window shows a row per step")
PW = app.PipelineProgress
win = PW(['One', 'Two'], None)
check("a row per step", len(win._rows) == 2, str(len(win._rows)))
check("nothing is cancelled to start", win.was_canceled() is False)
win.begin('One', 10)
win.advance('One', 5)
_n, bar, note = win._rows['One']
check("the bar tracks the step", bar.value() == 5, str(bar.value()))
check("it says how long is left", 'left' in note.text() or
      'elapsed' in note.text() or note.text() != '', note.text())
win.finish('One', '5 marked')
check("a finished step is full", bar.value() == bar.maximum())
check("and carries its summary", '5 marked' in note.text(), note.text())
# A bar whose unit IS the percentage should say so: "45 / 100" reads as a
# count of something and invites "45 of what".
win.begin('Two', 100, percent=True)
check("a percentage bar shows the percent sign",
      win._rows['Two'][1].format() == "%p%", win._rows['Two'][1].format())
win.begin('Two', 7)
check("a counting bar still counts",
      win._rows['Two'][1].format() == "%v / %m", win._rows['Two'][1].format())
win.notice("something to do later", waiting=True)
check("the notice is shown", "something to do later" in win._notice.text())
check("and marked when it waits on a person",
      "\u26a0" in win._notice.text(), win._notice.text())
win.notice("nothing to do")
check("a plain notice carries no mark",
      "\u26a0" not in win._notice.text(), win._notice.text())
win.notice("")
check("an empty notice clears it", win._notice.text() == "")
win.skip('Two', 'not needed')
check("a skipped step says so", 'not needed' in win._rows['Two'][1].format())
win._on_stop()
check("stop is seen", win.was_canceled() is True)
sh = win.shim('One')
sh.setMaximum(20)
check("the shim resizes the row it drives",
      win._rows['One'][1].maximum() == 20)
check("the shim reports the stop", sh.wasCanceled() is True)
win.close()

print("\n9. the run no longer asks to be acknowledged")
src = open(os.path.join(ROOT, "MMPSv2.12.py"), encoding='utf-8').read()
check("mask growing is quiet in a run",
      "if not getattr(self, '_pipeline_quiet', False):" in src)
check("the plan is answered up front",
      'def _pipeline_morph_plan(' in src and '_pipeline_want_detail' in src)
check("the detail question is on the finish dialog",
      'Include the detailed measurements' in src)
check("the window is released on error",
      src.count('self._finish_pipeline_window()') >= 3,
      "%d sites" % src.count('self._finish_pipeline_window()'))
check("the sizing pass accepts a supplied row",
      'def _run_ml_mask_qa(self, gate, apply_decisions=True, progress=None)'
      in src)

print()
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("all checks passed")
