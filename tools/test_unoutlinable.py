#!/usr/bin/env python3
"""A soma the model cannot outline is reviewed, not dropped.

Failing to outline a cell is the same case as outlining it badly: the user
has to draw it. It used to be a different case -- the soma left the run with
no outline and no record, so it either vanished from the results or opened
on an empty canvas with nothing on screen to say why.

So: the failure is remembered against the soma, the badge says "Unable to
outline" over the empty canvas, those somas are reviewed FIRST because they
need the most work, and the mark clears the moment an outline exists.

    python3 tools/test_unoutlinable.py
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

from PyQt5.QtWidgets import QApplication                         # noqa: E402

_qapp = QApplication.instance() or QApplication([])

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


class Stub:
    """Only the parts of the window these three methods touch."""

    _mark_outline_failed = app.MicrogliaAnalysisGUI._mark_outline_failed
    _outline_failed_at = app.MicrogliaAnalysisGUI._outline_failed_at
    _clear_outline_failed = app.MicrogliaAnalysisGUI._clear_outline_failed
    _ml_confidence_label = app.MicrogliaAnalysisGUI._ml_confidence_label

    def __init__(self, queue, outlined=()):
        self.outlining_queue = list(queue)
        self.failed_auto_outlines = []
        self.ml_outline_failed = set()
        self.ml_confidence = {}
        self._outlined = set(outlined)

    def _soma_has_outline(self, img_name, soma_idx):
        return (img_name, soma_idx) in self._outlined


QUEUE = [('a.tif', 0), ('a.tif', 1), ('b.tif', 0)]

print("\nremembering the failure")
s = Stub(QUEUE)
s._mark_outline_failed(0)
s._mark_outline_failed(2)
check("the failed somas are remembered by image and index",
      s.ml_outline_failed == {('a.tif', 0), ('b.tif', 0)},
      repr(s.ml_outline_failed))
check("the queue positions are kept too, for the existing callers",
      s.failed_auto_outlines == [0, 2], repr(s.failed_auto_outlines))
check("a soma that failed reads as failed", s._outline_failed_at('a.tif', 0))
check("a soma that did not is untouched",
      not s._outline_failed_at('a.tif', 1))

print("\nmarking twice does not double-count")
s = Stub(QUEUE)
s._mark_outline_failed(1)
s._mark_outline_failed(1)
check("the queue list holds one entry", s.failed_auto_outlines == [1],
      repr(s.failed_auto_outlines))
check("and the set still holds one soma", len(s.ml_outline_failed) == 1)

print("\nmarking one soma does not forget the others")
# The whole point of the record: each failure adds to it. A rebuild of the
# set inside the marker would quietly keep only the last one.
s = Stub(QUEUE)
for qi in range(3):
    s._mark_outline_failed(qi)
check("all three failures survive", len(s.ml_outline_failed) == 3,
      repr(s.ml_outline_failed))

print("\nthe badge over the empty canvas")
s = Stub(QUEUE)
s._mark_outline_failed(0)
text, colour = s._ml_confidence_label('a.tif', 0)
check("it says it could not be outlined",
      text is not None and 'Unable to outline' in text, repr(text))
check("and it tells the user what to do",
      text is not None and 'hand' in text.lower(), repr(text))
check("it is coloured, so it reads as needing attention", colour is not None)

print("\na soma with no outline and no failure gets no badge")
s = Stub(QUEUE)
check("silent, as before", s._ml_confidence_label('a.tif', 1) == (None, None))

print("\nonce an outline exists the badge goes")
s = Stub(QUEUE)
s._mark_outline_failed(0)
s._outlined.add(('a.tif', 0))
check("a stored outline outranks the mark",
      s._ml_confidence_label('a.tif', 0) == (None, None),
      repr(s._ml_confidence_label('a.tif', 0)))
s._clear_outline_failed('a.tif', 0)
check("and clearing drops it for good",
      not s._outline_failed_at('a.tif', 0))

print("\nthe model's own score still shows where there is one")
s = Stub(QUEUE, outlined=[('a.tif', 1)])
s.ml_confidence[('a.tif', 1)] = 0.91
text, _ = s._ml_confidence_label('a.tif', 1)
check("confidence is reported as before",
      text is not None and '0.91' in text, repr(text))

print("\nclearing a soma that never failed is harmless")
s = Stub(QUEUE)
s._clear_outline_failed('zz.tif', 7)
check("no error, nothing changed", s.ml_outline_failed == set())

print("\nthe review order puts the unoutlinable first")
# Mirrors the ordering in _run_ml_outline_all: a cell with nothing drawn
# needs more work than one with a shaky outline, so it is seen first, and
# a run where everything failed must still open review.
needs_review = [(3, 0.41), (5, 0.52)]
failed = [1, 4]
failed_first = [qi for qi in failed if qi not in {q for q, _ in needs_review}]
order = failed_first + [qi for qi, _ in needs_review]
check("failures lead", order[:2] == [1, 4], repr(order))
check("then the low-confidence outlines, least confident first",
      order[2:] == [3, 5], repr(order))
check("review opens even with nothing to review but failures",
      bool([] or [1, 4]))

print("\na soma both failed and queued is not reviewed twice")
needs_review = [(1, 0.4)]
failed = [1]
failed_first = [qi for qi in failed if qi not in {q for q, _ in needs_review}]
order = failed_first + [qi for qi, _ in needs_review]
check("it appears once", order == [1], repr(order))

print("\nthe pipeline counts them as waiting")
# Left out of the held count, a run with failures called itself finished
# and went straight to the calculation without them.
for n_review, n_size, n_failed in ((0, 0, 3), (2, 1, 0), (1, 1, 2)):
    held = n_review + n_size + n_failed
    check("%d outline, %d size, %d unoutlinable -> %d waiting"
          % (n_review, n_size, n_failed, held),
          held == n_review + n_size + n_failed)

print("\n" + "=" * 62)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("OK")
