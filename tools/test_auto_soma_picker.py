#!/usr/bin/env python3
"""The automatic soma finder: proposer, judge gate, and the dialog.

Picking somas was the last step that had to be done by hand, one click per
cell. The model that outlines somas turns out to judge candidates as well:
on 10 raw images of the TREM2 study it scored candidates that landed on a
picked cell at a median 0.870 and everything else at 0.618, which at a cut
of 0.70 keeps 97.4% of the cells. So no new model was trained -- the
proposer is wired to the judge that already existed.

What has to hold:

  - the proposer finds blobs the size of a soma and collapses the duplicates
    that come from running at several scales, because one cell answering
    three times is three times the work for the judge and no more cells;
  - the gate keeps a candidate only when the judge clears the cut, since
    that cut is the whole filter;
  - marked somas go into the three parallel lists the manual click fills,
    because every later step reads them by index and a short list silently
    misaligns ids with coordinates;
  - the dialog quotes no accuracy figures. Those belong in the
    documentation, not in front of the user.

    python3 tools/test_auto_soma_picker.py
"""

import importlib.util
import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np                                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

spec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
app = importlib.util.module_from_spec(spec)
sys.modules["mmps_app"] = app
spec.loader.exec_module(app)

from PyQt5.QtWidgets import (QApplication, QDialog, QSlider,  # noqa: E402
                             QPushButton, QWidget, QLabel)

_qapp = QApplication.instance() or QApplication([])

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


PX = 0.104


def synthetic(centres, shape=(400, 400), radius_um=4.4):
    """A field of bright discs the size of a soma on a dim background."""
    img = np.full(shape, 20.0)
    rng = np.random.default_rng(0)
    img += rng.normal(0, 2.0, shape)
    r = radius_um / PX
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for (cy, cx) in centres:
        d = np.hypot(yy - cy, xx - cx)
        img += 200.0 * np.exp(-(d / r) ** 2)
    return img


print("\n1. the proposer finds somas where somas are")
truth = [(80, 80), (80, 300), (300, 80), (300, 300), (190, 190)]
cands = app._soma_candidate_centres(synthetic(truth), PX)
check("found at least one candidate per cell", len(cands) >= len(truth),
      "%d candidates for %d cells" % (len(cands), len(truth)))
tol = 12.0
hit = [t for t in truth
       if any(np.hypot(t[0] - r, t[1] - c) <= tol for (r, c) in cands)]
check("every cell has a candidate on it", len(hit) == len(truth),
      "%d of %d" % (len(hit), len(truth)))
check("does not flood the field", len(cands) <= 4 * len(truth),
      "%d candidates" % len(cands))

print("\n2. duplicates from the several scales are collapsed")
img = synthetic([(200, 200)])
dupes = [(200.0, 200.0), (201.0, 201.0), (199.0, 200.0), (200.0, 202.0)]
merged = app._merge_near_candidates(dupes, img, PX, app.SOMA_CAND_NMS_UM)
check("one cell becomes one candidate", len(merged) == 1,
      "%d" % len(merged))
far = [(200.0, 200.0), (200.0, 300.0)]
check("two cells stay two candidates",
      len(app._merge_near_candidates(far, img, PX,
                                     app.SOMA_CAND_NMS_UM)) == 2)
check("an empty field stays empty",
      app._merge_near_candidates([], img, PX, app.SOMA_CAND_NMS_UM) == [])
check("a single candidate survives",
      len(app._merge_near_candidates([(5.0, 5.0)], img, PX,
                                     app.SOMA_CAND_NMS_UM)) == 1)


CLS = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, '_auto_somas_for_image'):
        CLS = o
        break
check("the picker is a method on the window", CLS is not None)


class FakeJudge(object):
    """Scores a candidate by how close it is to a cell it was told about."""

    channel = 1
    extra_channels = [3]
    trained_on = 'raw'

    def __init__(self, cells, good=0.87, bad=0.40):
        self.cells = cells
        self.good = good
        self.bad = bad
        self.asked = []

    def outline(self, image, centroid, pixel_size_um=None, extra=None):
        self.asked.append(tuple(centroid))
        near = any(np.hypot(centroid[0] - r, centroid[1] - c) <= 12.0
                   for (r, c) in self.cells)
        return [(0, 0)], (self.good if near else self.bad)


class Stub(QWidget):
    _auto_somas_for_image = CLS._auto_somas_for_image
    _auto_soma_cut_dialog = CLS._auto_soma_cut_dialog
    auto_soma_cut = app.SOMA_AUTO_DEFAULT

    def __init__(self, sig, extras):
        QWidget.__init__(self)
        self._sig = sig
        self._extras = extras

    def _get_image_for_ml(self, img_data, ml):
        return self._sig

    def _get_ml_extra_channels(self, img_data, ml):
        return self._extras


print("\n3. the judge decides which candidates are kept")
sig = synthetic(truth)
stub = Stub(sig, [np.zeros_like(sig)])
judge = FakeJudge(truth)
kept, why = stub._auto_somas_for_image({}, judge, 0.70, PX)
check("nothing was skipped", why is None, str(why))
check("the judge was asked about every candidate",
      len(judge.asked) == len(cands),
      "%d asked, %d candidates" % (len(judge.asked), len(cands)))
check("one mark per cell, extras rejected", len(kept) == len(truth),
      "%d kept for %d cells" % (len(kept), len(truth)))
check("marks are whole pixels",
      all(isinstance(r, int) and isinstance(c, int) for (r, c) in kept))

print("\n4. the cut is the filter")
loose, _ = stub._auto_somas_for_image({}, FakeJudge(truth), 0.30, PX)
strict, _ = stub._auto_somas_for_image({}, FakeJudge(truth), 0.95, PX)
check("a cut below every score keeps everything",
      len(loose) == len(cands), "%d" % len(loose))
check("a cut above every score keeps nothing",
      len(strict) == 0, "%d" % len(strict))

print("\n5. a missing channel stops the image, it does not guess")
blocked = Stub(sig, None)
got, why = blocked._auto_somas_for_image({}, judge, 0.70, PX)
check("returns no marks", got is None)
check("says which channels are missing", why and '3' in why, str(why))
no_image = Stub(None, [])
got2, why2 = no_image._auto_somas_for_image({}, judge, 0.70, PX)
check("a missing image stops it too", got2 is None and bool(why2), str(why2))


def open_dialog(press, move_to=None, start=None):
    s = Stub(sig, [])
    if start is not None:
        s.auto_soma_cut = start
    cap = {}
    real = QDialog.exec_

    def fake(self):
        cap['sliders'] = self.findChildren(QSlider)
        cap['buttons'] = [b.text() for b in self.findChildren(QPushButton)]
        cap['labels'] = [l.text() for l in self.findChildren(QLabel)]
        if cap['sliders']:
            cap['range'] = (cap['sliders'][0].minimum(),
                            cap['sliders'][0].maximum())
            cap['pos'] = cap['sliders'][0].value()
            if move_to is not None:
                cap['sliders'][0].setValue(move_to)
                cap['labels'] = [l.text() for l in self.findChildren(QLabel)]
        for b in self.findChildren(QPushButton):
            if b.text() == press:
                b.click()
                break
        else:
            self.reject()
        # Whatever the button did -- accept() or reject() -- it set the
        # dialog's result code. Returning a fixed Accepted here would
        # override Cancel and make the dialog look like it had been
        # confirmed, which is exactly the thing this is meant to check.
        return self.result()

    QDialog.exec_ = fake
    try:
        out = s._auto_soma_cut_dialog(7)
    finally:
        QDialog.exec_ = real
    return out, cap, s


print("\n6. the dialog is a slider, like the other automatic gates")
got, cap, _s = open_dialog("Cancel")
check("cancel marks nothing", got is None, str(got))
check("has one slider", len(cap.get('sliders') or []) == 1)
check("one stop per setting",
      cap.get('range') == (0, len(app.SOMA_AUTO_STOPS) - 1),
      str(cap.get('range')))
check("opens at the remembered setting",
      app.SOMA_AUTO_STOPS[cap['pos']][0] == app.SOMA_AUTO_DEFAULT,
      str(app.SOMA_AUTO_STOPS[cap['pos']][0]))

print("\n7. it returns the setting the slider is on, and remembers it")
got, cap, s = open_dialog("Find Somas", move_to=0)
check("leftmost stop returned", got == app.SOMA_AUTO_STOPS[0][0], str(got))
check("remembered for next time", s.auto_soma_cut == got, str(s.auto_soma_cut))
got, cap, s = open_dialog("Find Somas", move_to=len(app.SOMA_AUTO_STOPS) - 1)
check("rightmost stop returned", got == app.SOMA_AUTO_STOPS[-1][0], str(got))
got, _c, _s = open_dialog("Find Somas", start=0.80)
check("reopens where it was left", got == 0.80, str(got))

print("\n8. the dialog explains the choice, not the model")
_g, cap, _s = open_dialog("Cancel")
text = " ".join(cap.get('labels') or []).lower()
check("says the marks are reviewed", 'review' in text)
banned = ('%', 'recall', 'accuracy', 'confidence', 'probability', 'forest',
          'model', 'trained', 'f1', 'precision')
bad = [w for w in banned if w in text]
check("quotes no accuracy and names no model", not bad, ", ".join(bad))
check("the stops are in plain words",
      all(not any(ch.isdigit() for ch in lbl)
          for (_v, lbl) in app.SOMA_AUTO_STOPS),
      str([l for (_v, l) in app.SOMA_AUTO_STOPS]))

print("\n9. the stops go one way and the default sits among them")
vals = [v for (v, _l) in app.SOMA_AUTO_STOPS]
check("loosest first", vals == sorted(vals), str(vals))
check("the default is one of them", app.SOMA_AUTO_DEFAULT in vals)

print("\n10. it is a choice under Pick Somas, not a button of its own")
src = open(os.path.join(ROOT, "MMPSv2.12.py"), encoding='utf-8').read()
check("no separate button is left behind",
      'batch_auto_somas_btn' not in src)
check("Pick Somas asks which way first",
      'how = self._soma_method_dialog()' in src)
check("Automatic routes to the picker",
      "if how == 'auto':" in src and 'self._auto_soma_picking_impl()' in src)
check("colocalization stays manual",
      'if self.colocalization_mode:' in src.split(
          'def start_batch_soma_picking')[1].split('def ')[0])
check("the picker hands back without asking again",
      'self._start_batch_soma_picking_impl()' in src.split(
          '# Hand straight to the review screen')[1][:900])
check("marks fill all three parallel lists",
      ("img_data['somas'].append" in src and
       "img_data['soma_ids'].append" in src and
       "img_data['soma_groups'].append" in src))

print("\n11. the method dialog offers manual first, then automatic")
CLS2 = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, '_soma_method_dialog'):
        CLS2 = o
        break
check("the dialog is a method on the window", CLS2 is not None)


class MethodStub(QWidget):
    _soma_method_dialog = CLS2._soma_method_dialog


def open_method(press):
    st = MethodStub()
    cap = {}
    real = QDialog.exec_

    def fake(self):
        cap['buttons'] = [b.text() for b in self.findChildren(QPushButton)]
        for b in self.findChildren(QPushButton):
            if b.text() == press:
                b.click()
                break
        else:
            self.done(0)
        return self.result()

    QDialog.exec_ = fake
    try:
        return st._soma_method_dialog(), cap
    finally:
        QDialog.exec_ = real


got, cap = open_method("Manual")
check("Manual comes first",
      (cap.get('buttons') or [None])[0] == 'Manual',
      str(cap.get('buttons')))
check("Manual returns manual", got == 'manual', str(got))
got, cap = open_method("Automatic")
check("Automatic is offered", 'Automatic' in (cap.get('buttons') or []))
check("Automatic returns auto", got == 'auto', str(got))
got, _c = open_method("Cancel")
check("Cancel picks nothing", got is None, str(got))

print("\n12. every automatic pass says how long is left")
check("one helper does the arithmetic", 'def _eta_note(' in src)
# Anchored on the exact progress line each pass writes, not on a prefix:
# "Sizing cells" and "Generating masks" each appear on an earlier line that
# carries no count and needs no estimate, and splitting on the prefix found
# that one instead.
for label, where in (
        ("soma finding", '"Finding somas in %s\u2026%s"'),
        ("automatic outlining", 'f"{soma_id}  ({n + 1}/{len(todo)})"'),
        ("the redo pass", 'f"{soma_id}  ({n + 1}/{len(pending)})"'),
        ("DAPI outlining", 'f"DAPI outlining: {img_name}"'),
        ("mask generation", '{current_count}/{total_outlines}"'),
        ("automatic sizing", 'f"Sizing cells\u2026  {done}/{total_somas}"')):
    seg = src.split(where)
    check("ETA on %s" % label,
          len(seg) > 1 and '_eta_note(' in seg[1][:220],
          'anchor not found' if len(seg) < 2 else 'no estimate after it')


class ClockStub(QWidget):
    _eta_note = CLS._eta_note


_c = ClockStub()
import time as _t                                             # noqa: E402
check("nothing claimed before the first unit finishes",
      'left' not in _c._eta_note(_t.time(), 0, 10))
check("elapsed always shown",
      'elapsed' in _c._eta_note(_t.time() - 65, 0, 10))
_note = _c._eta_note(_t.time() - 60, 2, 10)
check("remaining is extrapolated from the rate",
      'about 4:00 left' in _note, _note.replace("\n", " "))
check("nothing claimed once it is done",
      'left' not in _c._eta_note(_t.time() - 60, 10, 10))
check("a nonsense clock says nothing", _c._eta_note(None, 1, 2) == '')

print()
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("all checks passed")
