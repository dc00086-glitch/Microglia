#!/usr/bin/env python3
"""The full automatic run: order, tolerances, and what happens to leftovers.

The point of the run is that it asks everything up front and then does not
stop. So the things worth pinning are the order the stages fire in, that a
cancelled question stops the run before anything is changed, and that a cell
no model was confident about is never silently approved -- it is held or
rejected, by the answer the user gave.

Driving the real stages needs images and two trained models, so the stages
are stubbed and the run is checked for what it calls and in what order. That
catches the faults this code is actually prone to: a stage skipped, a stage
run before the one that feeds it, or a leftover quietly treated as approved.

    python3 tools/test_auto_pipeline.py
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

from PyQt5.QtWidgets import (QApplication, QDialog, QMessageBox,  # noqa: E402
                             QWidget, QRadioButton, QCheckBox, QLabel)

_qapp = QApplication.instance() or QApplication([])

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


CLS = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, 'run_auto_pipeline'):
        CLS = o
        break
check("the run is a method on the window", CLS is not None)


class FakeModel(object):
    path = 'fake.joblib'
    channel = 1
    extra_channels = [3]
    trained_on = 'raw'
    conf_cal = [{'frac': 0.2, 'threshold': 0.9}, {'frac': 0.5,
                                                  'threshold': 0.75}]

    def describe(self):
        return 'fake'


def mask(area, approved=None, dup=False):
    return {'target_area_um2': area, 'approved': approved, 'duplicate': dup,
            'soma_id': 'soma_1_1', 'soma_idx': 0}


class Pipeline(QWidget):
    """The run, with every stage replaced by a note in a list."""

    run_auto_pipeline = CLS.run_auto_pipeline
    _flatten_masks = CLS._flatten_masks
    _auto_pipeline_finish_dialog = CLS._auto_pipeline_finish_dialog
    _eta_note = CLS._eta_note
    _finish_pipeline_window = CLS._finish_pipeline_window

    def _show_pipeline_report(self, tally):
        # The real one opens a table; here it only has to be reached.
        self.calls.append('show:report')
        self.report_tally = dict(tally or {})

    def __init__(self, somas_already=0, masks=None, auto_ok=3, review=2,
                 failed=0):
        QWidget.__init__(self)
        self.calls = []
        self.logs = []
        self._auto_ok = auto_ok
        self._review = review
        self._failed = failed
        self.images = {
            'a.tif': {'selected': True, 'status': 'processed',
                      'somas': [(10, 10)] * somas_already,
                      'soma_ids': ['s%d' % i for i in range(somas_already)],
                      'soma_groups': [''] * somas_already,
                      'masks': list(masks if masks is not None else []),
                      'soma_outlines': []},
        }
        self.all_masks_flat = []
        self.outlining_queue = []
        self.failed_auto_outlines = []
        self.auto_outlined_points = {}
        self._ml_review_order = None

    # --- the questions ------------------------------------------------
    def _auto_soma_cut_dialog(self, n):
        self.calls.append('ask:cut')
        return self.answer_cut

    def _automatic_settings_dialog(self, ml):
        self.calls.append('ask:outline')
        return self.answer_outline

    def _generate_masks(self, ask=True, configure_only=False):
        if configure_only:
            self.calls.append('ask:masksizes')
            return self.answer_sizes
        self.calls.append('run:grow')
        return True

    def _mq_gate_dialog(self, mq, title, lead):
        self.calls.append('ask:sizing')
        return self.answer_sizing

    # --- the stages -----------------------------------------------------
    def _auto_somas_for_image(self, img_data, ml, cut, px):
        self.calls.append('run:find')
        return [(10, 10), (20, 20), (30, 30)], None

    def _soma_has_outline(self, *a):
        return False

    def _ml_outline_pass(self, ml, todo, thr, px, progress):
        self.calls.append('run:outline')
        self.failed_auto_outlines = list(range(self._failed))
        return (len(todo), self._auto_ok,
                [(i, 0.5) for i in range(self._review)])

    def _run_ml_mask_qa(self, gate, apply_decisions=True, progress=None):
        self.calls.append('run:size')
        return dict(scored=5, auto=3, review=self._review, none_proposed=0,
                    skipped=0, images=1, stopped=False)

    def _write_mq_decisions(self, gate, applied):
        return None

    def batch_calculate_morphology(self):
        self.calls.append('run:calculate')

    def _start_review_mode(self):
        self.calls.append('open:outline-review')

    def _begin_mask_qa(self):
        self.calls.append('open:size-review')

    # --- plumbing -------------------------------------------------------
    def _get_pixel_size(self, name=None):
        return 0.104

    def _update_file_list_item(self, name):
        pass

    def _update_outline_progress(self):
        pass

    def _auto_save(self):
        pass

    def log(self, msg):
        self.logs.append(str(msg))

    colocalization_mode = False


def drive(pipe, finish=(False, True), box_press="Later"):
    """Run the pipeline with the models faked and the dialogs answered."""
    pipe.answer_cut = 0.70
    pipe.answer_outline = (True, 0.8)
    pipe.answer_sizes = True
    pipe.answer_sizing = (0.9, True)
    pipe._finish = finish

    real_ml = app.get_ml_outliner
    real_mq = app.get_mask_qa_model
    real_drain = app.drain_ml_messages
    real_exec = QDialog.exec_
    real_info = QMessageBox.information
    real_warn = QMessageBox.warning
    real_q = QMessageBox.question
    real_box_exec = QMessageBox.exec_
    shown = []

    app.get_ml_outliner = lambda *a, **k: FakeModel()
    app.get_mask_qa_model = lambda *a, **k: FakeModel()
    app.drain_ml_messages = lambda: []
    QMessageBox.information = staticmethod(
        lambda *a, **k: shown.append(a[2] if len(a) > 2 else ''))
    QMessageBox.warning = staticmethod(
        lambda *a, **k: shown.append(a[2] if len(a) > 2 else ''))
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)

    def fake_dlg_exec(self):
        # The only real dialog left is the finish question. Its two
        # checkboxes are set by name: setting both from one answer would
        # hide the difference between "do not calculate" and "calculate
        # without the detailed measurements".
        for rb in self.findChildren(QRadioButton):
            if 'Reject' in rb.text():
                rb.setChecked(bool(finish[0]))
        want_detail = finish[2] if len(finish) > 2 else True
        for cb in self.findChildren(QCheckBox):
            cb.setChecked(bool(want_detail) if 'detailed' in cb.text()
                          else bool(finish[1]))
        pipe.calls.append('ask:finish')
        return QDialog.Accepted

    def fake_box_exec(self):
        shown.append(self.text())
        for b in self.buttons():
            if b.text() == box_press:
                self._clicked = b
                return 0
        self._clicked = None
        return 0

    QDialog.exec_ = fake_dlg_exec
    QMessageBox.exec_ = fake_box_exec
    # exec_ is stubbed, so nothing was really clicked and Qt's own
    # clickedButton would answer None for every branch. Restored below, or a
    # later test in this file would inherit the stub.
    real_clicked = QMessageBox.clickedButton
    QMessageBox.clickedButton = lambda self: getattr(self, '_clicked', None)
    try:
        pipe.run_auto_pipeline()
    finally:
        app.get_ml_outliner = real_ml
        app.get_mask_qa_model = real_mq
        app.drain_ml_messages = real_drain
        QDialog.exec_ = real_exec
        QMessageBox.information = real_info
        QMessageBox.warning = real_warn
        QMessageBox.question = real_q
        QMessageBox.exec_ = real_box_exec
        QMessageBox.clickedButton = real_clicked
    return shown


print("\n1. every question is asked before any work is done")
p = Pipeline(somas_already=0, masks=[mask(200, True), mask(300)])
drive(p)
asks = [c for c in p.calls if c.startswith('ask:')]
runs = [c for c in p.calls if c.startswith('run:')]
check("every tolerance is asked, in run order",
      asks == ['ask:cut', 'ask:outline', 'ask:masksizes', 'ask:sizing',
               'ask:finish'],
      str(asks))
check("no stage starts before the last question",
      p.calls.index(asks[-1]) < p.calls.index(runs[0]),
      "%s then %s" % (asks[-1], runs[0]))

print("\n2. the stages run in the order that feeds them")
# Rejecting the leftovers is what lets the run reach the calculation: with
# cells still held it deliberately stops short, which section 5 pins.
p_all = Pipeline(somas_already=0, masks=[mask(200, True), mask(300)])
drive(p_all, finish=(True, True))
order = [c for c in p_all.calls if c.startswith('run:')]
want = ['run:find', 'run:outline', 'run:grow', 'run:size', 'run:calculate']
check("find, outline, grow, size, calculate", order == want, str(order))
check("the held run stops before calculating",
      [c for c in p.calls if c.startswith('run:')] == want[:-1],
      str([c for c in p.calls if c.startswith('run:')]))

print("\n3. somas already marked are not thrown away")
p2 = Pipeline(somas_already=4, masks=[mask(200, True)])
drive(p2)
check("no finding stage", 'run:find' not in p2.calls, str(p2.calls))
check("it was not even asked", 'ask:cut' not in p2.calls)
check("it still outlines", 'run:outline' in p2.calls)

print("\n4. a cancelled question stops the run before anything changes")
for stop_at, field, value in (('cut', 'answer_cut', None),
                              ('outline', 'answer_outline', None),
                              ('masksizes', 'answer_sizes', False),
                              ('sizing', 'answer_sizing', None)):
    pc = Pipeline(somas_already=0, masks=[mask(200, True)])
    # Answer everything, then refuse the one question under test.
    pc.answer_cut = 0.7
    pc.answer_outline = (True, 0.8)
    pc.answer_sizes = True
    pc.answer_sizing = (0.9, True)
    setattr(pc, field, value)
    real_ml, real_mq = app.get_ml_outliner, app.get_mask_qa_model
    real_drain = app.drain_ml_messages
    real_exec, real_box = QDialog.exec_, QMessageBox.exec_
    real_warn, real_info = QMessageBox.warning, QMessageBox.information
    app.get_ml_outliner = lambda *a, **k: FakeModel()
    app.get_mask_qa_model = lambda *a, **k: FakeModel()
    app.drain_ml_messages = lambda: []
    QDialog.exec_ = lambda self: QDialog.Accepted
    QMessageBox.exec_ = lambda self: 0
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        pc.run_auto_pipeline()
    finally:
        app.get_ml_outliner, app.get_mask_qa_model = real_ml, real_mq
        app.drain_ml_messages = real_drain
        QDialog.exec_, QMessageBox.exec_ = real_exec, real_box
        QMessageBox.warning, QMessageBox.information = real_warn, real_info
    check("cancelling %s runs nothing after it" % stop_at,
          not any(c.startswith('run:') and c != 'run:find'
                  for c in pc.calls[pc.calls.index('ask:%s' % stop_at) + 1:]),
          str(pc.calls))

print("\n5. leftovers are held, not approved")
held = Pipeline(somas_already=2,
                masks=[mask(200, True), mask(300, None), mask(400, None)])
drive(held, finish=(False, True), box_press="Later")
states = [m['approved'] for m in held.images['a.tif']['masks']]
check("undecided masks stay undecided", states == [True, None, None],
      str(states))
check("nothing is calculated while cells wait",
      'run:calculate' not in held.calls, str(held.calls))

print("\n6. reject outright means rejected, and then it calculates")
rej = Pipeline(somas_already=2,
               masks=[mask(200, True), mask(300, None), mask(400, None)])
drive(rej, finish=(True, True))
states = [m['approved'] for m in rej.images['a.tif']['masks']]
check("undecided masks are rejected", states == [True, False, False],
      str(states))
check("flagged with the reason",
      all(m.get('tolerance_rejected') for m in rej.images['a.tif']['masks']
          if m['approved'] is False), '')
check("the run calculates", 'run:calculate' in rej.calls, str(rej.calls))

print("\n7. not asking for the calculation means it is not run")
nc = Pipeline(somas_already=2, masks=[mask(200, True)])
drive(nc, finish=(True, False))
check("no calculation", 'run:calculate' not in nc.calls, str(nc.calls))

print("\n8. nothing to grow from stops the run and says so")
none_ok = Pipeline(somas_already=2, masks=[mask(200, True)], auto_ok=0)
msgs = drive(none_ok)
check("masks are not grown", 'run:grow' not in none_ok.calls,
      str(none_ok.calls))
check("it opens the outline review instead",
      'open:outline-review' in none_ok.calls)
check("it says why",
      any('confident enough' in str(m) for m in msgs), str(msgs)[:120])

print("\n9. unprocessed images are refused with a reason")
un = Pipeline(somas_already=0, masks=[])
un.images['a.tif']['status'] = 'loaded'
msgs = drive(un)
check("nothing ran", not [c for c in un.calls if c.startswith('run:')],
      str(un.calls))
check("it names the step to run first",
      any('Process Images' in str(m) for m in msgs), str(msgs)[:120])

print("\n10. the finish question offers hold, reject and the calculation")
fp = Pipeline()
cap = {}
real = QDialog.exec_


def grab(self):
    cap['radios'] = [r.text() for r in self.findChildren(QRadioButton)]
    cap['checks'] = [c.text() for c in self.findChildren(QCheckBox)]
    cap['labels'] = " ".join(l.text() for l in self.findChildren(QLabel))
    return QDialog.Rejected


QDialog.exec_ = grab
try:
    got = fp._auto_pipeline_finish_dialog()
finally:
    QDialog.exec_ = real
check("cancel answers nothing", got is None, str(got))
check("two choices for leftovers", len(cap.get('radios') or []) == 2,
      str(cap.get('radios')))
check("one of them rejects",
      any('Reject' in r for r in cap.get('radios') or []))
check("one of them holds for review",
      any('review' in r for r in cap.get('radios') or []))
check("the calculation is a checkbox",
      any('Calculate' in c for c in cap.get('checks') or []),
      str(cap.get('checks')))
# Asked here so the measurement plan is settled with everything else,
# rather than stopping the run at the very end to ask.
check("so is the detailed measurement question",
      any('detailed' in c for c in cap.get('checks') or []),
      str(cap.get('checks')))
check("and there are only those two", len(cap.get('checks') or []) == 2,
      str(cap.get('checks')))
check("it says nothing is guessed at",
      'not confident' in (cap.get('labels') or ''), cap.get('labels', '')[:80])

print("\n11. it is reachable from the Advanced menu")
src = open(os.path.join(ROOT, "MMPSv2.12.py"), encoding='utf-8').read()
check("the menu entry exists",
      'advanced_menu.addAction("Full Automatic Run' in src)
check("it is wired to the run",
      'full_auto_action.triggered.connect(self.run_auto_pipeline)' in src)
check("the QA grid and the run flatten masks the same way",
      src.count('def _flatten_masks') == 1 and
      src.count('self._flatten_masks()') >= 2,
      "%d calls" % src.count('self._flatten_masks()'))

print()
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("all checks passed")
