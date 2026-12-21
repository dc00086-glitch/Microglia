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

    # --- the one question ----------------------------------------------
    def _auto_pipeline_setup_dialog(self, ml, mq, n_images, n_somas,
                                    need_find):
        self.calls.append('ask:setup')
        self.setup_seen = dict(n_images=n_images, n_somas=n_somas,
                               need_find=need_find)
        return self.answer_setup

    def _generate_masks(self, ask=True, configure_only=False):
        # configure_only would mean the run had stopped to ask again.
        self.calls.append('ask:masksizes' if configure_only else 'run:grow')
        return True

    def collect_metadata_for_images(self):
        self.calls.append('ask:metadata')
        return self.answer_metadata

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


def drive(pipe, finish=(False, True, True), box_press="Later", setup=True):
    """Run the pipeline with the models faked and the one question answered.

    `finish` is (reject leftovers, calculate, include the detail) -- the
    three answers that used to be a dialog of their own and are now part of
    the single setup screen. `setup=False` answers it with a cancel.
    """
    pipe.answer_setup = (dict(
        cut=0.70, thr=0.8, gate=0.9, apply=True,
        reject=bool(finish[0]), calc=bool(finish[1]),
        detail=bool(finish[2] if len(finish) > 2 else True),
    ) if setup else None)
    if not hasattr(pipe, 'answer_metadata'):
        pipe.answer_metadata = True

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
        # With the setup screen stubbed, no real dialog should open during
        # a run at all. One appearing here is the fault this test exists
        # to catch, so it is recorded rather than quietly accepted.
        pipe.calls.append('ask:UNEXPECTED-DIALOG')
        return QDialog.Rejected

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


print("\n1. everything is asked once, on one screen, before any work")
p = Pipeline(somas_already=0, masks=[mask(200, True), mask(300)])
drive(p)
asks = [c for c in p.calls if c.startswith('ask:')]
runs = [c for c in p.calls if c.startswith('run:')]
check("exactly one question", asks == ['ask:setup'], str(asks))
check("nothing stops to ask again mid-run",
      'ask:masksizes' not in p.calls and
      'ask:UNEXPECTED-DIALOG' not in p.calls, str(p.calls))
check("no stage starts before it is answered",
      p.calls.index('ask:setup') < p.calls.index(runs[0]),
      str(p.calls))
check("the screen is told what it is deciding for",
      p.setup_seen['n_images'] == 1 and p.setup_seen['need_find'] is True,
      str(p.setup_seen))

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
check("the screen is told they are already there",
      p2.setup_seen['need_find'] is False and p2.setup_seen['n_somas'] == 4,
      str(p2.setup_seen))
check("it still outlines", 'run:outline' in p2.calls)

print("\n4. cancelling the screen changes nothing at all")
pc = Pipeline(somas_already=0, masks=[mask(200, True)])
drive(pc, setup=False)
check("the question was asked", 'ask:setup' in pc.calls, str(pc.calls))
check("and nothing ran after it",
      not [c for c in pc.calls if c.startswith('run:')], str(pc.calls))
check("no somas were marked", not pc.images['a.tif']['somas'],
      str(pc.images['a.tif']['somas']))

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

print("\n10. one screen carries every stage's settings")
src0 = open(os.path.join(ROOT, "MMPSv2.12.py"), encoding='utf-8').read()
from PyQt5.QtWidgets import (QSlider, QSpinBox, QGroupBox,  # noqa: E402
                             QPushButton)


class Setup(QWidget):
    """Enough of the window to open the real setup screen."""

    _auto_pipeline_setup_dialog = CLS._auto_pipeline_setup_dialog
    _generate_masks = lambda self, ask=True, configure_only=False: True
    SIZE_STEPS = CLS.SIZE_STEPS
    mask_min_area = 50
    mask_max_area = 400
    mask_step_size = 25
    mq_auto_frac = 0.2

    def log(self, m):
        pass


def open_setup(need_find=True, press=None, tweak=None):
    st = Setup()
    cap = {}
    real = QDialog.exec_

    def grab(self):
        if tweak is not None:
            tweak(self)
        cap['groups'] = [g.title() for g in self.findChildren(QGroupBox)]
        cap['sliders'] = [s.accessibleName()
                          for s in self.findChildren(QSlider)]
        cap['spins'] = [s.accessibleName()
                        for s in self.findChildren(QSpinBox)]
        cap['radios'] = [r.text() for r in self.findChildren(QRadioButton)]
        cap['checks'] = [c.text() for c in self.findChildren(QCheckBox)]
        cap['buttons'] = [b.text() for b in self.findChildren(QPushButton)]
        cap['labels'] = " ".join(l.text() for l in self.findChildren(QLabel))
        if press is not None:
            for b in self.findChildren(QPushButton):
                if b.text() == press:
                    b.click()
                    return self.result()
        return QDialog.Rejected

    QDialog.exec_ = grab
    ml = FakeModel()
    cap['ml'] = ml
    try:
        return st._auto_pipeline_setup_dialog(
            ml, FakeModel(), 7, 0 if need_find else 40,
            need_find), cap, st
    finally:
        QDialog.exec_ = real


got, cap, _st = open_setup()
check("cancel answers nothing", got is None, str(got))
groups = " | ".join(cap.get('groups') or [])
for want in ('mark', 'Outlining', 'Mask sizes', 'Sizing', 'finishes'):
    check("a group for %r" % want, want in groups, groups)
check("five groups when it has to find the cells",
      len(cap.get('groups') or []) == 5, groups)
check("the three mask sizes are on it",
      all(n in (cap.get('spins') or [])
          for n in ('Smallest mask', 'Largest mask', 'Step')),
      str(cap.get('spins')))
# A slider alone makes you guess where to put it, so each one is paired
# with a box showing the number and taking a typed one.
check("every slider has a number box beside it",
      all(n in (cap.get('spins') or []) for n in (cap.get('sliders') or [])),
      "sliders %s / spins %s" % (cap.get('sliders'), cap.get('spins')))
check("and there are four sliders to pair",
      len(cap.get('sliders') or []) == 4, str(cap.get('sliders')))
# Both screens must show the same sizes: the setup screen's values go in
# before the other dialog opens, and what comes back is written here. Push
# one way only and pressing "Use These Settings" is silently undone on
# Start, which is the fault this pins.
_ms_sync = src0.split("def _more():")[1][:900]
check("the sizes typed on this screen go to the other dialog",
      "self.mask_min_area = min_spin.value()" in _ms_sync, '')
check("and what comes back is shown here",
      "min_spin.setValue(self.mask_min_area)" in _ms_sync, '')
check("the mask ladder is spelled out", "masks per cell" in src0, '')
check("the threshold preview belongs to the dialog that opened it",
      "parent=dialog)" in src0 and
      "_owner = parent or QApplication.activeModalWidget() or self" in src0,
      '')
check("the other mask settings are one click away",
      any('Other mask settings' in b for b in cap.get('buttons') or []),
      str(cap.get('buttons')))
# Reached from here, that dialog only records settings -- the growing
# happens two stages later -- so it must not offer to generate anything.
_ms = src0.split('def _generate_masks(')[1]
_ms = _ms[:_ms.index('\n    def ')]
check("and that dialog does not offer to generate from here",
      '"Use These Settings" if configure_only' in _ms, '')
check("nor call itself Mask Generation",
      '"Mask Settings" if configure_only' in _ms, '')
check("hold or reject is on it", len(cap.get('radios') or []) == 2,
      str(cap.get('radios')))
check("the calculation and the detail are on it",
      any('Calculate' in c for c in cap.get('checks') or []) and
      any('detailed' in c for c in cap.get('checks') or []),
      str(cap.get('checks')))
check("it says the deletion rules up front",
      '\u00b5m' in (cap.get('labels') or '') and
      'border' in (cap.get('labels') or ''), '')
check("and that nothing is asked twice",
      'asked again' in (cap.get('labels') or ''),
      (cap.get('labels') or '')[:90])
check("one Start button", any(b == 'Start'
                              for b in cap.get('buttons') or []),
      str(cap.get('buttons')))

got2, cap2, _s2 = open_setup(need_find=False)
check("the finding group goes when somas are already marked",
      len(cap2.get('groups') or []) == 4,
      " | ".join(cap2.get('groups') or []))
check("and the screen says so",
      'already marked' in (cap2.get('labels') or ''),
      (cap2.get('labels') or '')[:90])

got3, cap3, st3 = open_setup(press='Start')
check("Start answers every stage",
      isinstance(got3, dict) and
      set(got3) == {'cut', 'thr', 'gate', 'apply', 'reject', 'calc',
                    'detail'},
      str(sorted(got3) if isinstance(got3, dict) else got3))
check("the sizes it returns are the ones on screen",
      st3.mask_min_area == 50 and st3.mask_max_area == 400
      and st3.mask_step_size == 25,
      "%s-%s by %s" % (st3.mask_min_area, st3.mask_max_area,
                       st3.mask_step_size))
check("the outline gate is a confidence, not a rank",
      0.5 <= got3['thr'] <= 0.99, str(got3['thr']))
check("the sizing gate came from the model's own calibration",
      got3['gate'] in (0.9, 0.75), str(got3['gate']))

print("\n10a. a typed value is the answer, not the nearest stop")


def type_in(name, value):
    def go(dlg):
        for sp in dlg.findChildren(QSpinBox):
            if sp.accessibleName() == name:
                sp.setValue(value)
    return go


# 0.63 sits between the 0.60 and 0.65 stops, 0.82 between 0.80 and 0.85 --
# so a value that survives cannot have come from a slider position.
got4, _c4, _s4 = open_setup(press='Start',
                            tweak=type_in('How much to mark', 63))
check("a marking threshold between two stops survives",
      abs(got4['cut'] - 0.63) < 1e-9, str(got4['cut']))
got5, _c5, _s5 = open_setup(press='Start',
                            tweak=type_in('Accept without review above', 73))
check("an outline threshold typed in survives",
      abs(got5['thr'] - 0.73) < 1e-9, str(got5['thr']))
got6, _c6, _s6 = open_setup(press='Start',
                            tweak=type_in('Approve without review', 82))
check("a sizing threshold between two stops survives",
      abs(got6['gate'] - 0.82) < 1e-9, str(got6['gate']))
# The size box is in percent of area; the model wants the probability-cut
# fraction, and 7% of area is the 0.05 step the slider's stops are made of.
_c7 = open_setup(press='Start', tweak=type_in('Soma size', 7))[1]
check("a typed soma size reaches the model in its own units",
      abs(_c7['ml'].size_bias - 0.05) < 1e-6, str(_c7['ml'].size_bias))
_c7b = open_setup(press='Start', tweak=type_in('Soma size', -14))[1]
check("and so does a negative one",
      abs(_c7b['ml'].size_bias + 0.10) < 1e-6, str(_c7b['ml'].size_bias))
check("the mask sizes can be typed too",
      open_setup(press='Start',
                 tweak=type_in('Smallest mask', 75))[2].mask_min_area == 75,
      '')
# A custom threshold has no measured share behind it, so the remembered
# share must not be rewritten with one.
_s8 = open_setup(press='Start',
                 tweak=type_in('Approve without review', 82))[2]
check("a custom sizing threshold claims no measured share",
      _s8.mq_auto_frac == 0.2, str(_s8.mq_auto_frac))

print("\n10d. the run says up front what review it will need")
_src_run = src0.split("def run_auto_pipeline(self):")[1][:4000]
check("it says so before the first stage",
      "When this finishes you will need to review" in _src_run, '')
check("and says so when nothing will be waiting",
      "Nothing will need reviewing" in _src_run, '')
check("rejecting the leftovers says nothing is waiting",
      "Nothing is waiting: anything under a tolerance was" in src0, '')
check("holding them names the count",
      "waiting for review when this finishes" in src0, '')
check("the calculation bar is a percentage",
      "win.begin('Calculating results', 100, percent=True)" in src0, '')

print("\n10b. the metadata is asked with the settings, not hours later")
pm = Pipeline(somas_already=2, masks=[mask(200, True)])
drive(pm, finish=(True, True))
check("it is asked", 'ask:metadata' in pm.calls, str(pm.calls))
check("before any stage runs",
      pm.calls.index('ask:metadata') <
      min(i for i, c in enumerate(pm.calls) if c.startswith('run:')),
      str(pm.calls))
check("right after the settings",
      pm.calls.index('ask:metadata') == pm.calls.index('ask:setup') + 1,
      str(pm.calls))
pm2 = Pipeline(somas_already=2, masks=[mask(200, True)])
pm2.answer_metadata = False
drive(pm2, finish=(True, True))
check("cancelling it runs nothing",
      not [c for c in pm2.calls if c.startswith('run:')], str(pm2.calls))
pm3 = Pipeline(somas_already=2, masks=[mask(200, True)])
drive(pm3, finish=(True, False))
check("not asked when nothing is being calculated",
      'ask:metadata' not in pm3.calls, str(pm3.calls))

print("\n10c. the run is never left looking as though it is still working")
seg = src0.split('Metadata entry cancelled')[1][:700]
check("cancelling the metadata releases the window",
      '_finish_pipeline_window()' in seg, seg[:120])
check("and says the results were not written",
      'not written' in seg, seg[:120])
rel = Pipeline()
rel._pipeline_quiet = True
rel._pipeline_window = None
rel._pipeline_tally = None
rel._finish_pipeline_window()
# Without this, a run that set the flag and then failed before its window
# existed would leave every LATER run with its popups suppressed.
check("the quiet flag is cleared even with no window to close",
      rel._pipeline_quiet is False, str(rel._pipeline_quiet))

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
