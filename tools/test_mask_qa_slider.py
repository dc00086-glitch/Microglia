#!/usr/bin/env python3
"""Mask-QA auto-acceptance is a slider, and it returns the right gate.

It used to be a column of radio buttons, one per calibrated size, each
quoting how often the model was exactly right and how often within one
step. That is the same explanatory text that came off the soma dialog,
and the two controls now read the same way: a slider, a plain label, and
two buttons.

The slider's position has to map back to the model's own threshold. Get
that wrong and the dialog looks right while approving the wrong share of
cells, which is the sort of fault nobody notices until the data is
already analysed.

    python3 tools/test_mask_qa_slider.py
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

from PyQt5.QtWidgets import (QApplication, QDialog, QSlider,  # noqa: E402
                             QPushButton, QRadioButton, QWidget)

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


_qapp = QApplication.instance() or QApplication([])

CLS = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, '_mq_gate_dialog'):
        CLS = o
        break


class FakeModel(object):
    conf_cal = [
        {'frac': 0.10, 'threshold': 0.95, 'exact': 0.97, 'within': 0.99},
        {'frac': 0.20, 'threshold': 0.90, 'exact': 0.94, 'within': 0.99},
        {'frac': 0.50, 'threshold': 0.75, 'exact': 0.88, 'within': 0.97},
        {'frac': 1.00, 'threshold': 0.00, 'exact': 0.70, 'within': 0.90},
    ]


class Stub(QWidget):
    """Enough of the window to open the dialog and press a button.

    A real QWidget, because the dialog is parented to it.
    """
    _mq_gate_dialog = CLS._mq_gate_dialog
    mq_auto_frac = 0.2
    mq_auto_apply = True


def run(model, press, move_to=None, start_frac=None):
    """Open the dialog, optionally move the slider, press a button."""
    stub = Stub()
    if start_frac is not None:
        stub.mq_auto_frac = start_frac
    captured = {}
    real_exec = QDialog.exec_

    def fake_exec(self):
        captured['dlg'] = self
        sliders = self.findChildren(QSlider)
        captured['sliders'] = sliders
        captured['buttons'] = [b.text() for b in self.findChildren(QPushButton)]
        captured['radios'] = self.findChildren(QRadioButton)
        if sliders:
            captured['pos'] = sliders[0].value()
            captured['range'] = (sliders[0].minimum(), sliders[0].maximum())
            if move_to is not None:
                sliders[0].setValue(move_to)
        for b in self.findChildren(QPushButton):
            if b.text() == press:
                b.click()
                return captured.get('code', QDialog.Accepted)
        self.reject()
        return QDialog.Rejected

    QDialog.exec_ = fake_exec
    try:
        got = stub._mq_gate_dialog(model, "t", "lead")
    finally:
        QDialog.exec_ = real_exec
    return got, captured, stub


print("\n1. it is a slider, not a column of radio buttons")
_g, cap, _s = run(FakeModel(), "Cancel")
check("has a slider", len(cap.get('sliders') or []) == 1,
      str(len(cap.get('sliders') or [])))
check("has no radio buttons", not cap.get('radios'),
      str(len(cap.get('radios') or [])))
check("one stop per calibrated size, whole batch excluded",
      cap.get('range') == (0, 2), str(cap.get('range')))

print("\n2. the buttons match the soma dialog's")
b = cap.get('buttons') or []
check("Approve confident, review the rest", 'Approve confident, review the rest' in b)
check("Review every mask", 'Review every mask' in b)
check("Cancel", 'Cancel' in b)

print("\n3. the slider position maps to the model's own threshold")
for pos, frac, thr in ((0, 0.10, 0.95), (1, 0.20, 0.90), (2, 0.50, 0.75)):
    got, _c, stub = run(FakeModel(), "Approve confident, review the rest",
                        move_to=pos)
    ok = (got is not None and abs(got[0] - thr) < 1e-9 and got[1] is True
          and abs(stub.mq_auto_frac - frac) < 1e-9)
    check("position %d gives gate %.2f and remembers top %d%%"
          % (pos, thr, round(100 * frac)), ok, str(got))

print("\n4. it opens where it was left")
_g, cap, _s = run(FakeModel(), "Cancel", start_frac=0.5)
check("restored to the top 50% stop", cap.get('pos') == 2, str(cap.get('pos')))
_g, cap, _s = run(FakeModel(), "Cancel", start_frac=0.1)
check("restored to the top 10% stop", cap.get('pos') == 0, str(cap.get('pos')))

print("\n5. review-every-mask approves nothing")
got, _c, stub = run(FakeModel(), "Review every mask")
check("gate is infinite", got is not None and got[0] == float('inf'), str(got))
check("decisions are not applied", got is not None and got[1] is False)
check("and that choice is remembered", stub.mq_auto_apply is False)

print("\n6. cancel returns nothing")
got, _c, _s = run(FakeModel(), "Cancel")
check("None", got is None, str(got))

print("\n7. a model with no sizes still offers the review pass")


class Bare(object):
    conf_cal = []


got, cap, _s = run(Bare(), "Review every mask")
check("no slider is shown", not cap.get('sliders'))
check("review every mask still works",
      got is not None and got[0] == float('inf') and got[1] is False, str(got))
check("no approve button is offered",
      'Approve confident, review the rest' not in (cap.get('buttons') or []))

print("\n8. the accuracy figures are gone from the dialog")
src = open(os.path.join(ROOT, 'MMPSv2.12.py'), encoding='utf-8').read()
i = src.index('def _mq_gate_dialog')
body = src[i:src.index('\n    def ', i + 10)]
text = '\n'.join(
    ln for ln in body.split('\n') if not ln.lstrip().startswith('#'))
for phrase in ('exactly your size', 'within one step', "r['exact']",
               "r['within']"):
    check("no %r" % phrase, phrase not in text)

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
