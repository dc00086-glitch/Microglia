#!/usr/bin/env python3
"""The outline-method dialog says three things and explains none of them.

Two separate rules, both of which this file enforces:

* THREE buttons, Manual then Automatic then DAPI-Seeded, in that order.
  Automatic runs the trained model when one is present and the built-in
  detector when it is not, and the button reads the same either way --
  the user is choosing a job, not an engine.

* NOTHING in the dialog describes how a method works, what it was trained
  on, or how well it scores. That belongs in the documentation. This is
  the second time that text has had to be removed, so it is now a test
  rather than a good intention.

    python3 tools/test_outline_dialog.py
"""

import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = io.open(os.path.join(ROOT, 'MMPSv2.12.py'), encoding='utf-8').read()

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


def block(start_marker, end_marker):
    i = SRC.index(start_marker)
    j = SRC.index(end_marker, i)
    return SRC[i:j]


def user_text(src):
    """Only the string literals -- what a person can actually read.

    Scanning raw source catches this file's own comments, which is how the
    first version of this test failed on the word it uses to explain why
    that word is banned.
    """
    out = []
    for line in src.split('\n'):
        stripped = line.lstrip()
        if stripped.startswith('#'):
            continue
        line = re.sub(r'\s+#\s.*$', '', line)
        out.extend(re.findall(r'"([^"]*)"', line))
        out.extend(re.findall(r"'([^']*)'", line))
    return '\n'.join(out)


print("\n1. three buttons, in the order a user reaches for them")
dlg = block('somas to outline</b><br><br>Choose outline method',
            'cancel_btn = QPushButton("Cancel")')
order = re.findall(r'QPushButton\("([^"]+)"\)', dlg)
check("exactly three method buttons", len(order) == 3, str(order))
check("Manual, Automatic, DAPI-Seeded, in that order",
      order == ['Manual', 'Automatic', 'DAPI-Seeded'], str(order))

print("\n2. Automatic works whether or not a model is present")
check("falls back to the built-in detector",
      'dialog.done(4 if _ml is not None else 2)' in dlg)
check("no disabled button and no dead end",
      'setEnabled(False)' not in dlg)
check("no instruction to go and train one",
      'train_soma_model' not in dlg)

print("\n3. nothing in the dialog explains a method or quotes a score")
BANNED = [
    'trained on', 'Trained on', 'held-out', 'held out', 'confidence score',
    'purity', 'covers', 'accuracy', 'were good', 'model trained',
    'Competitive growth', 'intensity cut',
]
dlg_text = user_text(dlg)
for word in BANNED:
    check("no %r" % word, word not in dlg_text)
check("no percentage quoted anywhere in the dialog",
      not re.search(r'\d+\s*%\s*of', dlg_text))

print("\n4. the settings dialog behind Automatic is just as quiet")
auto = block('def _automatic_settings_dialog', 'def ')
auto = SRC[SRC.index('def _automatic_settings_dialog'):]
auto = auto[:auto.index('\n    def ', 10)]
auto_text = user_text(auto)
for word in ('purity', 'covers', 'held-out', 'of those good',
             'cells accepted', 'the model is', 'sure of'):
    check("no %r in the settings dialog" % word, word not in auto_text)
check("the confidence readout is a number and nothing else",
      '"%d%% and above"' in auto)

print("\n5. the two dialogs are no longer both called Advanced Settings")
check("automatic dialog has its own title",
      'setWindowTitle("Automatic Outlining")' in SRC)
check("dapi dialog has its own title",
      'setWindowTitle("DAPI-Seeded Outlining")' in SRC)
check("no dialog is still called Advanced Settings",
      'setWindowTitle("Advanced Settings")' not in SRC)

print("\n6. the choice to auto-accept or review every outline survives")
check("both buttons still offered",
      'Accept confident, review the rest' in auto
      and 'Review every outline' in auto)

print("\n7. a model whose calibration holds something odd cannot crash it")
# conf_cal is read as a dict of dicts in five places. A model carrying a
# string under one of those keys raised "'str' object has no attribute
# 'get'" and took the dialog down with it.
check("non-dict calibration entries are dropped at load",
      "if isinstance(v, dict)" in SRC)

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
