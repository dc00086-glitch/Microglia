#!/usr/bin/env python3
"""The progress bar says what the step it is in is actually doing.

One bar is shared by every step, and each sets its own range and wording
on it. Whatever ran last leaves both behind. Outlining leaves
"%v / %m somas outlined" with the soma count as the maximum, so when the
morphology run then reported a PERCENTAGE against it, 31% of the way
through drew as "31 / 555 somas outlined" -- the wrong number, against
the wrong total, with the wrong noun. Nothing errors; it just quietly
describes the previous step.

So: a step that writes its own wording must set its own range with it,
and must put the bar back when it ends.

    python3 tools/test_progress_labels.py
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'MMPSv2.12.py')
src = open(SRC, encoding='utf-8').read()

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


def method_body(name):
    i = src.index("def %s(" % name)
    j = src.index("\n    def ", i + 10)
    return src[i:j]


print("\n1. the calculation describes the calculation")
calc = method_body("batch_calculate_morphology")
check("it sets its own range", "self.progress_bar.setRange(0, 100)" in calc)
check("and its own wording",
      'self.progress_bar.setFormat("%p% of cells calculated")' in calc)
check("the wording is a percentage, not a count",
      "%p%" in calc and "%v / %m" not in calc.split("setFormat")[1][:40])
# The phrase appears in the comment explaining the bug, so the check is
# on the CALL -- a test that a comment can fail is a test of the comment.
calc_code = re.sub(r'#.*', '', calc)
check("it does not set the outlining wording",
      'setFormat("%v / %m somas outlined")' not in calc_code,
      "left over from the outlining step")
check("it starts from zero", "self.progress_bar.setValue(0)" in calc)

print("\n2. the range is set wherever the wording is")
# A format naming %v and %m draws the raw value against the maximum, so a
# step that writes one without setting the other is drawing its numbers
# against whatever the last step left.
for m in re.finditer(r'self\.progress_bar\.setFormat\((.{0,60}?)\)', src):
    fmt = m.group(1)
    if "%v" not in fmt and "%m" not in fmt:
        continue
    line = src[:m.start()].count("\n") + 1
    window = src[max(0, m.start() - 600):m.start() + 600]
    check("counting format at line %d sets a range too" % line,
          "setRange(" in window or "setMaximum(" in window, fmt)

print("\n3. the bar is handed back the way the next step expects")
for nm in ("_on_morph_finished", "_on_morph_error"):
    body = method_body(nm)
    check("%s restores the plain percentage" % nm,
          'self.progress_bar.setFormat("%p%")' in body, '')

print("\n4. the unattended run's own window is not confused with this one")
# PipelineProgress has its own bars; the one being reset here is the
# window's shared bar, and the two must not be conflated.
check("the run's window takes a percent flag",
      "def begin(self, key, total, percent=False)" in src)
check("and the calculating row uses it",
      "win.begin('Calculating results', 100, percent=True)" in src)

print()
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("all checks passed")
