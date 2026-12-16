#!/usr/bin/env python3
"""Do the scripts MMPS writes out actually parse?

Every cluster script is built by interpolating into a long f-string. That
makes a whole class of mistake invisible here and obvious there: a single
backslash in the template is an escape the f-string consumes, so "\\n"
written in MMPS arrives in the generated file as a real newline and
splits a string literal across two lines. The template is fine, MMPS
starts fine, and Fiji fails with a syntax error on a line number that
exists in neither file.

That happened to the Sholl profile export. This generates each script the
way the dialogs do and compiles it, which costs a second and catches it
before anyone runs Fiji.

Compiling is a weaker check than running -- the Jython ones import Java
classes that do not exist here -- but it covers the mistakes that come
from templating, which are the ones templating causes.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def main():
    import importlib.util
    sys.argv = ['mmps']
    spec = importlib.util.spec_from_file_location(
        'mmps', os.path.join(ROOT, 'MMPSv2.12.py'))
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass

    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    gui = mod.MicrogliaAnalysisGUI()

    cases = []
    # Every combination of analyses: each one pastes a different set of
    # functions into the wrapper, so one combination compiling says little
    # about the others.
    for analyses in (['sholl'], ['skeleton'], ['fractal'],
                     ['skeleton', 'fractal'], ['skeleton', 'fractal', 'sholl']):
        for step in (0.0, 1.0):
            cases.append((
                "imagej wrapper %s step=%g" % ('+'.join(analyses), step),
                lambda a=analyses, s=step: gui._build_imagej_wrapper_script(
                    0.104, s, True, a), True))
        cases.append((
            "merge script %s" % '+'.join(analyses),
            lambda a=analyses: gui._build_merge_script(a), False))
    cases.append(("spread analysis",
                  lambda: gui._build_spread_analysis_script(0.104), False))

    fails = []
    for name, build, jython in cases:
        try:
            text = build()
        except Exception as e:
            fails.append("%s: could not be built -- %s: %s"
                         % (name, type(e).__name__, e))
            continue
        # Only the ImageJ wrapper runs under Jython, which is Python 2.7;
        # Fiji is handed it with --run. The merge and spread scripts are
        # launched with python3 on the cluster, so f-strings in those are
        # correct and flagging them would be wrong.
        py3_only = []
        for num, row in enumerate(text.split('\n') if jython else [], 1):
            st = row.strip()
            if st.startswith('#'):
                continue
            if re.search(r'''\bf["']''', st):
                py3_only.append((num, 'f-string', st))
            elif ':=' in st:
                py3_only.append((num, 'walrus operator', st))
            elif re.match(r'^(async|await)\b', st):
                py3_only.append((num, 'async', st))
            elif re.search(r'\bnonlocal\b', st):
                py3_only.append((num, 'nonlocal', st))
            elif st.startswith('def ') and '->' in st:
                py3_only.append((num, 'return annotation', st))
        if py3_only:
            num, kind, row = py3_only[0]
            fails.append("%s: line %d uses %s, which Jython 2.7 rejects\n"
                         "        %s" % (name, num, kind, row[:70]))
            continue

        try:
            compile(text, '<generated>', 'exec')
        except SyntaxError as e:
            line = ''
            rows = text.split('\n')
            if e.lineno and e.lineno <= len(rows):
                line = rows[e.lineno - 1].strip()
            fails.append("%s: line %s: %s\n        %s"
                         % (name, e.lineno, e.msg, line))
            continue
        print("  %-44s %6d lines  ok%s"
              % (name, text.count('\n') + 1, '  (jython)' if jython else ''))

    if fails:
        print("\nFAIL")
        for f in fails:
            print("   " + f)
        sys.exit(1)
    print("\nPASS: every generated script parses.")


if __name__ == '__main__':
    main()
