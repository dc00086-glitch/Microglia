#!/usr/bin/env python3
"""The results sheet is MicrogliaMorphologyResults.csv, and old ones still open.

Renaming the file an analysis ends in is the kind of change that quietly
strands earlier work: the writer takes the new name, every reader keeps
looking for the old one, and a folder from last month opens with its
results apparently missing. So this checks both directions.

    python3 tools/test_results_filename.py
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

spec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
app = importlib.util.module_from_spec(spec)
sys.modules["mmps_app"] = app
spec.loader.exec_module(app)

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


NEW = app.RESULTS_CSV
OLD = app.LEGACY_RESULTS_CSV

print("\n1. the name")
check("sheet is MicrogliaMorphologyResults.csv",
      NEW == "MicrogliaMorphologyResults.csv", NEW)
check("the old name is remembered", OLD == "combined_morphology_results.csv")

print("\n2. a fresh folder gets the new name")
with tempfile.TemporaryDirectory() as d:
    check("writer picks the new name",
          os.path.basename(app.results_csv_for_writing(d)) == NEW)
    check("reader points at the new name even before it exists",
          os.path.basename(app.results_csv_path(d)) == NEW)

print("\n3. a folder from an earlier run still opens")
with tempfile.TemporaryDirectory() as d:
    old_path = os.path.join(d, OLD)
    with open(old_path, 'w') as f:
        f.write("image_name,soma_id\nimg,soma_1_1\n")
    found = app.results_csv_path(d)
    check("the reader finds the old sheet",
          os.path.basename(found) == OLD, os.path.basename(found))
    check("and it is the file that actually exists", os.path.exists(found))

print("\n4. the first write renames it instead of leaving two")
with tempfile.TemporaryDirectory() as d:
    old_path = os.path.join(d, OLD)
    with open(old_path, 'w') as f:
        f.write("image_name,soma_id\nimg,soma_1_1\n")
    target = app.results_csv_for_writing(d)
    check("writes to the new name", os.path.basename(target) == NEW,
          os.path.basename(target))
    check("the old file is gone", not os.path.exists(old_path))
    check("its contents came across", os.path.exists(target)
          and 'soma_1_1' in open(target).read())
    left = sorted(os.listdir(d))
    check("exactly one sheet is left", left == [NEW], str(left))

print("\n5. a new sheet beside an old one does not clobber the new one")
with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, OLD), 'w') as f:
        f.write("stale\n")
    with open(os.path.join(d, NEW), 'w') as f:
        f.write("current\n")
    target = app.results_csv_for_writing(d)
    check("the current sheet is the target",
          os.path.basename(target) == NEW)
    check("it was not overwritten by the stale one",
          open(target).read().strip() == 'current',
          open(target).read().strip())
    check("the reader prefers the current one",
          os.path.basename(app.results_csv_path(d)) == NEW)

print("\n6. no reader is still hard-coded to the old name")
src = open(os.path.join(ROOT, 'MMPSv2.12.py'), encoding='utf-8').read()
code = []
for line in src.split('\n'):
    st = line.lstrip()
    if st.startswith('#'):
        continue
    code.append(line)
code = '\n'.join(code)
hits = [ln for ln in code.split('\n')
        if OLD in ln and 'LEGACY_RESULTS_CSV' not in ln]
check("only the constant mentions it", not hits,
      '; '.join(h.strip()[:60] for h in hits[:3]))

print("\n7. no output folder means no path, not a crash")
check("results_csv_path(None)", app.results_csv_path(None) is None)
check("results_csv_for_writing(None)",
      app.results_csv_for_writing(None) is None)

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
