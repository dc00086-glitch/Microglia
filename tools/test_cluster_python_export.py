#!/usr/bin/env python3
"""The Python cluster export, actually exercised rather than eyeballed.

Generating a shell script is easy to get subtly wrong: a stray quote, a
module that is not on the path once the job starts, an array range off by
one. The Fiji route had exactly this class of bug twice. So this builds
the script MMPS would write, checks the shell can parse it, copies the
package the way the export does, and then runs the bundle on real masks
from the copy -- which is the part that proves `python3 -m mmps_ij.runner`
works from a directory that holds nothing but the export.

    python3 tools/test_cluster_python_export.py
"""

import importlib.util
import os
import shutil
import subprocess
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


# Find whichever class carries the generator.
builder = None
for _name in dir(app):
    obj = getattr(app, _name)
    if isinstance(obj, type) and hasattr(obj, '_build_python_cluster_sbatch'):
        builder = obj._build_python_cluster_sbatch
        break

print("\n1. the generator exists and produces a script")
check("found _build_python_cluster_sbatch", builder is not None)
if builder is None:
    sys.exit(1)

IMAGES = ['YR_7-1_3d_NL-1__Slice_1', 'ImageProcessing.FastMaxProjectionFilter']
script = builder(
    None, 'python3', ['skeleton', 'fractal', 'sholl'], 0.104, 0.0, True, 4,
    IMAGES, 'comm_small_day', '24:00:00', '8G', '4', 'mmps_morphology',
    'module load lang/python/cpython_3.11.3_gcc122')
check("script is non-trivial", len(script) > 400, '%d chars' % len(script))

print("\n2. the shell can parse it")
with tempfile.TemporaryDirectory() as td:
    sp = os.path.join(td, 'run_morphology.sh')
    with open(sp, 'w') as f:
        f.write(script)
    r = subprocess.run(['bash', '-n', sp], capture_output=True, text=True)
    check("bash -n accepts it", r.returncode == 0,
          (r.stderr or '').strip()[:200])

    # Refusing to run with no argument is part of the contract: the job
    # would otherwise write into whatever directory it started in.
    r = subprocess.run(['bash', sp], capture_output=True, text=True)
    check("refuses to run without an Output folder", r.returncode == 2,
          'exit %d' % r.returncode)
    r = subprocess.run(['bash', sp, td], capture_output=True, text=True)
    check("refuses a folder with no masks/", r.returncode == 2,
          'exit %d' % r.returncode)

print("\n3. the array range covers every image and no more")
check("array is 0-%d for %d images" % (len(IMAGES) - 1, len(IMAGES)),
      ('#SBATCH --array=0-%d' % (len(IMAGES) - 1)) in script)
for name in IMAGES:
    check("image listed: %s" % name[:34], ('"%s"' % name) in script)

print("\n4. the settings reached the command line")
for want in ('--pixel-size 0.104', '--sholl-step 0.0',
             '--analyses skeleton,fractal,sholl', '--jobs 4',
             '--largest-only', '-m mmps_ij.runner'):
    check("carries %s" % want, want in script)
no_largest = builder(None, 'python3', ['skeleton'], 0.2, 1.0, False, 2,
                     IMAGES, 'p', '1:00:00', '4G', '2', 'j', '')
check("largest-only is absent when not asked for",
      '--largest-only' not in no_largest)
check("a single analysis is passed alone",
      '--analyses skeleton\n' in no_largest or
      '--analyses skeleton ' in no_largest or
      no_largest.rstrip().endswith('--analyses skeleton'))

print("\n5. the copied bundle runs on real masks, from the copy alone")
masks = os.path.join(ROOT, 'tools', '_fixture_masks')
fixture = os.environ.get('MMPS_TEST_OUTPUT')
if not fixture:
    print("  (set MMPS_TEST_OUTPUT to an Output folder to run this part)")
else:
    with tempfile.TemporaryDirectory() as td:
        # Exactly what the export does: copy the .py files, nothing else.
        dest = os.path.join(td, 'mmps_ij')
        os.makedirs(dest)
        src = os.path.dirname(os.path.abspath(
            __import__('mmps_ij').__file__))
        n = 0
        for name in sorted(os.listdir(src)):
            if name.endswith('.py'):
                shutil.copy2(os.path.join(src, name),
                             os.path.join(dest, name))
                n += 1
        check("copied %d modules" % n, n >= 6)
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)       # prove it needs nothing else
        r = subprocess.run(
            [sys.executable, '-m', 'mmps_ij.runner', '--output-dir', fixture,
             '--analyses', 'skeleton', '--jobs', '2'],
            cwd=td, capture_output=True, text=True, env=env, timeout=1800)
        check("the bundle ran from its own directory", r.returncode == 0,
              (r.stderr or r.stdout or '').strip()[-300:])
        check("it reported cells analysed", 'cells analysed' in r.stdout,
              r.stdout.strip()[-200:])

print("\n" + "=" * 74)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
