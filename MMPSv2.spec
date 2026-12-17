# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for MMPSv2 (Microglia Morphology Processing Suite)

Usage:
    pyinstaller MMPSv2.spec

Produces: dist/MMPSv2.app (macOS) or dist/MMPSv2/ (Windows/Linux)
"""

import os
import sys

block_cipher = None

# Paths — adjust if your files are elsewhere
SCRIPT = 'MMPSv2.12.py'
ICON = os.path.expanduser('~/Desktop/MMPS.icns')

# Collect extra data files to bundle alongside the executable
datas = []

# Bundle 3DMicroglia.py if it exists (optional 3D module)
if os.path.isfile('3DMicroglia.py'):
    datas.append(('3DMicroglia.py', '.'))

# Bundle the icon file so _get_app_icon() can find it at runtime
if os.path.isfile(ICON):
    datas.append((ICON, '.'))
elif os.path.isfile('MMPS.icns'):
    datas.append(('MMPS.icns', '.'))

# Bundle the trained soma model when one is sitting beside the script. Without
# it the machine-learning outline method is simply unavailable and MMPS falls
# back to the soma-blob detector, so its absence is not fatal.
if os.path.isfile('soma_model.joblib'):
    datas.append(('soma_model.joblib', '.'))
    print('spec: bundling soma_model.joblib')
else:
    print('spec: no soma_model.joblib found — ML outlining will be unavailable')

# Same for the mask-sizing model. Left out of the bundle it is still found in
# Downloads, so a build with it missing works on the machine it was built on
# and quietly loses the feature everywhere else -- the worst way to fail.
if os.path.isfile('mask_qa_model.joblib'):
    datas.append(('mask_qa_model.joblib', '.'))
    print('spec: bundling mask_qa_model.joblib')
else:
    print('spec: no mask_qa_model.joblib found — automatic mask sizing and '
          'the full pipeline will be unavailable')


# The ported ImageJ/SNT measurements. These go in as SOURCE FILES, not only
# as imported modules, for two reasons: the app imports them to measure
# morphology, and the cluster export copies the .py files out of the bundle
# to ship to a cluster. A bundle that held only the compiled form would run
# fine and then refuse to export, which is the sort of failure that shows up
# only on someone else's deadline.
if os.path.isdir('mmps_ij'):
    _n = 0
    for _f in sorted(os.listdir('mmps_ij')):
        if _f.endswith('.py'):
            datas.append((os.path.join('mmps_ij', _f), 'mmps_ij'))
            _n += 1
    print(f"  bundling mmps_ij: {_n} measurement modules")
else:
    print("  WARNING: mmps_ij/ not found -- the app will offer no detailed "
          "measurements")

a = Analysis(
    [SCRIPT],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[
        # the ported measurements, imported by name at start-up
        'mmps_ij',
        'mmps_ij.ij_port',
        'mmps_ij.shape_port',
        'mmps_ij.skeleton_port',
        'mmps_ij.skeleton_graph',
        'mmps_ij.sholl_port',
        'mmps_ij.apache_lm',
        'mmps_ij.runner',
        # scipy.ndimage labels junction groups; skimage does the thinning
        'scipy.ndimage',
        'skimage.morphology',
        # blob_dog proposes soma candidates for the automatic finder
        'skimage.feature',
        # trained soma-outlining model
        'joblib',
        'sklearn',
        'sklearn.ensemble',
        # mask QA is a random forest ...
        'sklearn.ensemble._forest',
        'sklearn.tree',
        'sklearn.tree._tree',
        # ... and soma outlining is gradient boosted, which is a different
        # subpackage entirely. PyInstaller finds neither by itself: both are
        # reached only through the pickle, so nothing in the source imports
        # them and the build looks fine while the model fails to load.
        'sklearn.ensemble._hist_gradient_boosting',
        'sklearn.ensemble._hist_gradient_boosting.gradient_boosting',
        'sklearn.ensemble._hist_gradient_boosting.predictor',
        'sklearn.ensemble._hist_gradient_boosting._predictor',
        'sklearn.ensemble._hist_gradient_boosting.binning',
        'sklearn.ensemble._hist_gradient_boosting._binning',
        'sklearn.ensemble._hist_gradient_boosting.common',
        'sklearn.ensemble._hist_gradient_boosting.grower',
        'sklearn.ensemble._hist_gradient_boosting.splitting',
        'sklearn.ensemble._hist_gradient_boosting.histogram',
        'sklearn.ensemble._hist_gradient_boosting._gradient_boosting',
        'sklearn.utils._typedefs',
        'sklearn.utils._heap',
        'sklearn.utils._sorting',
        'sklearn.utils._vector_sentinel',
        'sklearn.neighbors._partition_nodes',
        'PIL',
        'PIL.Image',
        'PIL.TiffImagePlugin',
        'tifffile',
        'skimage',
        'skimage.restoration',
        'skimage.color',
        'skimage.measure',
        'skimage.segmentation',
        'skimage.filters',
        'skimage.morphology',
        'skimage.feature',
        'scipy',
        'scipy.ndimage',
        'scipy.stats',
        'matplotlib',
        'matplotlib.path',
        'cv2',
        'numpy',
        'PyQt5',
        'PyQt5.QtWidgets',
        'PyQt5.QtCore',
        'PyQt5.QtGui',
        'PyQt5.sip',
        'csv',
        'json',
        'glob',
        'math',
        'multiprocessing',
        'concurrent.futures',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter',
        'matplotlib.backends.backend_tkagg',
        'IPython',
        'jupyter',
        'notebook',
        'pytest',
        'sphinx',
        'docutils',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='MMPSv2',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # No terminal window
    disable_windowed_traceback=False,
    argv_emulation=True,  # macOS: accept file drops
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON if os.path.isfile(ICON) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='MMPSv2',
)

# macOS .app bundle
app = BUNDLE(
    coll,
    name='MMPSv2.app',
    icon=ICON if os.path.isfile(ICON) else None,
    bundle_identifier='com.mmps.microgliaanalysis',
    info_plist={
        'CFBundleName': 'MMPSv2',
        'CFBundleDisplayName': 'MMPSv2 - Microglia Analysis',
        'CFBundleShortVersionString': '2.12',
        'CFBundleVersion': '2.12.0',
        'NSHighResolutionCapable': True,
        'NSRequiresAquaSystemAppearance': False,  # Support dark mode
        'LSMinimumSystemVersion': '10.14.0',
    },
)
