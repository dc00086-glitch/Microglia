#!/bin/bash
# ============================================================================
# Build MMPSv2 as a macOS .app bundle using PyInstaller
#
# Prerequisites:
#   pip install pyinstaller PyQt5 numpy scipy scikit-image opencv-python-headless \
#               tifffile Pillow matplotlib scikit-learn joblib
#
# Usage:
#   cd /path/to/Microglia
#   bash build_app.sh
#
# Output:
#   dist/MMPSv2.app    — double-click to run
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "======================================"
echo "  Building MMPSv2.app"
echo "======================================"

# Check for required files
if [ ! -f "MMPSv2.12.py" ]; then
    echo "ERROR: MMPSv2.12.py not found in current directory"
    echo "  Copy it here or run this script from the directory containing it"
    exit 1
fi

# Look for icon
ICON=""
for candidate in \
    "$HOME/Desktop/MMPS.icns" \
    "$HOME/MMPS.icns" \
    "$HOME/Downloads/MMPS.icns" \
    "./MMPS.icns"; do
    if [ -f "$candidate" ]; then
        ICON="$candidate"
        echo "Found icon: $ICON"
        break
    fi
done

if [ -z "$ICON" ]; then
    echo "WARNING: MMPS.icns not found. Building without custom icon."
    echo "  Place MMPS.icns in this directory or on your Desktop to include it."
fi

# Check PyInstaller is installed.
#
# Asking whether the `pyinstaller` COMMAND exists is the wrong question: pip
# installs it under the user's own Python, whose bin directory is often not on
# PATH. That reports it missing, reinstalls it, pip says it is already there,
# and the build then fails at the last line with "command not found". Ask
# whether the MODULE imports instead, and run it the same way.
if ! python3 -c "import PyInstaller" &> /dev/null; then
    echo "PyInstaller not found. Installing..."
    python3 -m pip install pyinstaller
fi

# Check key dependencies are installed.
#
# sklearn and joblib belong in this list: the app bundles two trained models
# and loads them through joblib, so leaving them out builds an app whose ML
# options fail at the moment a user reaches for them.
echo "Checking dependencies..."
python3 -c "
import PyQt5, numpy, scipy, skimage, cv2, tifffile, PIL, matplotlib
import sklearn, joblib
print('All dependencies found (scikit-learn ' + sklearn.__version__ + ')')
" || {
    echo ""
    echo "Missing dependencies. Install with:"
    echo "  pip install PyQt5 numpy scipy scikit-image opencv-python-headless \\"
    echo "              tifffile Pillow matplotlib scikit-learn joblib"
    exit 1
}

# The ported ImageJ measurements must import, and must agree with the ports
# the tests pin. A build whose mmps_ij is broken still launches and simply
# offers no detailed measurements, which is a silent downgrade rather than an
# error -- so check it here, where it is loud.
python3 -c "
import sys
try:
    from mmps_ij import (ij_port, shape_port, skeleton_port,
                         skeleton_graph, sholl_port, runner)
except Exception as e:
    print('  mmps_ij FAILED TO IMPORT: %s: %s' % (type(e).__name__, e))
    print('  The app would build without any of the detailed measurements')
    print('  (skeleton, branching, fractal, Sholl) and say nothing about it.')
    sys.exit(1)
import numpy as np
mask = np.zeros((40, 40), bool)
mask[18:22, 5:35] = True
d = shape_port.shape_descriptors(mask, 0.104)
if not (0.0 < d['mask_solidity'] <= 1.0):
    print('  mmps_ij imported but gives nonsense: solidity %r'
          % d['mask_solidity'])
    sys.exit(1)
print('  mmps_ij loads and measures')
" || exit 1

# Check the models actually load HERE before spending ten minutes bundling
# them. A random-forest pickle does not survive every scikit-learn upgrade --
# it fails inside a Cython constructor with a message that names no model --
# and finding that out from the built app means doing the build twice.
for MODEL in soma_model.joblib mask_qa_model.joblib; do
    if [ -f "$MODEL" ]; then
        python3 -c "
import joblib, sys
try:
    joblib.load('$MODEL')
    print('  $MODEL loads')
except Exception as e:
    print('  $MODEL FAILED TO LOAD: %s: %s' % (type(e).__name__, e))
    print('  The app would bundle a model it cannot read. This is usually a')
    print('  scikit-learn version mismatch: the model was saved by a')
    print('  different version than the one installed here. Either install')
    print('  the version it was trained with, or retrain it.')
    sys.exit(1)
" || exit 1
    else
        echo "  $MODEL not present — that ML option will be unavailable"
    fi
done

# Copy icon to build directory if found elsewhere
if [ -n "$ICON" ] && [ ! -f "MMPS.icns" ]; then
    cp "$ICON" ./MMPS.icns
    echo "Copied icon to build directory"
fi

# Clean previous builds
rm -rf build/MMPSv2 dist/MMPSv2 dist/MMPSv2.app

echo ""
echo "Running PyInstaller..."
echo ""

# Build using the spec file
python3 -m PyInstaller MMPSv2.spec --noconfirm

echo ""
echo "======================================"

if [ -d "dist/MMPSv2.app" ]; then
    APP_SIZE=$(du -sh "dist/MMPSv2.app" | cut -f1)
    echo "  BUILD SUCCESSFUL"
    echo ""
    echo "  App:  dist/MMPSv2.app  ($APP_SIZE)"
    echo ""
    echo "  To run:  open dist/MMPSv2.app"
    echo "  To install: drag dist/MMPSv2.app to /Applications"
    echo ""
    echo "  NOTE: On first launch macOS may block it."
    echo "  Fix: System Settings > Privacy & Security > Open Anyway"
    echo "  Or:  Right-click the app > Open"
    echo "======================================"
else
    echo "  BUILD FAILED"
    echo "  Check the output above for errors"
    echo "======================================"
    exit 1
fi
