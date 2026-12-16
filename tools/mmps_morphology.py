#!/usr/bin/env python3
"""Run MMPS's morphology analyses in Python, with no Fiji.

The implementation lives in `mmps_ij/runner.py`, so that the whole thing
is one importable package and a cluster export can ship it by copying a
single directory. This wrapper is kept because the
`tools/mmps_morphology.py` command appears in the documentation and in
instructions already given out.

    python3 tools/mmps_morphology.py --output-dir "/path/to/Output"
    python3 -m mmps_ij.runner       --output-dir "/path/to/Output"
"""

import os
import sys

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

from mmps_ij.runner import main

if __name__ == '__main__':
    main()
