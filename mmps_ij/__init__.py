"""ImageJ's and SNT's morphology measurements, ported to Python.

One source of truth: MMPS imports this package to compute the ImageJ
columns itself, and the comparison and test scripts under `tools/`
import the same modules, so a change cannot pass the tests and reach the
app in different forms.

    ij_port         box-counting fractal dimension, lacunarity, convex hull
    shape_port      the five Set Measurements shape descriptors
    skeleton_port   Lee thinning and the voxel classification
    skeleton_graph  AnalyzeSkeleton's traversal, pruning and branch lengths
    sholl_port      SNT's Sholl profile, statistics and regressions
    apache_lm       Apache Commons Math's Levenberg-Marquardt optimizer

How far each of these has been checked against a real Fiji run is in
`docs/IMAGEJ_PORT.md`, and `tools/mmps_morphology.py --accuracy` prints
the summary. They are translations of the original source rather than
reimplementations of the published definitions, because the two differ
in detail on nearly every measurement.
"""

__all__ = ['ij_port', 'shape_port', 'skeleton_port', 'skeleton_graph',
           'sholl_port', 'apache_lm']
