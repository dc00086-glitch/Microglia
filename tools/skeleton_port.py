#!/usr/bin/env python3
"""Fiji's skeleton analysis in numpy. Built in stages, verified in stages.

Three separate things happen in the Fiji script's skeleton step, and they
fail independently:

1. `Skeletonize (2D/3D)` thins the mask. That plugin implements Lee et
   al. 1994 "based on the ITK version"; scikit-image's
   `skeletonize(method='lee')` implements the same paper from the same
   lineage. Same algorithm on paper -- which is not the same as the same
   output, so `tools/compare_skeleton.py` checks it pixel by pixel
   against the skeleton TIFF the Fiji script saves.

2. `AnalyzeSkeleton_` turns the skeleton into a graph and counts its
   parts. The voxel classification and the junction, triple and
   quadruple counts are here and come straight from the plugin's source.
   They hold only while nothing is pruned, because pruning rewrites them;
   `skeleton_graph.py` has the traversal, the pruning and the branch
   lengths, and is what `compare_skeleton.py` now uses.

3. `Set Measurements` measures the MASK, not the skeleton: perimeter,
   circularity, aspect ratio, roundness, solidity. ImageJ traces its own
   outline polygon for these, the way it did for the convex hull, so
   they need the same treatment and are not done yet.

What is implemented here is implemented from the plugin's source rather
than from the definitions as they are usually written, because the two
differ in detail -- a triple point, for instance, is not a junction with
three branches but a junction GROUP whose voxels have three slab or
end-point neighbours counted with multiplicity.
"""

import numpy as np


def skeletonize_lee(mask):
    """Thin the mask as `Skeletonize (2D/3D)` does.

    Both that plugin and scikit-image's method='lee' implement Lee et
    al. 1994. Verified against the skeleton Fiji saves rather than
    assumed: an earlier claim here that ImageJ used a different algorithm
    was wrong, and the opposite claim deserves the same scepticism.
    """
    from skimage.morphology import skeletonize
    return skeletonize(np.asarray(mask) > 0, method='lee') > 0


def _neighbour_count(skel):
    """Neighbours of every skeleton pixel, 8-connected as the 2D case is."""
    s = skel.astype(np.uint8)
    out = np.zeros(s.shape, np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            out += np.roll(np.roll(s, dy, axis=0), dx, axis=1)
    # Rolling wraps; the plugin treats outside the image as background.
    if out.shape[0] > 1:
        out[0, :] -= s[-1, :] * 0
    return out


def tag(skel):
    """Classify every skeleton pixel, as AnalyzeSkeleton's tagImage does.

    Fewer than two neighbours is an end point, more than two a junction,
    exactly two a slab. Nothing else: a pixel with no neighbours at all
    is an end point, not a category of its own.
    """
    s = np.asarray(skel) > 0
    h, w = s.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = s
    n = np.zeros((h, w), np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            n += padded[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
    end = s & (n < 2)
    junction = s & (n > 2)
    slab = s & (n == 2)
    return end, slab, junction


def _groups(mask):
    """Connected groups of a boolean mask, 8-connected."""
    from scipy import ndimage as ndi
    lab, count = ndi.label(np.asarray(mask),
                           structure=np.ones((3, 3), dtype=bool))
    return lab, count


def counts(skel):
    """The voxel and junction counts the plugin reports.

    `num_junctions` is groups of touching junction pixels, not the number
    of junction pixels -- those are reported separately as
    `num_junction_voxels`.

    A triple point is a junction group whose pixels have exactly three
    slab or end-point neighbours between them, counted with multiplicity:
    a neighbour touching two members of the group counts twice. That is
    what `calculateTripleAndQuadruplePoints` does, and it is not the same
    as "a junction with three branches" however the documentation words
    it.
    """
    end, slab, junction = tag(skel)
    lab, n_junctions = _groups(junction)

    h, w = np.asarray(skel).shape
    pad_slab = np.zeros((h + 2, w + 2), bool)
    pad_slab[1:-1, 1:-1] = slab | end

    triples = quads = 0
    if n_junctions:
        from scipy import ndimage as ndi
        for ys, xs in ((np.array(o[0]), np.array(o[1])) for o in
                       [np.nonzero(lab == g) for g in
                        range(1, n_junctions + 1)]):
            n_branch = 0
            for y, x in zip(ys, xs):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        if pad_slab[y + 1 + dy, x + 1 + dx]:
                            n_branch += 1
            if n_branch == 3:
                triples += 1
            elif n_branch == 4:
                quads += 1

    return {
        'num_end_points': int(end.sum()),
        'num_slab_voxels': int(slab.sum()),
        'num_junction_voxels': int(junction.sum()),
        'num_junctions': int(n_junctions),
        'num_triple_points': int(triples),
        'num_quadruple_points': int(quads),
    }


def skeleton_area(skel, pixel_size):
    """Skeleton pixels as an area, which is what the Fiji script records."""
    return int(np.count_nonzero(skel)) * (pixel_size ** 2)
