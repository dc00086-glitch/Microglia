#!/usr/bin/env python3
"""Pin AnalyzeSkeleton's traversal on shapes whose answers are arguable
on paper and settled in the source.

The real check is `compare_skeleton.py` against a Fiji run -- 8 cells, 11
columns, all exact. This file keeps that result from quietly rotting when
nobody has Fiji to hand, and documents the conventions that were easy to
get wrong, each as a case that fails if the convention is dropped.

    python3 tools/test_skeleton_graph.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
from mmps_ij import skeleton_graph as sg

P = 0.104          # the study's pixel size, microns
SQ2 = float(np.sqrt(2.0))

fails = []


def check(name, got, want, tol=1e-12):
    ok = abs(got - want) <= tol * max(1.0, abs(want))
    if not ok:
        fails.append("%s: got %.12g, want %.12g" % (name, got, want))
    print("  %-52s %-18.10g %s" % (name, got, 'ok' if ok else 'FAIL'))


def grid(rows):
    """A picture to an array. '#' is skeleton, anything else is empty."""
    h = len(rows)
    w = max(len(r) for r in rows)
    a = np.zeros((h, w), bool)
    for y, r in enumerate(rows):
        for x, c in enumerate(r):
            if c == '#':
                a[y, x] = True
    return a


print("\n1. a straight horizontal line of 7 pixels")
# Two end points, five slabs, no junction, one branch six steps long.
r = sg.analyze(grid(['#######']), P, prune_threshold=None)
check("num_end_points", r['num_end_points'], 2)
check("num_slab_voxels", r['num_slab_voxels'], 5)
check("num_junctions", r['num_junctions'], 0)
check("num_branches", r['num_branches'], 1)
check("max_branch_length_um", r['max_branch_length_um'], 6 * P)
check("longest_shortest_path_um", r['longest_shortest_path_um'], 6 * P)

print("\n2. a diagonal line of 5 pixels -- length is not the pixel count")
# Four diagonal steps, each sqrt(2) pixels. Counting voxels would give
# 4 * P; the plugin measures 4 * P * sqrt(2).
r = sg.analyze(grid(['#    ',
                     ' #   ',
                     '  #  ',
                     '   # ',
                     '    #']), P, prune_threshold=None)
check("num_end_points", r['num_end_points'], 2)
check("max_branch_length_um", r['max_branch_length_um'], 4 * P * SQ2)

print("\n3. a T -- three branches off one junction voxel")
r = sg.analyze(grid(['#  #',
                     ' ## ',
                     ' #  ',
                     ' #  ']), P, prune_threshold=None)
check("num_junctions", r['num_junctions'], 1)
check("num_end_points", r['num_end_points'], 3)
check("num_branches", r['num_branches'], 3)
check("num_triple_points", r['num_triple_points'], 1)

print("\n4. a spur on a bar, and where a branch length is measured from")
# Worth walking through, because the obvious reading of this shape is
# wrong in two ways.
#
# First, a single pixel sitting on top of a horizontal bar touches three
# bar pixels, so FOUR voxels end up with more than two neighbours and
# become one junction group: the spur's base and the two bar pixels
# either side of it. There is no "one junction voxel" version of this
# shape to draw.
#
# Second, when a branch lands on a junction group the plugin adds a
# straight-line hop from the voxel it arrived at to the group's FIRST
# voxel (visitBranch line 2243). The group's first voxel here is its
# leftmost, so the left arm arrives at it and pays nothing, while the
# right arm arrives two pixels away and pays 0.208 um. A bar that looks
# symmetric therefore has arms of different measured length -- 0.936 and
# 1.144 um -- and the 1.0 um limit falls between them.
spur = grid(['          #          ',
             '          #          ',
             '#####################'])
loose = sg.analyze(spur, P, prune_threshold=None)
lengths = sorted(e.length for e in loose['_skeleton'].graph[0].edges)
check("shortest terminal branch (the spur)", lengths[0], P + P * SQ2)
check("left arm, hop costs nothing", lengths[1], 0.936)
check("right arm, hop costs two pixels", lengths[2], 1.144)
check("unpruned num_end_points", loose['num_end_points'], 3)

# Pruning at 1.0 um then takes the two branches at or under the limit and
# leaves the one above it, which is the asymmetry made visible.
tight = sg.analyze(spur, P, prune_threshold=1.0)
check("pruned   num_end_points", tight['num_end_points'], 1)
check("branch count is NOT reduced by pruning",
      tight['num_branches'], loose['num_branches'])
check("max branch length is NOT recomputed after pruning",
      tight['max_branch_length_um'], loose['max_branch_length_um'])
check("the junction survives pruning", tight['num_junctions'],
      loose['num_junctions'])

print("\n5. average branch length is the mean over branches")
r = sg.analyze(grid(['#  #',
                     ' ## ',
                     ' #  ',
                     ' #  ']), P, prune_threshold=None)
check("total = avg * branches",
      r['total_skeleton_length_um'],
      r['avg_branch_length_um'] * r['num_branches'])

print("\n6. a loop is found, broken, and the analysis re-run")
# A rectangular ring is NOT a plain cycle, which is the trap here. The
# pixel beside each corner sees three neighbours -- its two along the
# edge plus the corner's diagonal -- so all four corners sit next to
# junctions. The graph comes out with four junction vertices and eight
# edges, four of them self loops, and the depth-first search returns five
# back edges rather than one. AnalyzeSkeleton then deletes the middle
# slab of each, so five voxels go, not one, and the ring falls into
# pieces. That is Fiji's behaviour, not an artefact of this port.
ring = grid(['######',
             '#    #',
             '#    #',
             '#    #',
             '#    #',
             '######'])
found = sg.analyze(ring, P, prune_threshold=None, prune_cycles=False)
check("loop detected", 1.0 if found['has_cycle'] else 0.0, 1.0)
check("five back edges, one per corner self loop plus the ring",
      len(found['_skeleton'].graph[0].depth_first_search()), 5)
opened = sg.analyze(ring, P, prune_threshold=None, prune_cycles=True)
check("loop broken", 1.0 if opened['cycle_pruned'] else 0.0, 1.0)
check("one voxel removed per back edge", opened['skeleton_pixels'],
      int(ring.sum()) - 5)
check("nothing loops any more",
      1.0 if sg.analyze(opened['_skeleton'].image, P, prune_threshold=None,
                        prune_cycles=False)['has_cycle'] else 0.0, 0.0)

print("\n6b. a figure of eight has two loops, and both are broken")
eight = grid(['#######',
              '#     #',
              '#######',
              '#     #',
              '#######'])
r8 = sg.analyze(eight, P, prune_threshold=None, prune_cycles=True)
check("cycle_pruned", 1.0 if r8['cycle_pruned'] else 0.0, 1.0)
check("no loop survives",
      1.0 if sg.analyze(
          r8['_skeleton'].image, P,
          prune_threshold=None, prune_cycles=False)['has_cycle'] else 0.0,
      0.0)

print("\n6c. end pruning can hide a loop from the search, as it does in Fiji")
# The graph's root is the first end point. End pruning removes that
# vertex but leaves `root` pointing at it, so the depth-first search
# starts somewhere with no branches and reports nothing. The loop
# survives. This is reproduced deliberately: Fiji does it too, so a cell
# in this state still matches Fiji.
tailed = grid(['######   ',
               '#    #   ',
               '#    #   ',
               '#    #   ',
               '######   ',
               '   #     ',
               '   #     ',
               '   #     '])
hidden = sg.analyze(tailed, P, prune_threshold=1.0, prune_cycles=True)
check("loop still reported as present",
      1.0 if hidden['has_cycle'] else 0.0, 1.0)
check("but not broken, because the root was pruned",
      1.0 if hidden['cycle_pruned'] else 0.0, 0.0)
# With no end pruning the root survives and the loop is broken normally.
shown = sg.analyze(tailed, P, prune_threshold=None, prune_cycles=True)
check("broken once end pruning is off",
      1.0 if shown['cycle_pruned'] else 0.0, 1.0)

print("\n7. two separate lines are two trees")
r = sg.analyze(grid(['####    ',
                     '        ',
                     '    ####']), P, prune_threshold=None)
check("num_of_trees", r['num_of_trees'], 2)

print("\n8. an empty image does not raise")
r = sg.analyze(np.zeros((5, 5), bool), P)
check("num_of_trees", r['num_of_trees'], 0)
check("num_branches", r['num_branches'], 0)

print("\n" + "=" * 72)
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("   " + f)
    sys.exit(1)
print("all checks pass")
