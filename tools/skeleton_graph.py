#!/usr/bin/env python3
"""AnalyzeSkeleton's graph traversal, ported from the plugin's source.

`skeleton_port.py` classifies voxels and counts them, which is enough for
the count columns on a skeleton nothing is pruned from. The branch
columns -- `num_branches`, `max_branch_length_um`, `avg_branch_length_um`,
`longest_shortest_path_um`, `total_skeleton_length_um` -- need the walk
that builds the graph, and so do the counts whenever pruning fires. That
walk is here.

It is a translation, not a reimplementation. Several things about it are
surprising and none of them are mistakes:

* A branch's length is NOT the number of voxels in it. It is the sum of
  the calibrated step lengths along it, so a diagonal step contributes
  sqrt(2) pixels, and when a branch ends on a junction GROUP the plugin
  adds a straight-line hop from the entry voxel to the group's first
  voxel on top (visitBranch, line 2243). That hop is not a step along the
  path.

* `getNextUnvisitedVoxel` scans the 3x3x3 neighbourhood and breaks out of
  the INNERMOST loop only, so the assignment is overwritten by every
  later match: the LAST neighbour in scan order wins, not the first.
  Scan order puts x outermost, so the winner is the last of
  (-1,-1) (-1,0) (-1,1) (0,-1) (0,1) (1,-1) (1,0) (1,1) that is lit and
  unvisited. Reading that as "first match" gives a different walk and
  different lengths on any voxel with two unvisited neighbours.

* `pruneEndBranches` decrements the end-point and slab counts but leaves
  `numberOfBranches`, `averageBranchLength` and `maximumBranchLength`
  alone. The branch figures therefore describe the skeleton BEFORE
  pruning while the voxel counts describe it after. That is why Fiji's
  own numbers do not add up to its own skeleton image.

* Triple and quadruple points are counted AFTER pruning, from the tagged
  image, which pruning has zeroed -- but from the unpruned list of
  junction groups. A junction that loses a branch to pruning stops being
  a triple point while remaining a junction.

The entry point is `analyze`. `calibration` is the pixel size in microns.
"""

import numpy as np

END_POINT = 30
JUNCTION = 70
SLAB = 127

# getNextUnvisitedVoxel and friends scan x outermost, y next, and break
# out of the z loop only -- so the LAST match wins. Depth is 1 here, so
# only z == 0 is ever in range.
_SCAN = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
         if not (dx == 0 and dy == 0)]


TREE, BACK, UNDEFINED = 0, 1, -1


class _Vertex(object):
    __slots__ = ('points', 'branches', 'visited', 'visit_order',
                 'predecessor')

    def __init__(self):
        self.points = []
        self.branches = []
        self.visited = False
        self.visit_order = -1
        self.predecessor = None

    def is_vertex_point(self, p):
        return p in self.points


class _Edge(object):
    __slots__ = ('v1', 'v2', 'slabs', 'length', 'type')

    def __init__(self, v1, v2, slabs, length):
        self.v1 = v1
        self.v2 = v2
        self.slabs = slabs
        self.length = length
        self.type = UNDEFINED

    def opposite(self, v):
        return self.v2 if self.v1 is v else self.v1


class _Graph(object):
    def __init__(self):
        self.vertices = []
        self.edges = []
        self.root = None

    def add_vertex(self, v):
        # Graph.addVertex appends; the plugin re-adds junction vertices it
        # already holds. A duplicate only ever adds an all-infinity row to
        # the Warshall matrix, so it is dropped here by identity.
        if not any(x is v for x in self.vertices):
            self.vertices.append(v)

    def add_edge(self, e):
        self.edges.append(e)
        e.v1.branches.append(e)
        if e.v1 is not e.v2:          # a self loop is one branch, not two
            e.v2.branches.append(e)

    def depth_first_search(self):
        """The back edges of the graph: one per loop.

        A translation of `Graph.depthFirstSearch`. It also leaves behind
        what `pruneCycles` then reads: each vertex's visit order and the
        edge it was reached by.
        """
        back_edges = []
        if self.root is None:
            return back_edges
        for v in self.vertices:
            v.visited = False
            v.visit_order = -1
            v.predecessor = None
        for e in self.edges:
            e.type = UNDEFINED
        stack = [self.root]
        visit_order = 0
        while stack:
            u = stack.pop()
            if u.visited:
                continue
            if u.predecessor is not None:
                u.predecessor.type = TREE
            u.visited = True
            u.visit_order = visit_order
            visit_order += 1
            for e in u.branches:
                if e.type == UNDEFINED:
                    ov = e.opposite(u)
                    if not ov.visited:
                        stack.append(ov)
                        ov.predecessor = e
                    else:
                        e.type = BACK
                        back_edges.append(e)
        return back_edges


class _Skeleton(object):
    """One run of AnalyzeSkeleton over one binary image."""

    def __init__(self, skel, calibration):
        self.image = (np.asarray(skel) > 0).copy()
        self.height, self.width = self.image.shape
        self.cal = float(calibration)
        self.visited = np.zeros(self.image.shape, bool)
        self.tagged = np.zeros(self.image.shape, np.uint8)

    # -- pixel access, with the plugin's border conventions ------------

    def _lit(self, x, y):
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return False
        return bool(self.image[y, x])

    def _is_visited(self, x, y):
        # "Out of range voxels are considered as visited."
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return True
        return bool(self.visited[y, x])

    def _tag_of(self, x, y):
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return 0
        return int(self.tagged[y, x])

    def _set_visited(self, p, b=True):
        self.visited[p[1], p[0]] = b

    def _reset_visited(self):
        self.visited[:] = False

    def _is_slab(self, p):
        return p is not None and self._tag_of(p[0], p[1]) == SLAB

    def _is_junction(self, p):
        return p is not None and self._tag_of(p[0], p[1]) == JUNCTION

    def _is_end_point(self, p):
        return p is not None and self._tag_of(p[0], p[1]) == END_POINT

    def _distance(self, p1, p2):
        dx = (p1[0] - p2[0]) * self.cal
        dy = (p1[1] - p2[1]) * self.cal
        return float(np.sqrt(dx * dx + dy * dy))

    # -- neighbour lookups; LAST match in scan order wins --------------

    def _next_unvisited(self, p):
        found = None
        for dx, dy in _SCAN:
            x, y = p[0] + dx, p[1] + dy
            if self._lit(x, y) and not self._is_visited(x, y):
                found = (x, y)
        return found

    def _next_unvisited_junction(self, p):
        found = None
        for dx, dy in _SCAN:
            x, y = p[0] + dx, p[1] + dy
            if (self._lit(x, y) and not self._is_visited(x, y)
                    and self._is_junction((x, y))):
                found = (x, y)
        return found

    def _visited_junction_neighbour(self, p, exclude):
        found = None
        for dx, dy in _SCAN:
            x, y = p[0] + dx, p[1] + dy
            n = (x, y)
            if (self._lit(x, y) and self._is_visited(x, y)
                    and self._is_junction(n)
                    and not (exclude is not None and n in exclude.points)):
                found = n
        return found

    # -- tagImage ------------------------------------------------------

    def _tag_image(self):
        """Classify every lit voxel. Scan order is x outermost, as the
        plugin's is, because it fixes the order of the point lists and so
        the order branches are walked in."""
        s = self.image.astype(np.uint8)
        padded = np.zeros((self.height + 2, self.width + 2), np.uint8)
        padded[1:-1, 1:-1] = s
        n = np.zeros(s.shape, np.int16)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                n += padded[1 + dy:self.height + 1 + dy,
                            1 + dx:self.width + 1 + dx]

        self.tagged[:] = 0
        self.tagged[self.image & (n < 2)] = END_POINT
        self.tagged[self.image & (n > 2)] = JUNCTION
        self.tagged[self.image & (n == 2)] = SLAB

        self.list_of_end_points = []
        self.list_of_junction_voxels = []
        self.list_of_slab_voxels = []
        self.list_of_starting_slab_voxels = []
        xs, ys = np.nonzero(self.image.T)      # .T gives x-outermost order
        for x, y in zip(xs.tolist(), ys.tolist()):
            t = int(self.tagged[y, x])
            if t == END_POINT:
                self.list_of_end_points.append((x, y))
            elif t == JUNCTION:
                self.list_of_junction_voxels.append((x, y))
            else:
                self.list_of_slab_voxels.append((x, y))

    # -- markTrees -----------------------------------------------------

    def _mark_trees(self):
        """Trees are the 8-connected components, numbered in the order the
        plugin reaches them: from end points, then junctions, then slabs."""
        from scipy import ndimage as ndi
        lab, _ = ndi.label(self.image, structure=np.ones((3, 3), bool))

        order = {}
        for p in (self.list_of_end_points + self.list_of_junction_voxels
                  + self.list_of_slab_voxels):
            c = int(lab[p[1], p[0]])
            if c not in order:
                order[c] = len(order) + 1

        # A component reached only through the slab list is a circular
        # tree and its first slab is recorded as the start point.
        seen = set()
        for p in self.list_of_end_points + self.list_of_junction_voxels:
            seen.add(int(lab[p[1], p[0]]))
        for p in self.list_of_slab_voxels:
            c = int(lab[p[1], p[0]])
            if c not in seen:
                seen.add(c)
                self.list_of_starting_slab_voxels.append(p)

        self.tree = np.zeros(self.image.shape, np.int32)
        if order:
            remap = np.zeros(lab.max() + 1, np.int32)
            for c, t in order.items():
                remap[c] = t
            self.tree = remap[lab]
        self.num_of_trees = len(order)

    # -- divideVoxelsByTrees ------------------------------------------

    def _divide_by_trees(self):
        n = self.num_of_trees
        self.end_points_tree = [[] for _ in range(n)]
        self.junction_voxel_tree = [[] for _ in range(n)]
        self.starting_slab_tree = [[] for _ in range(n)]
        for p in self.list_of_end_points:
            self.end_points_tree[self.tree[p[1], p[0]] - 1].append(p)
        for p in self.list_of_junction_voxels:
            self.junction_voxel_tree[self.tree[p[1], p[0]] - 1].append(p)
        for p in self.list_of_starting_slab_voxels:
            self.starting_slab_tree[self.tree[p[1], p[0]] - 1].append(p)

    # -- groupJunctions / fusionNeighborJunction -----------------------

    def _fusion_neighbour_junction(self, start, groups):
        group = [start]
        self._set_visited(start)
        to_revisit = [start]
        nxt = self._next_unvisited_junction(start)
        while nxt is not None or to_revisit:
            if nxt is not None and not self._is_visited(nxt[0], nxt[1]):
                group.append(nxt)
                self._set_visited(nxt)
                to_revisit.append(nxt)
                nxt = self._next_unvisited_junction(nxt)
            else:
                nxt = self._next_unvisited_junction(to_revisit[0])
                if nxt is None:
                    to_revisit.pop(0)
        groups.append(group)

    def _group_junctions(self):
        self._reset_visited()
        self.single_junctions = [[] for _ in range(self.num_of_trees)]
        for t in range(self.num_of_trees):
            for p in self.junction_voxel_tree[t]:
                if not self._is_visited(p[0], p[1]):
                    self._fusion_neighbour_junction(p, self.single_junctions[t])

        self.junction_vertex = []
        for t in range(self.num_of_trees):
            vs = []
            for group in self.single_junctions[t]:
                v = _Vertex()
                v.points.extend(group)
                vs.append(v)
            self.junction_vertex.append(vs)
        self._reset_visited()

    def _find_point_vertex(self, vertices, p):
        for v in vertices:
            if v.is_vertex_point(p):
                return v
        return None

    # -- visitBranch ---------------------------------------------------

    def _visit_branch(self, start, t):
        """Walk from `start` until an end point or junction. Returns the
        branch length; `self.aux_point` and `self.aux_final_vertex` are
        left pointing at where it stopped, as the plugin's fields are."""
        length = 0.0
        self._set_visited(start)
        nxt = self._next_unvisited(start)
        if nxt is None:
            return 0.0

        prev = start
        while nxt is not None and self._is_slab(nxt):
            self.number_of_slabs[t] += 1
            self.slab_list.append(nxt)
            length += self._distance(prev, nxt)
            self._set_visited(nxt)
            prev = nxt
            nxt = self._next_unvisited(prev)

        if nxt is not None:
            length += self._distance(prev, nxt)
            self._set_visited(nxt)
            if self._is_end_point(nxt):
                v = _Vertex()
                v.points.append(nxt)
                self.aux_final_vertex = v
            elif self._is_junction(nxt):
                self.aux_final_vertex = self._find_point_vertex(
                    self.junction_vertex[t], nxt)
                # The straight-line hop onto the junction group's first
                # voxel, so that a graph edge is never shorter than the
                # euclidean distance between its endpoints.
                length += self._distance(self.aux_final_vertex.points[0], nxt)
            self.aux_point = nxt
        else:
            self.aux_point = prev
        return length

    # -- visitSkeleton -------------------------------------------------

    def _visit_skeleton(self, t):
        g = _Graph()
        self.graph[t] = g
        for v in self.junction_vertex[t]:
            g.add_vertex(v)

        branch_length = 0.0
        self.maximum_branch_length[t] = 0.0
        self.number_of_slabs[t] = 0

        # Branches that start at an end point.
        for i, end_coord in enumerate(self.end_points_tree[t]):
            if self._is_visited(end_coord[0], end_coord[1]):
                continue
            v1 = _Vertex()
            v1.points.append(end_coord)
            g.add_vertex(v1)
            if i == 0:
                g.root = v1

            self.slab_list = []
            self.aux_point = None
            self.aux_final_vertex = None
            length = self._visit_branch(end_coord, t)

            if length == 0:
                # A tree of a single voxel next to an already visited
                # junction still counts as a one-voxel branch.
                aux = self._visited_junction_neighbour(end_coord, v1)
                if aux is not None:
                    self.aux_final_vertex = self._find_point_vertex(
                        self.junction_vertex[t], aux)
                    length += self._distance(end_coord, aux)
                    length += self._distance(
                        self.aux_final_vertex.points[0], end_coord)
                    g.add_vertex(self.aux_final_vertex)
                    g.add_edge(_Edge(v1, self.aux_final_vertex,
                                     self.slab_list, length))
                    self.number_of_branches[t] += 1
                    branch_length += length
                continue

            if self._is_slab(self.aux_point):
                aux = self.aux_point
                self.aux_point = self._visited_junction_neighbour(aux, v1)
                self.aux_final_vertex = self._find_point_vertex(
                    self.junction_vertex[t], self.aux_point) \
                    if self.aux_point is not None else None
                if self.aux_point is None:
                    self.aux_final_vertex = v1
                    self.aux_point = aux
                length += self._distance(self.aux_point, aux)
                length += self._distance(
                    self.aux_final_vertex.points[0], self.aux_point)

            g.add_vertex(self.aux_final_vertex)
            g.add_edge(_Edge(v1, self.aux_final_vertex, self.slab_list, length))
            self.number_of_branches[t] += 1
            branch_length += length
            if length > self.maximum_branch_length[t]:
                self.maximum_branch_length[t] = length

        # With no end points at all, the first junction is the root.
        if (not self.end_points_tree[t]) and self.junction_voxel_tree[t]:
            g.root = self.junction_vertex[t][0]

        # Branches that start at a junction.
        for jv in self.junction_vertex[t]:
            for junction_coord in list(jv.points):
                self._set_visited(junction_coord)
                nxt = self._next_unvisited(junction_coord)
                while nxt is not None:
                    if not self._is_junction(nxt):
                        self.slab_list = [nxt]
                        self.number_of_slabs[t] += 1
                        length = self._distance(junction_coord, nxt)
                        self.aux_point = None
                        self.aux_final_vertex = None
                        length += self._visit_branch(nxt, t)

                        if length != 0:
                            if self.aux_point is None:
                                self.aux_point = nxt
                            self.number_of_branches[t] += 1
                            initial_vertex = None
                            for k in self.junction_vertex[t]:
                                if k.is_vertex_point(junction_coord):
                                    initial_vertex = k
                                    break
                            if self._is_slab(self.aux_point):
                                aux = self.aux_point
                                self.aux_point = self._visited_junction_neighbour(
                                    aux, initial_vertex)
                                self.aux_final_vertex = self._find_point_vertex(
                                    self.junction_vertex[t], self.aux_point) \
                                    if self.aux_point is not None else None
                                if self.aux_point is None:
                                    self.aux_final_vertex = initial_vertex
                                    self.aux_point = aux
                                length += self._distance(self.aux_point, aux)
                            if length > self.maximum_branch_length[t]:
                                self.maximum_branch_length[t] = length
                            # The hop onto the junction group's first voxel
                            # is added AFTER the maximum is taken, then the
                            # maximum is taken again -- so it does count,
                            # but the plugin checks twice. Kept as written.
                            length += self._distance(
                                initial_vertex.points[0], junction_coord)
                            g.add_edge(_Edge(initial_vertex,
                                             self.aux_final_vertex,
                                             self.slab_list, length))
                            branch_length += length
                            if length > self.maximum_branch_length[t]:
                                self.maximum_branch_length[t] = length
                    else:
                        self._set_visited(nxt)
                    nxt = self._next_unvisited(junction_coord)

        # A circular tree with no junction and no end point.
        if len(self.starting_slab_tree[t]) == 1:
            start = self.starting_slab_tree[t][0]
            v1 = _Vertex()
            v1.points.append(start)
            g.add_vertex(v1)
            self.slab_list = [start]
            self.number_of_slabs[t] += 1
            self.aux_point = None
            self.aux_final_vertex = None
            length = self._visit_branch(start, t)
            if length != 0:
                self.number_of_branches[t] += 1
                branch_length += length
                if length > self.maximum_branch_length[t]:
                    self.maximum_branch_length[t] = length
            g.add_edge(_Edge(v1, v1, self.slab_list, length))

        if self.number_of_branches[t] == 0:
            return
        self.average_branch_length[t] = (branch_length
                                         / self.number_of_branches[t])

    # -- processSkeleton ----------------------------------------------

    def _process(self):
        self._tag_image()
        self._mark_trees()
        n = self.num_of_trees
        self.number_of_branches = [0] * n
        self.number_of_end_points = [0] * n
        self.number_of_junction_voxels = [0] * n
        self.number_of_junctions = [0] * n
        self.number_of_slabs = [0] * n
        self.number_of_triple_points = [0] * n
        self.number_of_quadruple_points = [0] * n
        self.average_branch_length = [0.0] * n
        self.maximum_branch_length = [0.0] * n
        self.graph = [None] * n
        if n == 0:
            return
        self._divide_by_trees()
        for t in range(n):
            self.number_of_end_points[t] = len(self.end_points_tree[t])
            self.number_of_junction_voxels[t] = len(self.junction_voxel_tree[t])
        self._group_junctions()
        for t in range(n):
            self.number_of_junctions[t] = len(self.single_junctions[t])
        self._reset_visited()
        for t in range(n):
            self._visit_skeleton(t)

    # -- pruneEndBranches(threshold) -----------------------------------

    def _prune_end_branches(self, length_limit):
        """The `double thresholdLength` overload: a vertex with exactly one
        branch loses it when that branch is no longer than the limit. There
        is no end-point test in this variant -- the single-branch test is
        the whole condition."""
        for t in range(self.num_of_trees):
            g = self.graph[t]
            kept = []
            for v in g.vertices:
                if len(v.branches) == 1 and v.branches[0].length <= length_limit:
                    for p in v.points:
                        self.image[p[1], p[0]] = False
                        self.tagged[p[1], p[0]] = 0
                        self.number_of_end_points[t] -= 1
                    branch = v.branches[0]
                    for p in branch.slabs:
                        self.image[p[1], p[0]] = False
                        self.tagged[p[1], p[0]] = 0
                        self.number_of_slabs[t] -= 1
                    g.edges = [e for e in g.edges if e is not branch]
                    opp = branch.opposite(v)
                    for i, e in enumerate(opp.branches):
                        if e is branch:
                            del opp.branches[i]
                            break
                    v.branches.pop(0)
                else:
                    kept.append(v)
            g.vertices = kept

    # -- calculateTripleAndQuadruplePoints -----------------------------

    def _triple_and_quadruple(self):
        for t in range(self.num_of_trees):
            for group in self.single_junctions[t]:
                n_branch = 0
                for p in group:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            tag = self._tag_of(p[0] + dx, p[1] + dy)
                            if tag == SLAB or tag == END_POINT:
                                n_branch += 1
                if n_branch == 3:
                    self.number_of_triple_points[t] += 1
                elif n_branch == 4:
                    self.number_of_quadruple_points[t] += 1

    # -- pruneCycles ----------------------------------------------------

    def _has_cycle(self, t):
        """Whether the tree holds a loop, by the graph's own reckoning."""
        g = self.graph[t]
        if g is None or not g.vertices:
            return False
        return len(g.depth_first_search()) > 0

    def _prune_cycles(self):
        """Break every loop, as `pruneCycles` does in SHORTEST_BRANCH mode.

        A circular tree with no junction loses its one recorded start
        slab. Any other loop is found by depth-first search and broken by
        deleting the MIDDLE slab of its shortest edge -- shortest by slab
        count, not by length. Returns whether anything was removed, which
        is what decides whether the caller re-runs the analysis.

        Note what the plugin does NOT do: end pruning has already run, and
        it removes vertices from the graph without clearing `root`. If the
        root was a pruned end point, the search starts from a vertex with
        no branches left and finds nothing. That is reproduced rather than
        fixed -- it is how the published numbers were produced.
        """
        pruned = False
        for t in range(self.num_of_trees):
            if len(self.starting_slab_tree[t]) == 1:
                p = self.starting_slab_tree[t][0]
                self.image[p[1], p[0]] = False
                pruned = True
                continue
            g = self.graph[t]
            if g is None:
                continue
            for e in g.depth_first_search():
                min_edge = e
                v1, v2 = e.v1, e.v2
                if v1.visit_order < v2.visit_order:
                    final_vertex, backtrack = v1, v2
                else:
                    final_vertex, backtrack = v2, v1
                guard = len(g.edges) + 2
                while backtrack is not final_vertex and guard > 0:
                    guard -= 1
                    pre = backtrack.predecessor
                    if pre is None:
                        break
                    if len(pre.slabs) < len(min_edge.slabs):
                        min_edge = pre
                    backtrack = (pre.v2 if pre.v1 is backtrack else pre.v1)
                if min_edge.slabs:
                    cut = min_edge.slabs[len(min_edge.slabs) // 2]
                else:
                    cut = min_edge.v1.points[0]
                self.image[cut[1], cut[0]] = False
                pruned = True
        return pruned

    # -- warshallAlgorithm ---------------------------------------------

    def _warshall(self, t):
        g = self.graph[t]
        vs = g.vertices
        n = len(vs)
        if n == 1:
            return 0.0
        if n == 0:
            return 0.0
        idx = {}
        for i, v in enumerate(vs):
            idx.setdefault(id(v), i)
        inf = float('inf')
        a = [[inf] * n for _ in range(n)]
        for e in g.edges:
            row = idx.get(id(e.v1))
            col = idx.get(id(e.v2))
            if row is None or col is None:
                continue
            a[row][row] = 0.0
            a[col][col] = 0.0
            a[row][col] = e.length
            a[col][row] = e.length
        for k in range(n):
            ak = a[k]
            for i in range(n):
                aik = a[i][k]
                if aik == inf:
                    continue
                ai = a[i]
                for j in range(n):
                    s = aik + ak[j]
                    if s < ai[j]:
                        ai[j] = s
        best = 0.0
        for i in range(n):
            for j in range(n):
                if a[i][j] > best and a[i][j] != inf:
                    best = a[i][j]
        return best


def analyze(skel, calibration, prune_threshold=1.0, shortest_path=True,
            prune_cycles=True):
    """Run AnalyzeSkeleton over a binary skeleton.

    `prune_threshold` is the limit in calibrated units below which a
    single-branch vertex is pruned. The Fiji script passes Python's `True`
    where the plugin declares `double thresholdLength`, so the value it
    actually runs with is 1.0 micron -- see `docs/IMAGEJ_PORT.md`.
    Pass None to skip pruning.

    `has_cycle` says a loop was found before any pruning. `cycle_pruned`
    says one was actually broken, which then triggers a full re-analysis.
    The two can disagree, and faithfully so: end pruning removes vertices
    from the graph without clearing its `root`, so when the first end
    point's own branch is pruned the search starts from a vertex with no
    branches left and reports no loop. Fiji behaves the same way, and a
    cell in that state still matches it -- the pair is reported so such
    cells can be found, not because they are wrong.
    """
    sk = _Skeleton(skel, calibration)
    sk._process()
    if sk.num_of_trees == 0:
        return {'num_of_trees': 0, 'num_branches': 0, 'num_end_points': 0,
                'num_slab_voxels': 0, 'num_junction_voxels': 0,
                'num_junctions': 0, 'num_triple_points': 0,
                'num_quadruple_points': 0, 'skeleton_pixels': 0,
                'cycle_pruned': False,
                'max_branch_length_um': 0.0,
                'avg_branch_length_um': 0.0,
                'longest_shortest_path_um': 0.0,
                'total_skeleton_length_um': 0.0, 'has_cycle': False}

    had_cycles = any(sk._has_cycle(t) for t in range(sk.num_of_trees))

    # The plugin's order exactly: end branches first, then cycles, and a
    # full re-analysis only if a cycle was actually broken. End pruning is
    # NOT repeated afterwards, so a short terminal branch that cycle
    # pruning creates survives into the results.
    if prune_threshold is not None:
        sk._prune_end_branches(float(prune_threshold))
    cycle_pruned = False
    if prune_cycles and sk._prune_cycles():
        cycle_pruned = True
        sk._reset_visited()
        sk._process()
    sk._triple_and_quadruple()

    lsp = sk._warshall(0) if shortest_path else 0.0

    branches = sk.number_of_branches[0]
    avg = sk.average_branch_length[0]
    total = avg * branches if (avg > 0 and branches > 0) \
        else sk.number_of_slabs[0] * sk.cal

    return {
        'num_of_trees': sk.num_of_trees,
        # Pruning zeroes voxels in the image AnalyzeSkeleton was handed,
        # which is the same stack the Fiji script then counts for
        # skeleton_area_um2 -- so that column describes the PRUNED
        # skeleton even though the TIFF saved beside it does not.
        'skeleton_pixels': int(np.count_nonzero(sk.image)),
        'num_branches': branches,
        'num_junctions': sk.number_of_junctions[0],
        'num_end_points': sk.number_of_end_points[0],
        'num_junction_voxels': sk.number_of_junction_voxels[0],
        'num_slab_voxels': sk.number_of_slabs[0],
        'num_triple_points': sk.number_of_triple_points[0],
        'num_quadruple_points': sk.number_of_quadruple_points[0],
        'max_branch_length_um': sk.maximum_branch_length[0],
        'avg_branch_length_um': avg,
        'longest_shortest_path_um': lsp,
        'total_skeleton_length_um': total,
        'has_cycle': had_cycles,
        'cycle_pruned': cycle_pruned,
        '_skeleton': sk,
    }
