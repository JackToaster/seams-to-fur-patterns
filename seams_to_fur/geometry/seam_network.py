"""Cuts all of a mesh's seams into it as one network.

A seam is a skeleton (vertices + edges, no faces - see operators.seam_curve).
Its edges are resampled and projected onto the surface exactly the way
geometry.curve_display builds the visible tube, and geometry.mesh_cut then
bisects the mesh's faces along those paths. So the tube and the actual cut
follow the same line by construction. Working edge by edge rather than
tracing chains means any topology works: open paths, loops, branches.

It makes no difference whether seams that meet are one object or several:

- Where paths cross, the later one splits the earlier one's edges and both
  halves stay marked as seam (mesh_cut.SEAM_LAYER).
- Where a path *ends* on another seam, "on" is never exact, and a gap of a
  hair's breadth is enough to leave two pieces joined. Loose ends are
  therefore joined to a nearby seam before anything is cut
  (_join_loose_ends), and both paths go through that same point.

Everything here is in "sized" space: the mesh's local space with its object
scale applied (see operators.cutting), so distances are real distances.
"""

from collections import Counter

import numpy as np
from mathutils import Vector

from . import curve_display, mesh_cut

# How close to another seam, or to the mesh's own open edge, a loose seam end
# must be to count as reaching it - as a fraction of the resample spacing
# (which is 2% of the mesh's size). An end meant to stop short is far further
# away. Seams get more room because both are projected onto the surface,
# which can move them apart where the mesh is coarse, and because two seams
# drawn by hand to meet rarely do so exactly.
SEAM_JOIN_FRACTION = 0.2
BOUNDARY_JOIN_FRACTION = 0.1


class _Path:
    """One skeleton edge, resampled and projected onto the surface."""

    __slots__ = ("points", "nodes", "splits")

    def __init__(self, points, nodes):
        self.points = points
        self.nodes = nodes  # the skeleton vertices at its two ends
        self.splits = []  # [(position along points, point)] where others join

    def pieces(self):
        """The path's points, divided at each split. Only a path's ends are
        guaranteed to become real vertices of the cut."""
        result, start, current = [], 0, []
        for position, point in sorted(self.splits, key=lambda s: s[0]):
            last = int(position)
            current += self.points[start : last + 1] + [point]
            result.append(current)
            start, current = last + 1, [point]
        result.append(current + self.points[start:])
        return result


def cut_seams(bm, skeletons, segment_length, mirror=None, progress=lambda fraction: None):
    """Cuts every skeleton - a (vertices, edges) pair - into bm, marking the
    cut in mesh_cut.SEAM_LAYER. mirror is the (point, normal, merge
    distance) of the mesh's Mirror modifier plane, if it has one. Returns
    the places where a seam couldn't be cut all the way through."""
    mesh_cut.ensure_seam_layer(bm)
    # Built from bm, not from the source object, so it matches a surface
    # that was shelled outward for material thickness.
    bvh = curve_display.build_surface_bvh_from_bmesh(bm)

    paths, node_position = _project(skeletons, bvh, segment_length, mirror)
    loose = _join_loose_ends(paths, node_position, bvh, segment_length * SEAM_JOIN_FRACTION)
    _snap_to_boundary(bm, loose, node_position, segment_length * BOUNDARY_JOIN_FRACTION)

    # One vertex cache for the whole network, so every path through a shared
    # point uses the same vertex.
    vertex_cache = {}
    gaps = []
    for number, path in enumerate(paths):
        progress(number / len(paths))
        path.points[0] = node_position[path.nodes[0]]
        path.points[-1] = node_position[path.nodes[1]]
        for points in path.pieces():
            mesh_cut.cut_path_into_mesh(bm, points, vertex_cache=vertex_cache, gaps=gaps)
    # Splitting a single face leaves the new elements without an index.
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    return gaps


def _project(skeletons, bvh, segment_length, mirror):
    """Every skeleton edge as a _Path, plus {node: position}. The position of
    a skeleton vertex is fixed the first time an edge computes it: computed
    separately per edge, float error at a branch point could give 2-3 nearby
    vertices instead of one shared one, leaving the pieces around it
    connected."""

    def onto_surface(points):
        projected = [bvh.find_nearest(p)[0] or p for p in points]
        # A point exactly on a Mirror modifier's weld is equidistant from
        # both halves, so it would project onto either at random and the cut
        # would zigzag between them instead of following the weld.
        return curve_display.snap_to_mirror_plane(projected, *mirror) if mirror else projected

    paths, node_position = [], {}
    for index, (verts, edges) in enumerate(skeletons):
        for a, b in edges:
            points, _edges = curve_display.resample_edges(verts, [(a, b)], segment_length)
            points = onto_surface(points)
            nodes = ((index, a), (index, b))
            points[0] = node_position.setdefault(nodes[0], points[0])
            points[-1] = node_position.setdefault(nodes[1], points[-1])
            paths.append(_Path(points, nodes))
    return paths, node_position


def _join_loose_ends(paths, node_position, bvh, distance):
    """Moves each loose end that is within distance of another seam onto it,
    and makes that seam go through the same point. Returns the ends that are
    still loose."""
    degree = Counter(node for path in paths for node in path.nodes)
    loose = [node for path in paths for node in path.nodes if degree[node] == 1]
    if not loose:
        return []

    starts = np.array([p for path in paths for p in path.points[:-1]], dtype=np.float64)
    ends = np.array([p for path in paths for p in path.points[1:]], dtype=np.float64)
    owner = np.array([(i, k) for i, path in enumerate(paths) for k in range(len(path.points) - 1)])
    delta = ends - starts
    length_squared = np.maximum((delta**2).sum(axis=1), 1e-24)

    paths_at = {}
    for i, path in enumerate(paths):
        for node in path.nodes:
            paths_at.setdefault(node, []).append(i)

    joined, still_loose = set(), []
    for node in loose:
        if node in joined:
            continue
        position = np.array(node_position[node], dtype=np.float64)
        t = np.clip(((position - starts) * delta).sum(axis=1) / length_squared, 0.0, 1.0)
        gap = np.linalg.norm(starts + delta * t[:, None] - position, axis=1)
        gap[np.isin(owner[:, 0], _paths_leading_from(node, paths, paths_at, distance * 3.0))] = np.inf
        nearest = int(np.argmin(gap))
        if gap[nearest] > distance:
            still_loose.append(node)
            continue

        path = paths[owner[nearest, 0]]
        point = Vector(starts[nearest] + delta[nearest] * t[nearest])
        point = bvh.find_nearest(point)[0] or point
        # Prefer a point that's already there, so that several seams meeting
        # in one place really do meet in one point.
        for other in path.nodes:
            if (node_position[other] - point).length <= distance:
                point = node_position[other]
                joined.add(other)
                break
        else:
            existing = next((p for _at, p in path.splits if (p - point).length <= distance), None)
            if existing is not None:
                point = existing
            else:
                path.splits.append((owner[nearest, 1] + t[nearest], point))
        node_position[node] = point
    return [node for node in still_loose if node not in joined]


def _paths_leading_from(node, paths, paths_at, max_length):
    """The paths that make up the first max_length of the seam ending at
    node: a seam's end is always close to the rest of itself."""
    found, queue = set(), [(node, 0.0)]
    while queue:
        current, travelled = queue.pop()
        for i in paths_at[current]:
            if i in found:
                continue
            found.add(i)
            points = paths[i].points
            length = travelled + sum((b - a).length for a, b in zip(points, points[1:]))
            if length < max_length:
                a, b = paths[i].nodes
                queue.append((b if a == current else a, length))
    return list(found)


def _snap_to_boundary(bm, loose, node_position, distance):
    """Moves loose ends that stop just short of the mesh's own open edge onto
    it. Never applied to interior points, which may merely pass near some
    unrelated part of the boundary."""
    boundary = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in bm.edges if len(e.link_faces) == 1]
    for node in loose:
        node_position[node] = curve_display.snap_point_to_mesh_boundary(node_position[node], boundary, distance)
