"""Holes in a pattern piece: an eye opening, or whatever a closed seam loop
leaves around the piece inside it.

Flattening only works on a disk, so a hole is covered with a flat patch
first, and the patch is thrown away afterwards. BFF would do that by itself,
but with triangles from the hole's center to its edge, which badly distorts
the piece around any hole that isn't roughly round.
"""

import math
from collections import Counter

from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from . import boundary
from .islands import TopologyError

# How much a hole's edge may shrink or grow in the pattern. A bowl with a hole
# in its bottom stays well within this (0.7), a tube as long as it's wide is
# far outside it (0.3): one end would have to become the hole and the
# other the outline.
MIN_HOLE_SCALE = 0.6


def _length(points, loop):
    return sum((Vector(points[a]) - Vector(points[b])).length for a, b in zip(loop, loop[1:] + loop[:1]))


def _sew_darts(verts, loop):
    """A dart that runs off the hole is part of its loop: along one side and
    back along the other, in the same place. Returns the loop without its
    darts, and which vertex to replace by which to close them."""
    loop, merged = list(loop), {}
    i = 0
    while len(loop) > 2 and i < len(loop):
        before, after = loop[i - 1], loop[(i + 1) % len(loop)]
        if before != after and (Vector(verts[before]) - Vector(verts[after])).length < 1e-9:
            merged[after] = before
            tip = loop[i]
            loop = [v for v in loop if v not in (tip, after)]
            i = 0
        else:
            i += 1
    return loop, merged


def find_holes(verts, faces):
    """The loops of vertex indices around the piece's holes; none for a plain
    disk. Raises TopologyError, with the reason for the user, for a piece
    that can't be flattened even with its holes covered.

    Works on the split island, not the raw one, because a cut inside an
    island changes its topology: a tube with one lengthwise seam is a ring
    until the seam's vertices are duplicated, and a disk after.
    """
    used = set()
    edges = Counter()
    for face in faces:
        used.update(face)
        edges.update(frozenset((face[i - 1], face[i])) for i in range(len(face)))

    worst = max(edges.values(), default=0)
    if worst > 2:
        raise TopologyError(
            f"Has a non-manifold edge (shared by {worst} faces) - clean up the mesh before flattening"
        )
    if all(count == 2 for count in edges.values()):
        raise TopologyError(
            "Has no boundary (it wraps around closed, e.g. an un-seamed sphere) - add a seam curve to cut it open"
        )
    # V - E + F is 1 for a disk, and each hole or handle lowers it.
    euler = len(used) - len(edges) + len(faces)
    if euler == 1:
        return []

    try:
        loops = boundary.boundary_loops(faces)
    except boundary.BoundaryError as exc:
        raise TopologyError(f"{exc} - try Mesh > Normals > Recalculate Outside in Edit Mode") from exc
    if euler != 2 - len(loops):
        raise TopologyError("Has a handle, like a mug's - add a seam curve around the handle to cut it open")
    # The longest is the outline.
    holes = sorted(loops, key=lambda loop: _length(verts, loop))[:-1]
    if any(len(_sew_darts(verts, hole)[0]) < 3 for hole in holes):
        raise TopologyError(
            "Has a cut inside it that doesn't reach its edge, so it can't open up - "
            "extend one end of that seam to the edge, make it a closed loop, or delete it"
        )
    return holes


def _patch(verts, loop, edges):
    """Triangles covering loop: between its own points where possible, or
    else to a center point. Returns (triangles, center point or None); a
    triangle refers to the center point as index len(verts)."""
    points = [Vector(verts[i]) for i in loop]
    center = sum(points, Vector((0.0, 0.0, 0.0))) / len(points)
    normal = Vector((0.0, 0.0, 0.0))
    for i, point in enumerate(points):
        normal += (points[i - 1] - center).cross(point - center)
    # The loop runs the way its faces do, and the patch must run opposite.
    if normal.length > 0.0:
        size = max((p - center).length for p in points)
        u = normal.orthogonal().normalized()
        v = normal.normalized().cross(u)
        flat = [Vector(((p - center).dot(u) / size, (p - center).dot(v) / size)) for p in points]
        found, _edges, triangles, sources, *_rest = delaunay_2d_cdt(flat, [], [list(range(len(loop)))], 1, 1e-7, True)
        # Anything else means that the hole overlaps itself seen from above.
        if len(found) == len(loop) and len(triangles) == len(loop) - 2 and all(len(s) == 1 for s in sources):
            patch = [[loop[sources[i][0]] for i in reversed(triangle)] for triangle in triangles]
            sides = Counter(frozenset((t[i - 1], t[i])) for t in patch for i in range(3))
            around = {frozenset((loop[i - 1], loop[i])) for i in range(len(loop))}
            if all(count == 1 if side in around else side not in edges for side, count in sides.items()):
                return patch, None
    return [[loop[i], loop[i - 1], len(verts)] for i in range(len(loop))], tuple(center)


def cover(verts, faces, holes):
    """(verts, faces) of the piece as a disk. Its own faces come first,
    in the same order and with their corners in the same order; that's how to
    find a vertex again, since they get new numbers. Darts that run off a hole
    are closed."""
    verts, faces = list(verts), [list(face) for face in faces]
    loops, replaced = [], {}
    for hole in holes:
        loop, merged = _sew_darts(verts, hole)
        loops.append(loop)
        replaced.update(merged)

    def final(i):
        while i in replaced:
            i = replaced[i]
        return i

    faces = [[final(i) for i in face] for face in faces]
    edges = {frozenset((face[i - 1], face[i])) for face in faces for i in range(len(face))}
    for loop in loops:
        triangles, center = _patch(verts, loop, edges)
        if center is not None:
            verts.append(center)
        faces += triangles
    # BFF returns garbage if there are vertices that no face uses, like the
    # one side of a closed dart.
    used = sorted({i for face in faces for i in face})
    number = {old: new for new, old in enumerate(used)}
    return [verts[i] for i in used], [[number[i] for i in face] for face in faces]


def check_scale(verts, flat_verts, holes):
    """Raises TopologyError if flattening changed the size of a hole so much
    that the pattern would be useless."""
    for hole in holes:
        scale = _length(flat_verts, hole) / max(_length(verts, hole), 1e-12)
        if not MIN_HOLE_SCALE <= scale <= 1.0 / MIN_HOLE_SCALE:
            raise TopologyError(
                f"Is more of a tube than a flat piece with a hole (flattening it would make the opening "
                f"{scale * 100:.0f}% of its real size) - add a seam curve from one opening to the other"
            )


def _best_triangles(points, face, edges):
    """Splits one convex polygon into the triangles whose worst one is as
    good as possible, without using any of edges as a diagonal."""

    def quality(i, j, k):
        a, b, c = points[face[i]], points[face[j]], points[face[k]]
        longest = max((a - b).length_squared, (b - c).length_squared, (c - a).length_squared)
        return (b - a).cross(c - a).length / longest if longest else 0.0

    n = len(face)
    best = {(i, i + 1): (math.inf, []) for i in range(n)}
    for span in range(2, n):
        for i in range(n - span):
            k = i + span
            options = []
            for j in range(i + 1, k):
                left, right = best[i, j], best[j, k]
                options.append((min(quality(i, j, k), left[0], right[0]), left[1] + right[1] + [[face[i], face[j], face[k]]]))
            found = max(options, key=lambda option: option[0])
            if span < n - 1 and frozenset((face[i], face[k])) in edges:
                found = (-1.0, found[1])
            best[i, k] = found
    return best[0, n - 1][1]


def triangulate(verts, faces):
    """faces as triangles, no two of which share more than they should. BFF
    does this by itself too, but doesn't check that a diagonal it picks isn't
    an edge already. It can be, next to a dart that has been closed."""
    points = [Vector(v) for v in verts]
    edges = {frozenset((face[i - 1], face[i])) for face in faces for i in range(len(face))}
    triangles = []
    for face in faces:
        new = _best_triangles(points, face, edges) if len(face) > 3 else [face]
        edges.update(frozenset((t[i - 1], t[i])) for t in new for i in range(3))
        triangles += new
    return triangles
