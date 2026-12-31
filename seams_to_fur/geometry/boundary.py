"""Extracts the ordered edges ("loops") of an open mesh's surface from its
face list. bpy-free - operates on plain vertex/face index lists so it's
usable both from the flatten pipeline and from standalone tests.
"""


class BoundaryError(Exception):
    pass


def boundary_loops(faces):
    """faces: lists of vertex indices (any polygon size), consistently wound.

    Returns every boundary loop (edges used by exactly one face) as an
    ordered list of vertex indices: one for a disk, one more for each hole.
    Each runs in the direction its faces do.
    """
    # A boundary half-edge (a, b) is one whose reverse (b, a) doesn't appear.
    half_edges = {(face[i - 1], face[i]): None for face in faces for i in range(len(face))}
    following = {}
    for a, b in half_edges:
        if (b, a) not in half_edges:
            if a in following:
                raise BoundaryError("The outline touches itself, or some faces point the wrong way")
            following[a] = b
    if not following:
        raise BoundaryError("No boundary edges found - is this a closed (non-disk) mesh?")

    loops = []
    while following:
        start = next(iter(following))
        loop, current = [start], following.pop(start)
        while current != start:
            loop.append(current)
            if current not in following:
                raise BoundaryError("Boundary loop is not closed/simple")
            current = following.pop(current)
        loops.append(loop)
    return loops


def outline_and_holes(faces, points):
    """(outline, [hole, ...]) of a flat piece, as loops of vertex indices.
    points[i] is vertex i's position; only x and y are used."""

    def area(loop):
        return abs(sum(points[a][0] * points[b][1] - points[b][0] * points[a][1] for a, b in zip(loop, loop[1:] + loop[:1])))

    loops = sorted(boundary_loops(faces), key=area, reverse=True)
    return loops[0], loops[1:]
