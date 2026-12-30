"""Maps points and directions on a curved piece to its flattened pattern.

Each vertex of a flattened piece remembers where it was on the curved
surface (the ORIGINAL_POSITION attribute), so every flat triangle has a
known counterpart in 3D. Grain directions, notches, seam labels and the fur
preview all go through this correspondence.
"""

from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

# On a flat piece's mesh, per vertex: its position in the source mesh's
# local space.
ORIGINAL_POSITION = "seams_to_fur_orig_co"

_MIN_DETERMINANT = 1e-16


class FlatMap:
    """The correspondence for one flattened piece, by way of a BVH over its
    triangles at their *original* 3D positions. Building it isn't free, so
    keep it for repeated queries."""

    def __init__(self, original, flat, triangles):
        self._original = original
        self._flat = flat
        self._triangles = triangles
        self._bvh = BVHTree.FromPolygons(original, triangles, all_triangles=True)

    @classmethod
    def from_mesh(cls, flat_mesh):
        """None if flat_mesh has no usable correspondence.

        BFF's *output* isn't guaranteed to stay triangulated even though its
        input always is (confirmed empirically: quads and the occasional
        pentagon do show up), so larger faces are triangulated here. Properly
        ear-clipped, not fanned from vertex 0: fanning a poorly-shaped n-gon
        can produce zero-area triangles that can't be mapped through."""
        attribute = flat_mesh.attributes.get(ORIGINAL_POSITION)
        if attribute is None or not flat_mesh.polygons:
            return None
        original = [Vector(item.vector) for item in attribute.data]
        triangles = []
        for polygon in flat_mesh.polygons:
            verts = tuple(polygon.vertices)
            if len(verts) == 3:
                triangles.append(verts)
            elif len(verts) > 3:
                for triangle in tessellate_polygon([[original[v] for v in verts]]):
                    triangles.append(tuple(verts[i] for i in triangle))
        return cls(original, [v.co.copy() for v in flat_mesh.vertices], triangles)

    def _nearest(self, point):
        """(hit point, 3D corners, flat corners) of the nearest triangle."""
        hit, _normal, index, _distance = self._bvh.find_nearest(point)
        if hit is None:
            return None
        corners = self._triangles[index]
        return hit, [self._original[i] for i in corners], [self._flat[i] for i in corners]

    @staticmethod
    def _in_edge_basis(vector, p):
        """vector's coordinates along the edges p0->p1 and p0->p2, or None if
        the triangle has no area."""
        e1, e2 = p[1] - p[0], p[2] - p[0]
        d00, d01, d11 = e1.dot(e1), e1.dot(e2), e2.dot(e2)
        determinant = d00 * d11 - d01 * d01
        if abs(determinant) < _MIN_DETERMINANT:
            return None
        r1, r2 = vector.dot(e1), vector.dot(e2)
        return (d11 * r1 - d01 * r2) / determinant, (d00 * r2 - d01 * r1) / determinant

    def point(self, point):
        """The flat position of a 3D point on the piece, or None."""
        nearest = self._nearest(point)
        if nearest is None:
            return None
        hit, p, q = nearest
        weights = self._in_edge_basis(hit - p[0], p)
        if weights is None:
            # A sliver can't be interpolated across, but its nearest corner
            # is still a perfectly good point on the piece.
            return min(zip(p, q), key=lambda pair: (hit - pair[0]).length_squared)[1].copy()
        return q[0] + (q[1] - q[0]) * weights[0] + (q[2] - q[0]) * weights[1]

    def direction(self, anchor, direction):
        """(flat position, flat unit direction) of a tangent direction at a
        3D point, or None. Carries the direction through the nearest
        triangle's own 3D->2D map, which is what flattening did to
        everything in that triangle."""
        nearest = self._nearest(anchor)
        if nearest is None:
            return None
        hit, p, q = nearest
        weights = self._in_edge_basis(hit - p[0], p)
        along = self._in_edge_basis(direction, p)
        if weights is None or along is None:
            return None
        e1, e2 = q[1] - q[0], q[2] - q[0]
        flat_direction = e1 * along[0] + e2 * along[1]
        if flat_direction.length < 1e-9:
            return None
        return q[0] + e1 * weights[0] + e2 * weights[1], flat_direction.normalized()
