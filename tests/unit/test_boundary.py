import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "seams_to_fur"))

from geometry import boundary


def test_fan_of_triangles():
    # 4 triangles fanned around a center vertex (4), forming a square disk.
    faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    (loop,) = boundary.boundary_loops(faces)
    assert set(loop) == {0, 1, 2, 3}
    assert 4 not in loop
    assert len(loop) == 4


def test_single_quad():
    faces = [[0, 1, 2, 3]]
    (loop,) = boundary.boundary_loops(faces)
    assert set(loop) == {0, 1, 2, 3}


def test_closed_mesh_has_no_boundary():
    # A tetrahedron (closed, no boundary) - every edge is shared by two
    # faces, so there should be no boundary loop.
    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    with pytest.raises(boundary.BoundaryError):
        boundary.boundary_loops(faces)


def test_ring_has_an_outline_and_a_hole():
    points = [(0, 0), (4, 0), (4, 4), (0, 4), (1, 1), (2, 1), (2, 2), (1, 2)]
    faces = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    outline, holes = boundary.outline_and_holes(faces, points)
    assert set(outline) == {0, 1, 2, 3}
    assert [set(hole) for hole in holes] == [{4, 5, 6, 7}]


def test_inconsistent_winding_is_reported():
    with pytest.raises(boundary.BoundaryError):
        boundary.boundary_loops([[0, 1, 2], [0, 1, 3]])
