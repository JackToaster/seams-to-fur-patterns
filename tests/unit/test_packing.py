import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "seams_to_fur"))

from export import svg as svg_export
from geometry import export_layout, packing

WIDTH, HEIGHT, SPACING = 863.6, 533.4, 2.0
LEAN = tuple(math.radians(a) for a in (0, 5, -5, 10, -10))


def _blob(seed, radius):
    """A wobbly, often concave outline."""
    rng = np.random.default_rng(seed)
    turn = np.linspace(0.0, 2 * math.pi, 60, endpoint=False)
    r = 1.0 + 0.3 * np.sin(2 * turn + rng.uniform(0, 6)) + 0.2 * np.sin(3 * turn + rng.uniform(0, 6))
    stretch = rng.uniform(0.5, 1.6)
    return [(float(x), float(y)) for x, y in zip(radius * r * np.cos(turn) * stretch, radius * r * np.sin(turn) - 400)]


def _placed(points, placement):
    return packing._rotated(points, placement.angle) + (placement.dx, placement.dy)


def _point_to_edges(points, polygon):
    a, b = polygon, np.roll(polygon, -1, axis=0)
    edge = b - a
    t = np.einsum("pej,ej->pe", points[:, None] - a[None], edge) / np.einsum("ej,ej->e", edge, edge)
    nearest = a[None] + np.clip(t, 0, 1)[..., None] * edge[None]
    return np.linalg.norm(points[:, None] - nearest, axis=2).min()


def _inside(point, polygon):
    a, b = polygon, np.roll(polygon, -1, axis=0)
    crosses = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    a, b = a[crosses], b[crosses]
    return np.count_nonzero(point[0] < a[:, 0] + (point[1] - a[:, 1]) * (b - a)[:, 0] / (b - a)[:, 1]) % 2 == 1


def _gap(p, q):
    """Exact distance between two outlines; 0 if one is inside the other.
    (Outlines that cross have a vertex inside the other for shapes sampled as
    finely as these.)"""
    if any(_inside(v, q) for v in p) or any(_inside(v, p) for v in q):
        return 0.0
    return min(_point_to_edges(p, q), _point_to_edges(q, p))


def _check(shapes, placements, width=WIDTH, height=HEIGHT, spacing=SPACING):
    outlines = [_placed(s.polygons[0], p) for s, p in zip(shapes, placements)]
    for outline in outlines:
        assert outline.min() > -1e-6
        assert (outline.max(axis=0) < (width + 1e-3, height + 1e-3)).all()
    gaps = [
        _gap(outlines[i], outlines[j])
        for i in range(len(shapes))
        for j in range(i)
        if placements[i].sheet == placements[j].sheet
    ]
    assert not gaps or min(gaps) >= spacing - 1e-6, min(gaps)
    return gaps


def test_real_shapes_keep_the_spacing_and_stay_on_the_sheet():
    for seed in range(4):
        shapes = [packing.Shape([_blob(seed * 100 + i, 40 + 12 * (i % 8))], angles=LEAN) for i in range(16)]
        placements = packing.pack(shapes, WIDTH, HEIGHT, SPACING)
        gaps = _check(shapes, placements)
        assert min(gaps) < SPACING + 0.1, "nothing ended up at the asked spacing"
        assert all(p.angle in LEAN for p in placements)
        sheets = {p.sheet for p in placements}
        assert sheets == set(range(len(sheets)))


def test_other_spacings_are_kept_too():
    shapes = [packing.Shape([_blob(i, 60)], angles=LEAN) for i in range(10)]
    for spacing in (0.0, 0.5, 11.0):
        _check(shapes, packing.pack(shapes, WIDTH, HEIGHT, spacing), spacing=spacing)


def test_uses_the_real_shape_not_the_bounding_box():
    # Two right triangles of 0.9 x 0.9 sheet; their boxes can't share one.
    w, h = 0.9 * WIDTH, 0.9 * HEIGHT
    shapes = [packing.Shape([[(0, 0), (w, 0), (0, h)]]), packing.Shape([[(w, h), (0, h), (w, 0)]])]
    placements = packing.pack(shapes, WIDTH, HEIGHT, SPACING)
    assert [p.sheet for p in placements] == [0, 0]


def test_turning_a_piece_can_make_it_fit():
    turn = math.radians(10)
    leaning = [(float(x), float(y)) for x, y in packing._rotated([(0, 0), (860, 0), (860, 500), (0, 500)], turn)]
    upright_only, may_turn = (
        packing.pack([packing.Shape([leaning], angles=angles)], WIDTH, HEIGHT, SPACING)[0] for angles in ((0.0,), LEAN)
    )
    assert upright_only.sheet is None
    assert may_turn.sheet == 0 and may_turn.angle == -turn


def test_a_piece_of_exactly_the_sheet_size_fits():
    shape = packing.Shape([[(0, 0), (WIDTH, 0), (WIDTH, HEIGHT), (0, HEIGHT)]])
    assert packing.pack([shape, shape], WIDTH, HEIGHT, SPACING) == [
        packing.Placement(0, 0.0, 0.0, 0.0),
        packing.Placement(1, 0.0, 0.0, 0.0),
    ]


def test_same_pieces_always_pack_the_same_way():
    shapes = [packing.Shape([_blob(i, 60)], angles=LEAN) for i in range(8)]
    assert packing.pack(shapes, WIDTH, HEIGHT, SPACING) == packing.pack(shapes, WIDTH, HEIGHT, SPACING)


def test_nothing_to_pack():
    assert packing.pack([], WIDTH, HEIGHT, SPACING) == []


def _piece(name, fur_type, points, grain=True):
    points = [(float(x), float(y)) for x, y in points]
    cx, cy = np.mean(points, axis=0)
    return {
        "name": name,
        "fur_type": fur_type,
        "boundary_mm": points,
        "cut_line_mm": None,
        "label_pos_mm": (cx, cy),
        "grainline_mm": ((cx, cy + 10), (cx, cy - 10)) if grain else None,
        "notches_mm": [],
        "seam_labels": [],
    }


def _box(w, h):
    return [(0, 0), (w, 0), (w, h), (0, h)]


def _layout(pieces, **kwargs):
    return export_layout.pack_export_layout(pieces, WIDTH, HEIGHT, SPACING, 10.0, **kwargs)


def test_fur_types_never_share_a_sheet():
    pieces = [_piece(f"Piece {i}", ("Red", "Blue")[i % 2], _box(100, 100)) for i in range(6)]
    ordered, sheets = _layout(pieces)
    assert [s["fur_type"] for s in sheets] == ["Blue", "Red"]
    for sheet in sheets:
        assert {ordered[i]["fur_type"] for i in sheet["pieces"]} == {sheet["fur_type"]}
        x0, y0, x1, y1 = sheet["rect_mm"]
        assert math.isclose(x1 - x0, WIDTH) and math.isclose(y1 - y0, HEIGHT)
        for i in sheet["pieces"]:
            for x, y in ordered[i]["boundary_mm"]:
                assert x0 - 1e-6 <= x <= x1 + 1e-6 and y0 - 1e-6 <= y <= y1 + 1e-6
    assert sorted(i for s in sheets for i in s["pieces"]) == list(range(6))
    assert sheets[0]["rect_mm"][1] > sheets[1]["rect_mm"][3], "sheets overlap"
    assert sheets[0]["label"] == "Blue - sheet 1 of 1"


def test_grain_stays_within_the_allowed_turn():
    pieces = [_piece(f"Piece {i}", "Red", _blob(i, 70)) for i in range(12)]
    ordered, _sheets = _layout(pieces)
    leans = []
    for piece in ordered:
        (sx, sy), (ex, ey) = piece["grainline_mm"]
        leans.append(abs(math.degrees(math.atan2(ex - sx, -(ey - sy)))))
    assert max(leans) <= 10.0 + 1e-6


def test_a_piece_is_not_leaned_for_nothing():
    circle = [(100 * math.cos(a), 100 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 90, endpoint=False)]
    ordered, _sheets = _layout([_piece(f"Piece {i}", "Red", circle) for i in range(5)])
    for piece in ordered:
        (sx, _sy), (ex, _ey) = piece["grainline_mm"]
        assert abs(sx - ex) < 1e-9


def test_allowing_a_lean_never_costs_a_sheet():
    def sheets_used(max_rotation_deg):
        pieces = [_piece(f"Piece {i}", "Red", _blob(i, 90)) for i in range(12)]
        return len(export_layout.pack_export_layout(pieces, WIDTH, HEIGHT, SPACING, max_rotation_deg)[1])

    assert sheets_used(10.0) <= sheets_used(0.0)


def test_only_a_piece_without_grain_can_go_on_its_side():
    tall = _box(100, 800)
    _ordered, sheets = _layout([_piece("Piece 1", "Red", tall, grain=False)])
    assert not sheets[0]["oversize"]
    ordered, sheets = _layout([_piece("Piece 1", "Red", tall), _piece("Piece 2", "Red", _box(50, 50))])
    assert [s["oversize"] for s in sheets] == [False, True]
    assert ordered[sheets[1]["pieces"][0]]["name"] == "Piece 1"
    x0, y0, x1, y1 = sheets[1]["rect_mm"]
    assert math.isclose(x1 - x0, 100) and math.isclose(y1 - y0, 800)


def test_outward_notch_slits_are_kept_clear():
    # A slit out of the middle of the right side, as long as a sheet has
    # room for: nothing may be placed across it.
    pieces = [_piece("Piece 1", "Red", _box(400, 500)), _piece("Piece 2", "Red", _box(400, 500))]
    slits = {"Piece 1": [((400, 250), (500, 250))]}
    _ordered, sheets = _layout(pieces, slits_of=lambda p: slits.get(p["name"], ()))
    assert len(sheets) == 2
    _ordered, sheets = _layout([_piece("Piece 1", "Red", _box(400, 500)), _piece("Piece 2", "Red", _box(400, 500))])
    assert len(sheets) == 1


def test_svg_puts_each_sheet_and_its_pieces_in_one_group():
    pieces = [_piece("Piece 1", "Red", _box(400, 500)), _piece("Piece 2", "Blue", _box(400, 500))]
    ordered, sheets = _layout(pieces)
    doc = svg_export.build_svg(ordered, sheets=sheets)
    for i, sheet in enumerate(sheets):
        body = doc[doc.index(f'<g id="sheet-{i}"') :].split('<g id="sheet-' + str(i + 1))[0]
        assert f'width="{WIDTH:.4f}" height="{HEIGHT:.4f}"' in body
        assert [f'<g id="piece-{j}"' in body for j in range(2)] == [j in sheet["pieces"] for j in range(2)]
    assert "fur-type-groups" not in doc
    assert doc.count("<g ") == doc.count("</g>")
