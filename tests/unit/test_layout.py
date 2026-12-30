import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "seams_to_fur"))

from geometry import layout  # noqa: E402

SQUARE = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]


def _box(points, offset):
    return tuple(v + offset[i % 2] for i, v in enumerate(layout.bbox_2d(points)))


def test_all_new_matches_shelf_layout():
    boundaries = [(name, SQUARE) for name in "abcdef"]
    assert layout.place_new_pieces(boundaries, set("abcdef"), []) == layout.shelf_layout(boundaries)


def test_reset_piece_returns_to_its_own_free_slot():
    boundaries = [(name, SQUARE) for name in "abc"]
    slots = layout.shelf_layout(boundaries)
    occupied = [_box(SQUARE, slots["a"]), _box(SQUARE, slots["c"])]
    assert layout.place_new_pieces(boundaries, {"b"}, occupied) == {"b": slots["b"]}


def test_new_piece_goes_above_everything_if_its_slot_is_taken():
    boundaries = [(name, SQUARE) for name in "abc"]
    occupied = [(-1.0, -1.0, 3.0, 2.0)]
    placed = layout.place_new_pieces(boundaries, {"b", "c"}, occupied)
    boxes = [_box(SQUARE, placed[name]) for name in "bc"]
    assert all(box[1] > 2.0 for box in boxes)
    assert not layout._overlaps(*boxes)


def test_margin_scales():
    placed = layout.shelf_layout([("a", SQUARE), ("b", SQUARE)], shelf_width=2000.0, margin=20.0)
    assert placed["b"][0] == 20.5
