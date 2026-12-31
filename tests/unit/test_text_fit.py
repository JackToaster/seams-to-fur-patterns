import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "seams_to_fur"))

from geometry import text_fit


def test_fit_font_size_uses_max_when_text_fits():
    size = text_fit.fit_font_size("A", available_width_mm=100.0, max_size_mm=4.0, min_size_mm=1.5)
    assert size == 4.0


def test_fit_font_size_shrinks_for_long_text_on_a_narrow_piece():
    # Chosen so the fitted size lands strictly between the floor and
    # ceiling - not clamped at min_size_mm (see the floor test below for
    # that case) - so this actually exercises the width-driven formula.
    text = "Piece 3"
    size = text_fit.fit_font_size(text, available_width_mm=15.0, max_size_mm=4.0, min_size_mm=1.5)
    assert 1.5 < size < 4.0
    est_width = len(text) * size * text_fit.CHAR_WIDTH_FACTOR
    assert abs(est_width - 15.0) < 1e-6


def test_fit_font_size_never_goes_below_floor():
    size = text_fit.fit_font_size("Something Quite Long Indeed", available_width_mm=1.0, max_size_mm=4.0, min_size_mm=1.5)
    assert size == 1.5


def test_fit_font_size_empty_text_or_zero_width_returns_max():
    assert text_fit.fit_font_size("", 50.0, 4.0, 1.5) == 4.0
    assert text_fit.fit_font_size("hi", 0.0, 4.0, 1.5) == 4.0


def test_label_moves_off_a_hole_but_only_if_it_has_to():
    square = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    middle = [(40.0, 40.0), (60.0, 40.0), (60.0, 60.0), (40.0, 60.0)]
    corner = [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0)]
    assert text_fit.clear_spot(square, [corner], (50.0, 50.0), 15.0) == ((50.0, 50.0), 15.0)
    (x, y), room = text_fit.clear_spot(square, [middle], (50.0, 50.0), 15.0)
    assert room > 12.0
    assert max(abs(x - 50.0), abs(y - 50.0)) >= 10.0 + room * 0.7
