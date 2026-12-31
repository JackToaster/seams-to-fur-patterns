"""Plain-text helpers for fabrication-output export annotations - font-size
fitting and real-world unit formatting. bpy-free (no mesh/scene data
involved at all, just strings and numbers) so it's directly testable with
plain pytest, matching this project's other geometry modules (see
polygon_offset.py's docstring on why bpy-free modules exist as a category
here).
"""

import math

from . import polygon_offset

_SPOT_GRID = 24

# Rough average glyph width as a fraction of font-size for a generic
# sans-serif font, at the precision an SVG/DXF viewer's default font
# renders text - not exact per-font metrics (nothing here has a font
# rasterizer available), but close enough to reliably prevent the specific
# failure mode this exists for: a label wider than the piece it's printed on.
CHAR_WIDTH_FACTOR = 0.62


def fit_font_size(text, available_width_mm, max_size_mm, min_size_mm):
    """The largest font size in [min_size_mm, max_size_mm] that keeps
    text's estimated rendered width within available_width_mm. Never
    returns below min_size_mm even if that still overflows (a legible-
    but-slightly-wide label beats an illegibly tiny one on a very small
    piece)."""
    if not text or available_width_mm <= 0:
        return max_size_mm
    est_width_at_max = len(text) * max_size_mm * CHAR_WIDTH_FACTOR
    if est_width_at_max <= available_width_mm:
        return max_size_mm
    fitted = available_width_mm / (len(text) * CHAR_WIDTH_FACTOR)
    return max(min_size_mm, min(max_size_mm, fitted))


def clear_spot(boundary, holes, preferred, half_width):
    """Where to center a label of that size on a piece with holes: preferred,
    unless a hole is in the way there. Returns (point, half the width there
    is room for)."""

    def room(point):
        if not polygon_offset.is_inside(point, boundary) or any(polygon_offset.is_inside(point, h) for h in holes):
            return 0.0
        return min(polygon_offset.distance_to_edge(point, loop) for loop in (boundary, *holes))

    if all(
        not polygon_offset.is_inside(preferred, h) and polygon_offset.distance_to_edge(preferred, h) >= half_width
        for h in holes
    ):
        return preferred, half_width
    xs, ys = zip(*boundary)
    best = (0.0, 0.0, preferred)
    for i in range(1, _SPOT_GRID):
        for j in range(1, _SPOT_GRID):
            point = (
                min(xs) + (max(xs) - min(xs)) * i / _SPOT_GRID,
                min(ys) + (max(ys) - min(ys)) * j / _SPOT_GRID,
            )
            best = max(best, (min(room(point), half_width), -math.dist(point, preferred), point))
    return best[2], best[0] or half_width
