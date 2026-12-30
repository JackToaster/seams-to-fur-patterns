"""Non-overlapping placement of freshly flattened pattern pieces.

This is NOT a nesting/material-usage optimizer (that's Phase 2+) - it's a
simple deterministic shelf layout so newly baked pieces are visible and
distinct rather than stacked on top of each other, matching Blender-unit
scale (assumes the scene is in meters; pieces are already sized in real
units by the flatten step).
"""

# In meters - callers divide by the scene's unit scale.
MARGIN = 0.02
SHELF_WIDTH = 2.0


def bbox_2d(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def shelf_layout(piece_boundaries, shelf_width=SHELF_WIDTH, margin=MARGIN):
    """piece_boundaries: ordered list of (piece_uuid, [(x, y), ...]) in each
    piece's own local (already-flattened, origin-relative) coordinates.

    Returns dict piece_uuid -> (offset_x, offset_y) to translate that piece
    to a non-overlapping position.
    """
    placements = {}
    cursor_x = 0.0
    cursor_y = 0.0
    shelf_height = 0.0

    for piece_uuid, boundary in piece_boundaries:
        min_x, min_y, max_x, max_y = bbox_2d(boundary)
        width = max_x - min_x
        height = max_y - min_y

        if cursor_x > 0.0 and cursor_x + width > shelf_width:
            cursor_x = 0.0
            cursor_y += shelf_height + margin
            shelf_height = 0.0

        offset_x = cursor_x - min_x
        offset_y = cursor_y - min_y
        placements[piece_uuid] = (offset_x, offset_y)

        cursor_x += width + margin
        shelf_height = max(shelf_height, height)

    return placements


def _overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_new_pieces(piece_boundaries, new_uuids, occupied, shelf_width=SHELF_WIDTH, margin=MARGIN):
    """Offsets for just the pieces in new_uuids, leaving the rest where they
    are. piece_boundaries covers every piece, in order; occupied is the
    (min_x, min_y, max_x, max_y) of each piece already in the scene.

    A new piece gets the slot it would have in a layout of all the pieces,
    or - if something is already there - a row above everything else.
    """
    slots = shelf_layout(piece_boundaries, shelf_width, margin)
    taken = list(occupied)
    placements = {}
    crowded = []
    for piece_uuid, points in piece_boundaries:
        if piece_uuid not in new_uuids:
            continue
        dx, dy = slots[piece_uuid]
        min_x, min_y, max_x, max_y = bbox_2d(points)
        box = (min_x + dx, min_y + dy, max_x + dx, max_y + dy)
        if any(_overlaps(box, other) for other in taken):
            crowded.append((piece_uuid, points))
            continue
        placements[piece_uuid] = (dx, dy)
        taken.append(box)

    if crowded:
        top = max(box[3] for box in taken) + margin
        for piece_uuid, (dx, dy) in shelf_layout(crowded, shelf_width, margin).items():
            placements[piece_uuid] = (dx, dy + top)
    return placements
