"""The piece list (Object.seams_to_fur_pieces) and how it follows the cut.

sync() is the only thing that adds, removes or renumbers pieces, and only
flattening calls it (or the first preview, when there is no list yet): a
piece that disappears takes its settings and pattern with it, so that must
not happen merely from looking at a half-finished seam.

Whether a piece's pattern is outdated is never stored, only worked out:

- per piece, by comparing the shape it was flattened from with its shape in
  the last sync (is_outdated)
- for the whole mesh, by comparing the cut signature of the last sync with
  the current one (outdated).
"""

import uuid as uuid_mod

from mathutils import Vector

from ..properties import suspend_updates
from . import cutting, links

# Everything about a piece that's kept when the list is rebuilt.
_KEPT = (
    "name",
    "offset_mm",
    "color",
    "grain_direction",
    "grain_anchor",
    "has_grain_direction",
    "fur_length",
    "flat_object",
    "cut_line",
    "error_message",
    "baked_island_hash",
    "selected_in_list",
)


def is_outdated(mesh_obj, piece):
    """True if piece needs flattening, as far as the last sync knew."""
    return (
        not piece.baked_island_hash
        or piece.baked_island_hash != piece.island_hash
        or links.flat_object(mesh_obj, piece) is None
    )


def has_failed(mesh_obj, piece):
    """True if the last attempt to flatten piece didn't work. An allowance
    that doesn't fit is an error too, but leaves a usable pattern."""
    return bool(piece.error_message) and is_outdated(mesh_obj, piece)


def outdated(context, mesh_obj):
    """The pieces whose pattern can't be trusted right now. That's all of
    them if the mesh or a seam changed since the last sync, because which
    ones it affects isn't known without cutting again."""
    pieces = list(mesh_obj.seams_to_fur_pieces)
    if mesh_obj.seams_to_fur_cut_signature != cutting.current_signature(context, mesh_obj):
        return pieces
    return [p for p in pieces if is_outdated(mesh_obj, p)]


def _is_synced(mesh_obj, cut):
    return mesh_obj.seams_to_fur_cut_signature == cut.signature and len(mesh_obj.seams_to_fur_pieces) == len(
        cut.islands
    )


def match_islands(mesh_obj, cut):
    """The UUID of the existing piece each island corresponds to, or None
    for a new one. Changes nothing.

    Matched by nearest centroid, greedily: an island has no identity of its
    own across cuts, since face indices aren't stable with a generative
    modifier in the stack. Good enough for the usual one seam edit at a
    time."""
    pieces = mesh_obj.seams_to_fur_pieces
    if _is_synced(mesh_obj, cut):
        by_id = {p.piece_id: p.uuid for p in pieces}
        return [by_id.get(i) for i in range(len(cut.islands))]

    known = [(p.uuid, Vector(p.sample_point)) for p in pieces if p.uuid]
    candidates = sorted(
        ((Vector(island.centroid) - point).length, i, piece_uuid)
        for i, island in enumerate(cut.islands)
        for piece_uuid, point in known
    )
    matches, used = [None] * len(cut.islands), set()
    for _distance, i, piece_uuid in candidates:
        if matches[i] is None and piece_uuid not in used:
            matches[i] = piece_uuid
            used.add(piece_uuid)
    return matches


def active_uuid(mesh_obj):
    index = mesh_obj.seams_to_fur_active_piece_index
    pieces = mesh_obj.seams_to_fur_pieces
    return pieces[index].uuid if 0 <= index < len(pieces) else None


def _copied(value):
    """Vectors and colors are read as references into the piece."""
    return tuple(value) if hasattr(value, "__len__") and not isinstance(value, str) else value


def sync(mesh_obj, cut):
    """Rebuilds the piece list from cut, keeping the settings of pieces that
    still exist and deleting the generated objects of those that don't."""
    links.ensure_own_identity(mesh_obj)
    if _is_synced(mesh_obj, cut):
        return

    active = active_uuid(mesh_obj)
    flat_objects_before = links.owned_flat_objects(mesh_obj)
    matches = match_islands(mesh_obj, cut)
    # Copied before clearing, which invalidates references to the old items.
    kept = {p.uuid: {name: _copied(getattr(p, name)) for name in _KEPT} for p in mesh_obj.seams_to_fur_pieces}
    used_names = {kept[piece_uuid]["name"] for piece_uuid in matches if piece_uuid}

    with suspend_updates():
        mesh_obj.seams_to_fur_pieces.clear()
        for i, (island, piece_uuid) in enumerate(zip(cut.islands, matches)):
            piece = mesh_obj.seams_to_fur_pieces.add()
            piece.piece_id = i
            piece.uuid = piece_uuid or str(uuid_mod.uuid4())
            piece.sample_point = island.centroid
            piece.island_hash = island.hash
            piece.area = island.area
            if piece_uuid:
                for name, value in kept[piece_uuid].items():
                    setattr(piece, name, value)
            else:
                n = 1
                while f"Piece {n}" in used_names:
                    n += 1
                piece.name = f"Piece {n}"
                used_names.add(piece.name)

    pieces = mesh_obj.seams_to_fur_pieces
    for (a, b), runs in cut.seam_runs.items():
        for run in runs:
            for piece, partner in ((pieces[a], pieces[b]), (pieces[b], pieces[a])):
                entry = piece.seam_partners.add()
                entry.partner_piece_uuid = partner.uuid
                for co in run:
                    entry.points.add().co = co

    links.remove_orphans(mesh_obj, flat_objects_before)
    mesh_obj.seams_to_fur_cut_signature = cut.signature
    for i, piece in enumerate(pieces):
        if piece.uuid == active:
            mesh_obj.seams_to_fur_active_piece_index = i
