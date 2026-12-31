"""Which pieces an edit applies to.

Pieces are selected by selecting their object in the viewport; ticking one in
the Pieces list does just that for you. With nothing selected, it's the
active piece of the list. With Mirror Selection on, the counterparts on the
other side of the mesh's Mirror modifier are included.

The panel edits pieces through the edit_... properties, which apply to all of
these. The plain properties (color, fur_length, ...) only ever change one
piece, so scripts aren't affected by what happens to be selected.
"""

import bpy
from bpy.props import BoolProperty, IntProperty
from bpy.types import Operator
from mathutils import Vector

from ..geometry import curve_display
from . import jobs, links, target


def has_mirror(mesh_obj):
    return curve_display.mirror_plane_for(mesh_obj)[2]


# --- Selected ----------------------------------------------------------------


def _viewport_uuids(context, mesh_obj):
    return {
        obj.get(links.PIECE_UUID_PROP) for obj in context.selected_objects if links.source_mesh(obj) == mesh_obj
    }


def selected_uuids(context, mesh_obj):
    """The selected pieces, or else the active one, without mirroring."""
    in_viewport = _viewport_uuids(context, mesh_obj)
    pieces = mesh_obj.seams_to_fur_pieces
    found = {p.uuid for p in pieces if p.uuid in in_viewport or p.selected_in_list}
    if not found and 0 <= mesh_obj.seams_to_fur_active_piece_index < len(pieces):
        found = {pieces[mesh_obj.seams_to_fur_active_piece_index].uuid}
    return found


def select(context, mesh_obj, uuids):
    """Selects exactly these pieces of the mesh. Only one object each: the 3D
    one if it's on screen, or else the flat one."""
    previews = {obj.get(links.PIECE_UUID_PROP): obj for obj in links.preview_objects(mesh_obj)}
    for piece in mesh_obj.seams_to_fur_pieces:
        wanted = piece.uuid in uuids
        done = False
        for obj in (previews.get(piece.uuid), links.flat_object(mesh_obj, piece)):
            if obj is None:
                continue
            try:
                obj.select_set(wanted and not done and obj.visible_get())
            except RuntimeError:  # not in this view layer
                continue
            done = done or obj.select_get()
        # Nothing to select in the viewport, so it's only marked in the list.
        piece.selected_in_list = wanted and not done


def activate(context, mesh_obj, index):
    """What clicking a row of the list does."""
    mesh_obj.seams_to_fur_active_piece_index = index
    if 0 <= index < len(mesh_obj.seams_to_fur_pieces):
        select(context, mesh_obj, {mesh_obj.seams_to_fur_pieces[index].uuid})


def shown_piece(context, mesh_obj):
    """The piece whose settings the panel shows: the active one, unless only
    others are selected. None if there are no pieces."""
    pieces = mesh_obj.seams_to_fur_pieces
    index = mesh_obj.seams_to_fur_active_piece_index
    selected = selected_uuids(context, mesh_obj)
    if 0 <= index < len(pieces) and pieces[index].uuid in selected:
        return pieces[index]
    return next((p for p in pieces if p.uuid in selected), None)


# --- Mirrored ----------------------------------------------------------------

_flat_areas = {}  # (piece uuid, its shape's hash) -> area


def _size(mesh_obj, piece):
    """The side of a square with the piece's area."""
    if piece.area > 0.0:
        return piece.area**0.5
    # Not flattened since areas are recorded.
    key = (piece.uuid, piece.baked_island_hash)
    if key not in _flat_areas:
        flat_obj = links.flat_object(mesh_obj, piece)
        _flat_areas[key] = sum(p.area for p in flat_obj.data.polygons) if flat_obj is not None else 0.0
    return _flat_areas[key] ** 0.5


def partners(mesh_obj):
    """{piece uuid: uuid of its counterpart} for every piece that has one: the
    piece closest to where its reflection is, and closest to its size (a hole
    and the piece in it have the same center). A piece that crosses the mirror
    plane is its own reflection, so it has none."""
    point, normal, found, _merge = curve_display.mirror_plane_for(mesh_obj)
    if not found:
        return {}
    matrix = mesh_obj.matrix_world
    pieces = [(p.uuid, matrix @ Vector(p.sample_point), _size(mesh_obj, p)) for p in mesh_obj.seams_to_fur_pieces]
    unit = sum(matrix.to_scale()) / 3.0
    result = {}
    for uuid, center, size in pieces:
        reflected = center - normal * (2.0 * (center - point).dot(normal))

        def difference(other):
            return (other[1] - reflected).length + abs(other[2] - size) * unit

        best = min(pieces, key=difference)
        if best[0] != uuid and difference(best) <= 0.35 * size * unit:
            result[uuid] = best[0]
    return result


def mirroring(mesh_obj):
    return mesh_obj.seams_to_fur_mirror_selection and has_mirror(mesh_obj)


def with_partners(mesh_obj, uuids):
    if not mirroring(mesh_obj):
        return set(uuids)
    counterpart = partners(mesh_obj)
    return set(uuids) | {counterpart[u] for u in uuids if u in counterpart}


def targets(context, mesh_obj, edited=None):
    """The pieces an edit applies to. edited is the piece it was made on, if
    it was one in particular: that takes the rest of the selection along if
    it's part of it, and is on its own otherwise."""
    uuids = selected_uuids(context, mesh_obj)
    if edited is not None and edited.uuid not in uuids:
        uuids = {edited.uuid}
    uuids = with_partners(mesh_obj, uuids)
    return [p for p in mesh_obj.seams_to_fur_pieces if p.uuid in uuids]


def summary(context, mesh_obj):
    """What edits apply to, in words."""
    selected = selected_uuids(context, mesh_obj)
    everything = with_partners(mesh_obj, selected)
    if len(selected) == 1:
        text = next((p.name for p in mesh_obj.seams_to_fur_pieces if p.uuid in selected), "")
    else:
        text = f"{len(selected)} pieces"
    extra = len(everything) - len(selected)
    return f"{text} + {extra} mirrored" if extra else text


# --- Operators ---------------------------------------------------------------


class SEAMS_TO_FUR_OT_select_piece(Operator):
    """Add this piece to the selection, or take it out. Shift-click selects
    everything from the active piece to this one"""

    bl_idname = "seams_to_fur.select_piece"
    bl_label = "Select Piece"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    index: IntProperty()
    extend_range: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return not jobs.busy() and target.resolve_mesh_obj(context) is not None

    def invoke(self, context, event):
        self.extend_range = event.shift
        return self.execute(context)

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        pieces = mesh_obj.seams_to_fur_pieces
        if not 0 <= self.index < len(pieces):
            return {"CANCELLED"}
        uuids = selected_uuids(context, mesh_obj)
        if self.extend_range:
            first, last = sorted((self.index, mesh_obj.seams_to_fur_active_piece_index))
            uuids |= {p.uuid for p in pieces[max(0, first) : last + 1]}
        else:
            uuids ^= {pieces[self.index].uuid}
        select(context, mesh_obj, uuids)
        if pieces[self.index].uuid in uuids:
            mesh_obj.seams_to_fur_active_piece_index = self.index
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_select_all_pieces(Operator):
    """Select every piece, or only the active one if they all are already"""

    bl_idname = "seams_to_fur.select_all_pieces"
    bl_label = "Select All Pieces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return not jobs.busy() and obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        everything = {p.uuid for p in mesh_obj.seams_to_fur_pieces}
        if selected_uuids(context, mesh_obj) == everything:
            activate(context, mesh_obj, mesh_obj.seams_to_fur_active_piece_index)
        else:
            select(context, mesh_obj, everything)
        return {"FINISHED"}


_classes = (SEAMS_TO_FUR_OT_select_piece, SEAMS_TO_FUR_OT_select_all_pieces)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
