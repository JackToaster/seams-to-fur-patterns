"""Per-piece color.

Each piece has one material, shared by every object that shows the piece, so
changing its color is instant everywhere. The source mesh itself is never
colored: a face that a seam runs through belongs to two pieces, and under a
Mirror modifier it only has half of the pieces' faces.
"""

import colorsys

import bpy
from bpy.props import FloatVectorProperty
from bpy.types import Operator

from . import jobs, links, selection, target

# Golden-ratio conjugate: stepping hue by this amount keeps consecutive hues
# maximally spread around the wheel regardless of how many pieces there are
# (unlike hue = i / count, which degenerates for small/odd counts and
# reshuffles every existing piece's color whenever count changes as pieces
# are added/removed later - golden-ratio stepping is stable, each index's
# hue never changes).
_GOLDEN_RATIO_CONJUGATE = 0.618033988749895


def get_or_create_piece_material(piece):
    """One material per piece, keyed by the piece's stable UUID, colored from
    piece.color. Shared by every object that represents this piece (its
    3D preview object and flattened object) so updating the
    color once here propagates everywhere the material is used."""
    mat_name = f"STF Piece {piece.uuid[:8]}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(mat_name)
    color = tuple(piece.color)
    mat.diffuse_color = color
    if mat.use_nodes:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = color
    return mat


def sync_piece_colors(mesh_obj):
    """Brings every piece's material up to date with piece.color. While Auto
    Color is on, the colors themselves are reassigned first, so manual edits
    don't stick - that's the point of the toggle."""
    if mesh_obj.seams_to_fur_auto_color:
        for i, piece in enumerate(mesh_obj.seams_to_fur_pieces):
            hue = (i * _GOLDEN_RATIO_CONJUGATE) % 1.0
            piece.color = (*colorsys.hsv_to_rgb(hue, 0.65, 0.95), 1.0)

    for piece in mesh_obj.seams_to_fur_pieces:
        material = get_or_create_piece_material(piece)
        flat_obj = links.flat_object(mesh_obj, piece)
        if flat_obj is not None:
            flat_obj.color = tuple(piece.color)
            if not flat_obj.data.materials:
                flat_obj.data.materials.append(material)
            elif flat_obj.data.materials[0] is not material:
                flat_obj.data.materials[0] = material


class SEAMS_TO_FUR_OT_sync_piece_colors(Operator):
    """Update the material of every piece's preview and flattened objects to
    the piece's color (and pick the colors first, if Auto is on)"""

    bl_idname = "seams_to_fur.sync_piece_colors"
    bl_label = "Sync Piece Colors"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return not jobs.busy() and obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        sync_piece_colors(mesh_obj)
        self.report({"INFO"}, f"Synced colors for {len(mesh_obj.seams_to_fur_pieces)} piece(s)")
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_apply_swatch_color(Operator):
    """Apply a swatch color to the selected piece(s) - select piece(s)
    first (in the Pieces list, or by selecting their object(s) in the
    viewport - 3D preview or flattened pattern piece), then click a swatch.

    Deliberately a plain execute() operator, not modal/click-drag: an
    earlier version was modal, invoked by clicking a swatch button then
    dragging over pieces in the viewport - but a button click's own invoke
    event belongs to the panel's UI region, not the 3D viewport's WINDOW
    region, so the very first raycast used nonsense region/region_data and
    produced garbage hits; only the drag portion (once the mouse actually
    reached the viewport) worked at all, unreliably. Select-then-apply
    sidesteps region/raycast timing entirely."""

    bl_idname = "seams_to_fur.apply_swatch_color"
    bl_label = "Apply Swatch Color"
    bl_options = {"REGISTER", "UNDO"}

    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0.0, max=1.0)

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return not jobs.busy() and obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        pieces = selection.targets(context, mesh_obj)
        if not pieces:
            self.report(
                {"ERROR"},
                "No piece selected - select a piece in the Pieces list, or select its "
                "3D or flattened object in the viewport, then click a swatch",
            )
            return {"CANCELLED"}

        if getattr(mesh_obj, "seams_to_fur_auto_color", False):
            mesh_obj.seams_to_fur_auto_color = False
        for piece in pieces:
            piece.color = tuple(self.color) + (1.0,)
        sync_piece_colors(mesh_obj)
        self.report({"INFO"}, f"Applied color to {len(pieces)} piece(s)")
        return {"FINISHED"}


_classes = (
    SEAMS_TO_FUR_OT_sync_piece_colors,
    SEAMS_TO_FUR_OT_apply_swatch_color,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
