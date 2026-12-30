"""The 3D preview: every pattern piece as its own object, still in its curved
shape and in place on the model, made from the same cut that gets flattened.

There is one set of objects per source mesh and several ways to look at it:

  - COLOR: each piece in its own color, showing how the mesh got divided.
  - DISTORTION: how much flattening stretches or compresses the surface.
  - FUR: hair particles following the grain, in the piece's color.

The objects occupy the same space as the source mesh, so that (and its seam
tubes) is hidden while the preview is shown.

Showing a preview never changes the piece list. Until the next flatten,
parts of the mesh that aren't in it yet are shown in gray.
"""

import bpy
from bpy.props import EnumProperty, IntProperty
from bpy.types import Operator

from ..geometry.islands import TopologyError
from . import color, cutting, distortion, fur, links, pieces, target
from .links import ISLAND_HASH_PROP, PIECE_UUID_PROP, PREVIEW_COLLECTION_PREFIX, PREVIEW_SIGNATURE_PROP

MODES = {
    "COLOR": ("Color", "Show each piece in its own color"),
    "DISTORTION": (
        "Distortion",
        "Show how much flattening stretches or compresses each piece. Needs flattened pieces",
    ),
    "FUR": ("Fur", "Show fur following each piece's grain direction, length and color"),
}
MODE_ITEMS = [(mode, label, description) for mode, (label, description) in MODES.items()]

_NEUTRAL_MATERIAL = "STF No Data"
_NEUTRAL_COLOR = (0.35, 0.35, 0.35, 1.0)


def _collection(mesh_obj):
    return links.get_collection(PREVIEW_COLLECTION_PREFIX, mesh_obj)


def is_built(mesh_obj):
    return bool(links.preview_objects(mesh_obj))


def is_visible(mesh_obj):
    return is_built(mesh_obj) and not _collection(mesh_obj).hide_viewport


def is_stale(mesh_obj, signature):
    """True if the preview doesn't show the cut that signature stands for."""
    coll = _collection(mesh_obj)
    if coll is None or coll.get(PREVIEW_SIGNATURE_PROP) != signature:
        return True
    shown = {obj.get(PIECE_UUID_PROP) for obj in links.preview_objects(mesh_obj)}
    return shown != {piece.uuid for piece in mesh_obj.seams_to_fur_pieces}


def _set_hidden(obj, hidden):
    try:
        obj.hide_set(hidden)
    except RuntimeError:  # not in the current view layer
        pass


def _set_visible(mesh_obj, visible):
    coll = _collection(mesh_obj)
    if coll is not None:
        coll.hide_viewport = not visible
    _set_hidden(mesh_obj, visible)
    for curve_obj in links.find_seam_curves(mesh_obj):
        tube_obj = links.tube_for(curve_obj)
        if tube_obj is not None:
            _set_hidden(tube_obj, visible)


def _build_pieces(context, mesh_obj, cut):
    """Brings the piece objects in line with cut. Objects whose shape hasn't
    changed are left as they are, along with any fur on them."""
    coll = links.get_or_create_collection(context, PREVIEW_COLLECTION_PREFIX, mesh_obj)
    by_uuid = {piece.uuid: piece for piece in mesh_obj.seams_to_fur_pieces}
    current, reshaped = set(), []
    for island, piece_uuid in zip(cut.islands, pieces.match_islands(mesh_obj, cut)):
        piece = by_uuid.get(piece_uuid)
        name = f"{mesh_obj.name}.{piece.name if piece is not None else 'New'}.sliced"  # what scripts look for
        obj = links.preview_object(mesh_obj, piece) if piece is not None else None
        if obj is None:
            obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
            coll.objects.link(obj)
            links.tag(obj, mesh_obj, piece)
        obj.name = name
        current.add(obj)
        if obj.get(ISLAND_HASH_PROP) == island.hash:
            continue
        verts, faces = cut.local_geometry(island)
        obj.data.clear_geometry()
        obj.data.from_pydata(verts, [], faces)
        obj.data.update()
        obj[ISLAND_HASH_PROP] = island.hash
        if piece is not None:
            reshaped.append(piece)
    for obj in links.preview_objects(mesh_obj):
        if obj not in current:
            bpy.data.objects.remove(obj, do_unlink=True)
    coll[PREVIEW_SIGNATURE_PROP] = cut.signature
    return reshaped


def _neutral_material():
    material = bpy.data.materials.get(_NEUTRAL_MATERIAL)
    if material is None:
        material = bpy.data.materials.new(_NEUTRAL_MATERIAL)
        material.diffuse_color = _NEUTRAL_COLOR
    return material


def _apply_materials(mesh_obj, mode):
    """Gives every piece object the material for mode. Returns the names of
    the pieces there was nothing to show for."""
    by_uuid = {piece.uuid: piece for piece in mesh_obj.seams_to_fur_pieces}
    missing = []
    for obj in links.preview_objects(mesh_obj):
        piece = by_uuid.get(obj.get(PIECE_UUID_PROP))
        if piece is None:
            material = _neutral_material()
        elif mode != "DISTORTION":
            material = color.get_or_create_piece_material(piece)
        elif distortion.write_attribute(mesh_obj, piece, obj):
            material = distortion.get_or_create_material()
        else:
            material = _neutral_material()
            missing.append(piece.name)
        # Slot 0 is the surface. Fur has a slot of its own.
        if obj.data.materials:
            obj.data.materials[0] = material
        else:
            obj.data.materials.append(material)
    return missing


def show_pieces(context, mesh_obj, mode=None, fur_density=None):
    """Shows the preview, bringing it up to date first. Without a mode it
    stays in the one it's in. Returns a list of warnings. Raises
    TopologyError if the mesh can't be cut."""
    warnings, reshaped = [], []
    if not is_built(mesh_obj) or is_stale(mesh_obj, cutting.current_signature(context, mesh_obj)):
        cut = cutting.get_cut(context, mesh_obj)
        if not mesh_obj.seams_to_fur_pieces:
            pieces.sync(mesh_obj, cut)  # nothing to lose yet
        links.ensure_own_identity(mesh_obj)
        reshaped = _build_pieces(context, mesh_obj, cut)
        new = sum(PIECE_UUID_PROP not in obj for obj in links.preview_objects(mesh_obj))
        if new:
            warnings.append(f"{new} new piece(s) shown in gray - run Flatten All to add them to the list")
    for obj in links.preview_objects(mesh_obj):
        obj.matrix_world = mesh_obj.matrix_world

    apply_fur = mode == "FUR"
    if mode is not None:
        mesh_obj.seams_to_fur_preview_mode = mode
    mode = mesh_obj.seams_to_fur_preview_mode
    missing = _apply_materials(mesh_obj, mode)
    if missing:
        warnings.append(f"No distortion for {', '.join(missing)} - run Flatten All first")
    _set_visible(mesh_obj, True)
    # Before touching the fur, which is measured as Blender evaluates it.
    fur.set_visible(mesh_obj, mode == "FUR")
    if apply_fur:
        fur.apply(context, mesh_obj, fur_density)
    elif mode == "FUR":
        for piece in reshaped:  # rebuilding wiped what the fur grows by
            fur.refresh_piece_fur_full(context, mesh_obj, piece)
    return warnings


def refresh_after_flatten(context, mesh_obj):
    """Brings a preview that's on screen in line with the pieces that were
    just flattened. Not if the mesh changed again meanwhile: that would take
    another cut, so it's left for the user to ask for."""
    if is_visible(mesh_obj) and cutting.current_signature(context, mesh_obj) == mesh_obj.seams_to_fur_cut_signature:
        show_pieces(context, mesh_obj)


class SEAMS_TO_FUR_OT_show_preview(Operator):
    """Show the pattern pieces in 3D, in place of the mesh. Cuts the mesh
    again only if it or its seams changed"""

    bl_idname = "seams_to_fur.show_preview"
    bl_label = "Show 3D Preview"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(name="Mode", items=MODE_ITEMS)
    fur_density: IntProperty(
        name="Fur Density", description="Number of hairs over the whole mesh", default=4000, min=10, soft_max=40000
    )

    @classmethod
    def poll(cls, context):
        return target.resolve_mesh_obj(context) is not None

    @classmethod
    def description(cls, context, properties):
        return MODES[properties.mode][1]

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        try:
            warnings = show_pieces(context, mesh_obj, self.mode, self.fur_density)
        except TopologyError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for warning in warnings:
            self.report({"WARNING"}, warning)
        if self.mode == "FUR":
            self.report({"INFO"}, "Fur applied - switch to Material Preview/Rendered shading to see strands")
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_toggle_preview(Operator):
    """Switch between the 3D preview and the mesh, without updating anything"""

    bl_idname = "seams_to_fur.toggle_preview"
    bl_label = "Toggle 3D Preview"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        mesh_obj = target.resolve_mesh_obj(context)
        return mesh_obj is not None and is_built(mesh_obj)

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        _set_visible(mesh_obj, not is_visible(mesh_obj))
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_clear_preview(Operator):
    """Delete the 3D preview, including its fur"""

    bl_idname = "seams_to_fur.clear_preview"
    bl_label = "Clear 3D Preview"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        mesh_obj = target.resolve_mesh_obj(context)
        return mesh_obj is not None and is_built(mesh_obj)

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        _set_visible(mesh_obj, False)
        links.remove_preview(mesh_obj)
        if target.view_layer_active(context) is None:
            context.view_layer.objects.active = mesh_obj
        return {"FINISHED"}


_classes = (
    SEAMS_TO_FUR_OT_show_preview,
    SEAMS_TO_FUR_OT_toggle_preview,
    SEAMS_TO_FUR_OT_clear_preview,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
