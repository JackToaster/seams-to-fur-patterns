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

In every mode, a piece that can't be flattened is magenta, labeled where it is, and drawn
in front of everything else, so it can be found even inside another part.
"""

import bpy
from bpy.props import EnumProperty, IntProperty
from bpy.types import Operator
from mathutils import Vector

from ..geometry.islands import TopologyError
from . import color, cutting, distortion, fur, jobs, links, pieces, target
from .links import (
    ISLAND_HASH_PROP,
    PIECE_UUID_PROP,
    PREVIEW_COLLECTION_PREFIX,
    PREVIEW_SIGNATURE_PROP,
    PROBLEM_PROP,
)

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
_FAILED_MATERIAL = "STF Can't Flatten"
_FAILED_COLOR = (1.0, 0.0, 1.0, 1.0)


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
        if obj.get(ISLAND_HASH_PROP) == island.hash and PROBLEM_PROP in obj:
            continue
        obj[PROBLEM_PROP] = island.problem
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


def _plain_material(name, rgba):
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        material.diffuse_color = rgba
        bsdf = material.node_tree.nodes.get("Principled BSDF") if material.node_tree is not None else None
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = rgba
    return material


def _neutral_material():
    return _plain_material(_NEUTRAL_MATERIAL, _NEUTRAL_COLOR)


def _problem(mesh_obj, piece, obj):
    """Why the piece that obj shows can't be flattened, or an empty string.
    Bad topology is known without trying; anything else only once flattening
    this very shape has failed."""
    if obj.get(PROBLEM_PROP):
        return obj[PROBLEM_PROP]
    if piece is not None and pieces.has_failed(mesh_obj, piece) and piece.island_hash == obj.get(ISLAND_HASH_PROP):
        return piece.error_message
    return ""


def _apply_materials(mesh_obj, mode):
    """Gives every piece object the material for mode. Returns the names of
    the pieces there was nothing to show for, and a list of (object, piece
    or None, reason) for those that can't be flattened."""
    by_uuid = {piece.uuid: piece for piece in mesh_obj.seams_to_fur_pieces}
    missing, failed = [], []
    for obj in links.preview_objects(mesh_obj):
        piece = by_uuid.get(obj.get(PIECE_UUID_PROP))
        problem = _problem(mesh_obj, piece, obj)
        obj.show_in_front = bool(problem)
        if problem:
            material = _plain_material(_FAILED_MATERIAL, _FAILED_COLOR)
            failed.append((obj, piece, problem))
        elif piece is None:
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
    return missing, failed


def _label_problems(mesh_obj, failed):
    """Puts a marker with the piece's name on each failed piece, and one
    at each place the cut has a warning about. Blender can show an object's name by
    itself, but at its origin, and all the piece objects have the source
    mesh's."""
    for label in links.preview_labels(mesh_obj):
        bpy.data.objects.remove(label, do_unlink=True)

    def add(name, spot, piece):
        label = bpy.data.objects.new(name, None)
        label.empty_display_type = "SPHERE"
        label.empty_display_size = max(mesh_obj.dimensions) * 0.02
        label.show_name = label.show_in_front = True
        label.location = mesh_obj.matrix_world @ Vector(spot)
        links.tag(label, mesh_obj, piece)
        _collection(mesh_obj).objects.link(label)

    for obj, piece, _problem_text in failed:
        points = [v.co for v in obj.data.vertices]
        center = sum(points, Vector()) / len(points)
        # The center of a curved piece isn't on it.
        spot = min(points, key=lambda p: (p - center).length_squared)
        add(piece.name if piece is not None else "New piece", spot, piece)
    for _message, places in cutting.warnings_of(mesh_obj):
        for spot in places:
            add("Not joined", spot, None)


def show_pieces(context, mesh_obj, mode=None, fur_density=None):
    """show_steps, all at once."""
    return jobs.finish(show_steps(context, mesh_obj, mode, fur_density))


def show_steps(context, mesh_obj, mode=None, fur_density=None, background=False):
    """Generator for operators.jobs. Shows the preview, bringing it up to date first. Without a mode it
    stays in the one it's in. Returns a list of warnings. Raises
    TopologyError if the mesh can't be cut."""
    warnings, reshaped = [], []
    if not is_built(mesh_obj) or is_stale(mesh_obj, cutting.current_signature(context, mesh_obj)):
        cut = cutting.get_cut(context, mesh_obj)
        if not mesh_obj.seams_to_fur_pieces:
            pieces.sync(mesh_obj, cut)  # nothing to lose yet
        cutting.remember_warnings(mesh_obj, cut)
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
    missing, failed = _apply_materials(mesh_obj, mode)
    _label_problems(mesh_obj, failed)
    warnings += [message for message, _places in cutting.warnings_of(mesh_obj)]
    for _obj, piece, reason in failed:
        name = piece.name if piece is not None else "a new piece"
        warnings.append(f"Can't flatten {name}, shown in magenta: {reason}")
    if missing:
        warnings.append(f"No distortion for {', '.join(missing)} - run Flatten All first")
    _set_visible(mesh_obj, True)
    # Before touching the fur, which is measured as Blender evaluates it.
    fur.set_visible(mesh_obj, mode == "FUR")
    if apply_fur:
        furred = [p.uuid for p in mesh_obj.seams_to_fur_pieces]
        yield from fur.update_steps(context, mesh_obj, furred, fur_density, background)
    elif mode == "FUR":
        # Rebuilding wiped what the fur grows by.
        yield from fur.update_steps(context, mesh_obj, [p.uuid for p in reshaped], None, background)
    return warnings


def refresh_after_flatten(context, mesh_obj, background):
    """Generator for operators.jobs. Brings a preview that's on screen in line with the pieces that were
    just flattened. Not if the mesh changed again meanwhile: that would take
    another cut, so it's left for the user to ask for."""
    if is_visible(mesh_obj) and cutting.current_signature(context, mesh_obj) == mesh_obj.seams_to_fur_cut_signature:
        yield from show_steps(context, mesh_obj, background=background)


class SEAMS_TO_FUR_OT_show_preview(jobs.SteppedOperator, Operator):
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
        return not jobs.busy() and target.resolve_mesh_obj(context) is not None

    @classmethod
    def description(cls, context, properties):
        return MODES[properties.mode][1]

    def steps(self, context, background):
        mesh_obj = target.resolve_mesh_obj(context)
        mesh_uid = mesh_obj.session_uid
        try:
            if not is_built(mesh_obj) or is_stale(mesh_obj, cutting.current_signature(context, mesh_obj)):
                yield from cutting.cut_steps(context, mesh_obj, background)
                mesh_obj = links.object_by_uid(mesh_uid)
            warnings = yield from show_steps(context, mesh_obj, self.mode, self.fur_density, background)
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
        return not jobs.busy() and mesh_obj is not None and is_built(mesh_obj)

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
        return not jobs.busy() and mesh_obj is not None and is_built(mesh_obj)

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
