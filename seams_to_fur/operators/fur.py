"""Fur preview: a hair particle system on each 3D piece object, following the
piece's grain direction, fur length and color. One of the 3D preview's
display modes - see operators.preview.

On the piece objects rather than the source mesh because they have exactly
the piece's faces, even for a piece that only exists through a Mirror
modifier, and no UV layers of their own to disturb.
"""

import math
import time

import bpy
from bpy.props import FloatProperty
from bpy.types import Operator
from mathutils import Vector

from ..geometry.flat_map import FlatMap
from . import jobs, links, selection, target

FUR_MODIFIER_NAME = "STF Fur Preview"
FUR_MATERIAL_NAME = "STF Fur"

# Fraction of a combed piece's total hair length lifted toward the surface
# normal (asin(0.38) ~ 22 degrees off the tangent plane) so grain-combed fur
# stands up slightly instead of lying perfectly flat against the piece -
# split this way (rather than just adding a flat amount) to keep the total
# rest length exactly piece.fur_length, since settings.hair_length is not
# independently controllable (see _sync_fur_particle_system).
FUR_NORMAL_LIFT = 0.38

# Direction: found empirically (see project history) that Blender's hair
# "tangent" (settings.tangent_factor/tangent_phase) is derived from UV
# layer index 0 specifically (not whatever's marked "active"/"active
# render"), and that `use_advanced_hair = True` was the actual root cause
# of an earlier "long straight hairs ignoring grain direction" bug: that
# flag switches the hair's rest shape to a cloth-simulation result, which
# stays fully extended and unbent until the physics is actually
# baked/stepped, silently making normal_factor/tangent_factor/
# tangent_phase inert. With use_advanced_hair off, those factors directly
# control the *static* hair shape with no baking needed.
#
# The UV this preview writes (FUR_UV_LAYER) is the piece's OWN real
# flattened 2D coordinates (via geometry.flat_map, the same 3D<->2D
# correspondence the grain-direction arrows use), not an independently
# computed per-face tangent axis - an earlier version built the UV from
# cross(normal, grain_direction) freshly at each face, which is correct
# per-face in isolation but has no reason to stay CONSISTENT face to face
# on a curved surface, so the comb direction visibly twisted across a
# piece instead of reading as one uniform direction matching the flat
# pattern's own grain arrow. Reusing the actual flattening fixes that: the
# UV gradient is exactly BFF's own (locally-conformal) parameterization,
# so the fur's local growth direction varies smoothly and predictably
# exactly the way the flattening itself does - and a single UV rotation
# (computed once per piece in _fur_alignment_rotation, not per face) is
# then enough to align the whole piece with its flat-pattern grain arrow.

FUR_UV_LAYER = "seams_to_fur_fur_grain"


def _get_or_create_fur_material(piece):
    """A real Hair BSDF (not Principled BSDF) - the correct node for actual
    strand geometry: it models the anisotropic highlight that runs *along*
    the strand tangent, which a surface-oriented Principled BSDF doesn't
    reproduce correctly on thin hair. Uses the Reflection component (the
    manual's own suggested setup mixes a Reflection- and a Transmission-
    component Hair BSDF together - skipped here for simplicity, since a
    single Reflection-only node with the piece's color is already a solid,
    much-closer-to-real-fur preview than Principled BSDF was)."""
    mat_name = f"{FUR_MATERIAL_NAME} {piece.uuid[:8]}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Hair BSDF")
    if bsdf is None:
        # Materials are looked up and reused purely by name (mat_name above),
        # so a pre-existing material by this exact name with some other node
        # setup - confirmed live: a leftover Principled-BSDF-only material
        # from before this function switched to Hair BSDF - gets silently
        # reused as-is. use_nodes is already True by this point, so toggling
        # it again is a no-op (confirmed empirically: it only auto-populates
        # a default node tree the very first time a material goes from no
        # node_tree at all to use_nodes True, not on a later toggle) - the
        # fix has to explicitly (re)build the node this function expects, or
        # its color updates keep silently no-op'ing forever, stuck at
        # whatever default color the stale node type happened to start with
        # (this exact failure mode already bit one real piece once, when the
        # node type this function expected changed the other way around).
        mat.node_tree.nodes.clear()
        output = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfHair")
        bsdf.name = "Hair BSDF"
        mat.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    bsdf.component = "Reflection"
    color = tuple(piece.color)
    mat.diffuse_color = color
    bsdf.inputs["Color"].default_value = color
    return mat


def _build_piece_uv(piece_obj, flat_map):
    """Writes FUR_UV_LAYER on piece_obj - a brand new UV layer (its mesh
    starts with none of its own, built fresh - see preview.build_pieces - so it's automatically UV layer
    index 0, no swapping/renaming needed the way sharing the source mesh
    would have required). Each vertex's UV is its own real position within
    the piece's actual flattening (see module docstring for why).

    flat_map may be None - piece has no grain
    direction set, or isn't flattened yet - in which case every vertex
    just gets (0, 0); fine, since tangent_factor stays 0 for such pieces
    and this UV goes unused."""
    mesh = piece_obj.data
    uv_layer = mesh.uv_layers.get(FUR_UV_LAYER) or mesh.uv_layers.new(name=FUR_UV_LAYER)
    for poly in mesh.polygons:
        for loop_index in poly.loop_indices:
            vert_co = mesh.vertices[mesh.loops[loop_index].vertex_index].co
            uv_2d = flat_map.point(vert_co) if flat_map is not None else None
            uv_layer.data[loop_index].uv = (uv_2d.x, uv_2d.y) if uv_2d is not None else (0.0, 0.0)
    return uv_layer


def _measured_fur_direction(context, piece_obj, psys, flat_map):
    """The actual rendered comb direction of this system, mapped back into
    the piece's own flat space (via the same 3D<->2D correspondence the
    grain arrows use) and averaged - as a circular mean of unit vectors,
    to handle angle wraparound correctly - over several particles, not
    just one. A single particle's own local triangle can carry noticeably
    more of BFF's local (non-perfectly-conformal) distortion than the
    piece as a whole, which was enough to visibly throw off the alignment
    correction in _fur_alignment_rotation when only sampling particle 0.
    Returns the (approximate) flat-space direction as a Vector, or None if
    there's nothing to measure (e.g. this piece emits no particles)."""
    depsgraph = context.evaluated_depsgraph_get()
    depsgraph.update()
    eval_obj = piece_obj.evaluated_get(depsgraph)
    for eval_psys in eval_obj.particle_systems:
        if eval_psys.name != psys.name:
            continue
        n = min(len(eval_psys.particles), 20)
        if n == 0:
            return None
        accum = Vector((0.0, 0.0, 0.0))
        n_valid = 0
        for i in range(n):
            keys = eval_psys.particles[i].hair_keys
            if len(keys) < 2:
                continue
            root, tip = keys[0].co, keys[-1].co
            direction = tip - root
            if direction.length < 1e-9:
                continue
            mapped = flat_map.direction(root, direction.normalized())
            if mapped is None:
                continue
            accum += mapped[1]
            n_valid += 1
        if n_valid == 0 or accum.length < 1e-9:
            return None
        return accum.normalized()
    return None


def _rotate_fur_uv(piece_obj, angle_deg):
    """Rotates piece_obj's whole FUR_UV_LAYER by angle_deg (a plain 2D
    rotation of the (u, v) values themselves) - see _fur_alignment_rotation
    for why this, not settings.tangent_phase, is what actually corrects
    the fur's comb direction to match the flat-pattern grain arrow. No
    per-face piece filtering needed (unlike an earlier version) - the
    whole object is this one piece."""
    uv_layer = piece_obj.data.uv_layers.get(FUR_UV_LAYER)
    if uv_layer is None or abs(angle_deg) < 1e-6:
        return
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    for item in uv_layer.data:
        u, v = item.uv
        item.uv = (u * cos_t - v * sin_t, u * sin_t + v * cos_t)


def _fur_alignment_rotation(context, piece_obj, psys, piece, flat_map):
    """The UV rotation (degrees, for _rotate_fur_uv) that aligns the fur's
    actual comb direction with the piece's flat-pattern grain arrow
    direction.

    settings.tangent_phase turned out NOT to be a reliable way to do this
    rotation (found empirically: even after measuring its effect and
    solving for the exact phase that should land on the target angle, the
    real resulting direction on an actual BFF-flattened piece didn't
    match - tangent_phase's relationship to the final angle isn't the
    simple, uniform +180-degrees-per-unit rotation it appeared to be on a
    plain default-UV test case). Rotating the UV *data* itself is a
    transform we fully control and verify directly, so it isn't subject
    to whatever unpredictable internal computation tangent_phase goes
    through.

    Even so, a plain "measure once, rotate by target-minus-measured" isn't
    quite enough: confirmed empirically (on a real Mirror-modifier mesh)
    that rotating a piece's UV by +X degrees moves the resulting hair
    angle by +X on some pieces but by -X on others - the sign flips for a
    piece whose 3D object's faces have reversed winding, which the
    mirrored half of a Mirror modifier genuinely has (kept that way so its
    normals still point outward after the mirror transform). Assuming it
    was always +X sent those pieces' fur off in a wildly wrong, unrelated
    direction (up to ~240 degrees off) rather than leaving a small
    residual error. So: probe with a small known rotation first to
    measure which sign actually applies *for this piece*, undo the probe,
    then solve for the real correction using that sign."""
    baseline_dir_2d = _measured_fur_direction(context, piece_obj, psys, flat_map)
    if baseline_dir_2d is None:
        return 0.0
    baseline_angle = math.degrees(math.atan2(baseline_dir_2d.y, baseline_dir_2d.x))

    target = flat_map.direction(Vector(piece.grain_anchor), Vector(piece.grain_direction))
    if target is None:
        return 0.0
    _target_anchor_2d, target_dir_2d = target
    target_angle = math.degrees(math.atan2(target_dir_2d.y, target_dir_2d.x))

    probe_deg = 15.0
    _rotate_fur_uv(piece_obj, probe_deg)
    probe_dir_2d = _measured_fur_direction(context, piece_obj, psys, flat_map)
    _rotate_fur_uv(piece_obj, -probe_deg)  # undo - net no-op on the UV data
    if probe_dir_2d is None:
        sign = 1.0
    else:
        probe_angle = math.degrees(math.atan2(probe_dir_2d.y, probe_dir_2d.x))
        observed_delta = ((probe_angle - baseline_angle + 180.0) % 360.0) - 180.0
        sign = 1.0 if observed_delta >= 0.0 else -1.0

    angle_diff = ((target_angle - baseline_angle + 180.0) % 360.0) - 180.0
    return sign * angle_diff


def _sync_fur_particle_system(context, mesh_obj, piece_obj, piece, density, face_fraction):
    existing_mod = piece_obj.modifiers.get(FUR_MODIFIER_NAME)
    if existing_mod is not None and existing_mod.type == "PARTICLE_SYSTEM":
        mod = existing_mod
        psys = existing_mod.particle_system
    else:
        mod = piece_obj.modifiers.new(name=FUR_MODIFIER_NAME, type="PARTICLE_SYSTEM")
        psys = piece_obj.particle_systems[-1]
        psys.name = FUR_MODIFIER_NAME

    # A previous set_visible(False) (when the preview
    # switched to another mode) can leave a *pre-existing* modifier
    # hidden - refreshing is a deliberate "show me the fur" action, so it
    # should always end with the preview actually visible, the same way a
    # brand new modifier already defaults to visible. Without this, adding
    # a piece and refreshing only ever made the new piece's modifier (which
    # starts visible) show up, leaving every already-toggled-off piece
    # looking untouched/bare even though its particle system was in fact
    # freshly synced - confirmed live: exactly this, on a file where fur
    # preview had been toggled off then two new pieces were split out.
    mod.show_viewport = True
    mod.show_render = True

    settings = psys.settings
    settings.type = "HAIR"
    settings.emit_from = "FACE"
    settings.use_modifier_stack = False
    settings.count = max(1, round(density * face_fraction))
    settings.hair_step = 4

    # NOT use_advanced_hair - see module docstring: that switches the rest
    # shape to an unbaked cloth-sim result, which stays straight until
    # actually simulated, silently defeating normal_factor/tangent_factor
    # below regardless of their values.
    settings.use_advanced_hair = False
    settings.physics_type = "NEWTON"

    flat_obj = links.flat_object(mesh_obj, piece)
    flat_map = FlatMap.from_mesh(flat_obj.data) if flat_obj is not None else None
    _build_piece_uv(piece_obj, flat_map if piece.has_grain_direction else None)

    # settings.hair_length is NOT an independent control once growth is
    # velocity-driven (physics_type != 'NO') - confirmed empirically that
    # Blender always recomputes the actual rest-shape length as
    # hair_step * sqrt(normal_factor**2 + tangent_factor**2) and silently
    # overwrites whatever hair_length was set to as a side effect of
    # assigning normal_factor/tangent_factor. So instead of fighting that
    # (which is what produced the "long straight hairs" bug to begin with -
    # the previous version set hair_length thinking it controlled length,
    # while tangent_factor/normal_factor silently overrode it), embrace it:
    # solve directly for the factor magnitude that gives piece.fur_length.
    factor = piece.fur_length / settings.hair_step
    settings.tangent_phase = 0.0
    if piece.has_grain_direction and flat_map is not None:
        settings.normal_factor = 0.0
        settings.tangent_factor = factor

        # Comb direction alignment is done by rotating this piece's UV
        # data (_rotate_fur_uv), not settings.tangent_phase - see
        # _fur_alignment_rotation for why. Measures the actual resulting
        # direction with the freshly-(re)written, still-unrotated UV, then
        # rotates it by the measured correction - a real depsgraph
        # evaluation each time the fur is applied, but that's a
        # one-click preview operator, not a per-frame cost.
        rotation_deg = _fur_alignment_rotation(context, piece_obj, psys, piece, flat_map)
        _rotate_fur_uv(piece_obj, rotation_deg)

        # Blend a bit of normal_factor back in *after* alignment, so combed
        # fur lifts slightly off the surface instead of lying perfectly
        # flat. Safe to do after the fact: alignment only measured the
        # in-plane projected angle (FlatMap.direction discards any
        # out-of-plane component via its dot-product basis solve), and the
        # UV rotation that produced rotation_deg is a direction-only
        # transform, unaffected by how the two factors are later split. The
        # split itself is chosen so sqrt(normal_factor**2 + tangent_factor**2)
        # still equals factor exactly, preserving piece.fur_length.
        settings.normal_factor = factor * FUR_NORMAL_LIFT
        settings.tangent_factor = factor * math.sqrt(1.0 - FUR_NORMAL_LIFT**2)
    else:
        settings.normal_factor = factor
        settings.tangent_factor = 0.0

    # Reasonable general-purpose fur look (children for density without
    # simulating thousands of real strands, light clumping into tufts,
    # gentle roughness for texture so strands don't read as perfectly
    # straight/uniform) - values scaled off piece.fur_length rather than
    # fixed absolutes so they stay proportionate whether a piece's fur is
    # short fuzz or a longer shag.
    #
    # Deliberately NOT using settings.kink: kink_axis is only ever a fixed
    # X/Y/Z axis (confirmed empirically - there's no "relative to the
    # strand's own growth direction" option), but a piece's combed tangent
    # direction sweeps across many different absolute orientations on a
    # curved surface. Bending every strand relative to one fixed global
    # axis reads as a visibly inconsistent "center part" wherever the comb
    # direction's angle to that axis crosses zero (confirmed live: this
    # exact artifact on the top-of-head pieces), even though the underlying
    # tangent_factor comb direction is still correct - unlike clump
    # (pulls toward each child's real nearby-parent tip, a genuine 3D
    # position) or roughness (a per-particle random offset), which don't
    # depend on any fixed axis and stayed consistent.
    settings.child_type = "INTERPOLATED"
    settings.child_percent = 60  # viewport display child count, not just rendered_child_count
    settings.rendered_child_count = 60
    settings.render_step = 3
    settings.child_radius = piece.fur_length * 0.5
    settings.child_roundness = 0.9
    # clump_shape/roughness_*/radius_scale/root_radius/tip_radius below
    # match a manual, by-hand tuning of Piece 19's own particle system in
    # the live Blender UI (copied via direct property readback, not
    # re-guessed) - a noticeably tighter, thinner, more naturally-clumped
    # look than this function's own earlier guessed values. roughness_1/
    # roughness_2 are kept fur_length-proportional (0.13x/0.04x, matching
    # the ratio actually measured on Piece 19, fur_length 0.025) since
    # those genuinely scale with strand length; roughness_*_size/
    # clump_shape/radius_scale/root_radius/tip_radius are noise-frequency/
    # thickness controls, not lengths, so copied as flat constants exactly
    # as tuned.
    #
    # clump_factor scales with fur_length too (longer shag fur reads as
    # more visibly clumped into tufts than short fuzz) - 0.2 at the
    # property's own default fur_length (0.025), capped at 0.5 so very
    # long fur doesn't clump into a few big matted locks.
    settings.clump_factor = min(piece.fur_length * 8.0, 0.5)
    settings.clump_shape = 0.421
    settings.roughness_1 = piece.fur_length * 0.13
    settings.roughness_1_size = 0.042
    settings.roughness_endpoint = 0.0
    settings.roughness_2 = piece.fur_length * 0.04
    settings.roughness_2_size = 0.018
    settings.kink = "NO"
    # Also from Piece 19's manual tuning: root_radius/tip_radius equal (no
    # taper - a uniform-thickness strand, not tapering to a point) and a
    # much smaller radius_scale than this function used to set on its own.
    settings.radius_scale = 0.001
    settings.root_radius = 0.1
    settings.tip_radius = 0.1

    mat = _get_or_create_fur_material(piece)
    if mat.name not in (m.name for m in piece_obj.data.materials if m):
        piece_obj.data.materials.append(mat)
    try:
        settings.material_slot = mat.name
    except TypeError:
        settings.material = piece_obj.data.materials.find(mat.name) + 1


# --- Live fur-preview refresh hooks ------------------------------------------
#
# Called when a piece's color, length or grain direction is edited, so fur
# that's on screen never goes stale. There are three, by cost: color and
# length change on every step of a drag in the UI, so only a finished edit
# of the grain direction gets the full, depsgraph-evaluating re-sync.


def piece_fur_modifier(mesh_obj, piece):
    """(3D piece object, its fur modifier), or (None, None) if this piece
    has no fur. The modifier may be hidden, in another preview mode."""
    piece_obj = links.preview_object(mesh_obj, piece)
    if piece_obj is None:
        return None, None
    mod = piece_obj.modifiers.get(FUR_MODIFIER_NAME)
    if mod is None or mod.particle_system is None:
        return None, None
    return piece_obj, mod


def refresh_piece_fur_color(mesh_obj, piece):
    """Cheapest hook: just refreshes the fur material's color in place - no
    BVH/depsgraph work, safe to call on every tick of a live color-picker
    drag (piece.color's update callback does exactly that)."""
    piece_obj, mod = piece_fur_modifier(mesh_obj, piece)
    if mod is None:
        return
    _get_or_create_fur_material(piece)


def refresh_piece_fur_length(mesh_obj, piece):
    """Rescales normal_factor/tangent_factor to the piece's current
    fur_length only - deliberately skips rebuilding the UV or re-running
    _fur_alignment_rotation, since the comb *angle* doesn't depend on
    length, only magnitude does. Safe to call on every tick of a live
    fur_length slider drag (piece.fur_length's update callback does
    exactly that); a full _sync_fur_particle_system call here would be
    noticeably laggy mid-drag since alignment involves a real depsgraph
    evaluation."""
    piece_obj, mod = piece_fur_modifier(mesh_obj, piece)
    if mod is None:
        return
    settings = mod.particle_system.settings
    factor = piece.fur_length / settings.hair_step
    if piece.has_grain_direction:
        settings.normal_factor = factor * FUR_NORMAL_LIFT
        settings.tangent_factor = factor * math.sqrt(1.0 - FUR_NORMAL_LIFT**2)
    else:
        settings.normal_factor = factor
        settings.tangent_factor = 0.0


def refresh_piece_fur_full(context, mesh_obj, piece):
    """Full re-sync (UV rebuild + alignment calibration included) - for a
    grain-direction commit or reset, where the comb *angle* itself may
    have changed and the cheap magnitude-only rescale above isn't enough.
    Reuses the piece's own already-set particle count as the density
    (scaled 1:1, face_fraction=1.0) so this refresh alone doesn't shift the
    piece's fur density."""
    piece_obj, mod = piece_fur_modifier(mesh_obj, piece)
    if mod is None or not mod.show_viewport:
        return  # switching to the fur preview does all this anyway
    existing_count = mod.particle_system.settings.count or 1
    _sync_fur_particle_system(context, mesh_obj, piece_obj, piece, density=existing_count, face_fraction=1.0)


def update_steps(context, mesh_obj, piece_uuids, density, background):
    """Generator for operators.jobs that adds fur to the 3D objects of these
    pieces, or updates what's there. density is the number of hairs over the
    whole mesh, or None to keep each piece's and only add fur to none. With
    background it yields often enough to keep Blender responsive."""
    mesh_uid = mesh_obj.session_uid
    total_faces = sum(len(obj.data.polygons) for obj in links.preview_objects(mesh_obj)) or 1
    started = time.monotonic()
    for number, piece_uuid in enumerate(piece_uuids):
        if background and time.monotonic() - started > 0.1:
            yield number / len(piece_uuids), jobs.UPDATING_PREVIEW
            started = time.monotonic()
            mesh_obj = links.object_by_uid(mesh_uid)  # there may have been an undo
            if mesh_obj is None:
                return
        piece = next((p for p in mesh_obj.seams_to_fur_pieces if p.uuid == piece_uuid), None)
        obj = links.preview_object(mesh_obj, piece) if piece is not None else None
        if obj is None:
            continue
        if density is None:
            refresh_piece_fur_full(context, mesh_obj, piece)
        else:
            _sync_fur_particle_system(context, mesh_obj, obj, piece, density, len(obj.data.polygons) / total_faces)


def set_visible(mesh_obj, visible):
    for piece in mesh_obj.seams_to_fur_pieces:
        _obj, modifier = piece_fur_modifier(mesh_obj, piece)
        if modifier is not None:
            modifier.show_viewport = modifier.show_render = visible


class SEAMS_TO_FUR_OT_set_fur_length(Operator):
    """Quick-set the selected piece(s)' fur length to a preset value - same
    selection semantics as seams_to_fur.apply_swatch_color (see operators.selection):
    pieces selected in the viewport, or the active piece from the list if
    none are."""

    bl_idname = "seams_to_fur.set_fur_length"
    bl_label = "Set Fur Length"
    bl_options = {"REGISTER", "UNDO"}

    length_m: FloatProperty(name="Length (m)", default=0.025, min=0.0001)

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
                "3D or flattened object in the viewport, then click a length",
            )
            return {"CANCELLED"}
        for piece in pieces:
            piece.fur_length = self.length_m / (context.scene.unit_settings.scale_length or 1.0)
        self.report({"INFO"}, f"Set fur length for {len(pieces)} piece(s)")
        return {"FINISHED"}


_classes = (SEAMS_TO_FUR_OT_set_fur_length,)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
