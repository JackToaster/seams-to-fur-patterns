"""Per-piece grain direction: picking it by dragging across a piece, and the
arrows that show it on the curved mesh and on the flattened pattern."""

import math

import bmesh
import bpy
from bpy.types import Operator
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..geometry import curve_display
from ..geometry.flat_map import FlatMap
from ..geometry.islands import TopologyError
from ..properties import suspend_updates
from . import fur, jobs, links, preview, selection, target
from .links import GRAIN_ARROW_COLLECTION

GRAIN_ARROW_COLOR = (0.1, 0.6, 1.0, 1.0)

# Fixed regardless of arrow length ("length" here means the drag distance,
# which still scales head_length/shaft_length so a longer drag reads as a
# longer arrow) - a long arrow with a thickness scaled up to match used to
# look like a giant blunt cone, not a direction indicator. Head diameter is
# the user-specified 1cm; shaft diameter is 40% of that, a fairly standard
# arrow proportion, chosen since it wasn't specified.
GRAIN_ARROW_HEAD_DIAMETER = 0.01
GRAIN_ARROW_SHAFT_DIAMETER = 0.004
GRAIN_ARROW_SEGMENTS = 12


def _get_or_create_grain_arrow_material():
    mat = bpy.data.materials.get("STF Grain Direction")
    if mat is None:
        mat = bpy.data.materials.new("STF Grain Direction")
        mat.diffuse_color = GRAIN_ARROW_COLOR
        if mat.use_nodes:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Emission Color"].default_value = GRAIN_ARROW_COLOR
                bsdf.inputs["Emission Strength"].default_value = 1.5
    return mat


def _get_or_create_arrow_collection(context):
    from . import collections

    return collections.get_or_create_child_collection(context, GRAIN_ARROW_COLLECTION)


def _arrow_object_name(mesh_obj, piece):
    return f"{mesh_obj.name}.{piece.name}.grain_arrow"


def _flat_arrow_object_name(flat_obj):
    # NOT f"{flat_obj.name}.grain_arrow" - flat_obj is itself already named
    # f"{mesh_obj.name}.{piece.name}" (see operators/flatten.py), which
    # would make that collide exactly with _arrow_object_name's own
    # f"{mesh_obj.name}.{piece.name}.grain_arrow" for the 3D arrow.
    return f"{flat_obj.name}.flat_grain_arrow"


def _remove_arrow(mesh_obj, piece, kind):
    obj = links.grain_arrow(mesh_obj, piece, kind)
    if obj is not None:
        bpy.data.objects.remove(obj, do_unlink=True)


def _project_tangent(direction, normal):
    """direction with any component along normal removed, renormalized -
    keeps the arrow lying flat against the surface at the anchor point
    instead of poking through it/floating off it, which is especially
    visible on curved pieces where a raw drag-to-drag vector rarely stays
    in the surface's local tangent plane. Returns None if direction turns
    out to be (near) parallel to normal, i.e. no meaningful tangent."""
    normal = normal.normalized()
    tangent = direction - normal * direction.dot(normal)
    return tangent.normalized() if tangent.length > 1e-6 else None


def _place_arrow(context, mesh_obj, piece, kind, start_local, direction_local, length):
    """(Re)builds the piece's grain arrow - on the source mesh if kind is
    links.ARROW_CURVED, on its flattened piece if links.ARROW_FLAT.

    It's a real arrow-shaped MESH (cylinder shaft + cone head,
    built directly via bmesh - not a beveled curve, see below) from
    start_local along direction_local, in the parent's local space -
    parented with an IDENTITY parent-inverse (not
    parent_obj.matrix_world.inverted()) so the mesh's own vertex
    coordinates are genuinely interpreted as parent-local and transformed
    by parent_obj's world matrix, the same as any other child object;
    using matrix_world.inverted() instead would cancel that transform out
    and make the points render as literal world coordinates, which only
    happens to look right for a parent that itself sits at the world
    origin (true for the source mesh in most scenes, but false for a
    flattened pattern piece placed off in its own grid layout - confirmed
    as the cause of a flat-piece arrow rendering at the origin instead of
    on the piece). Used both for the 3D arrow on the source mesh and the
    2D arrow on a flattened pattern piece - same shape either way, just a
    different parent/local space.

    An earlier version used a beveled Curve (a uniform-radius shaft
    section, then two coincident points meant to jump the radius wide
    before tapering to a point) - confirmed by inspection that Blender
    doesn't reliably render a crisp flare at a zero-length curve segment,
    so it looked like a plain smooth double-taper instead of a real
    arrowhead. A real mesh with two actual (non-coincident-radius) vertex
    rings at the shaft/head boundary has no such ambiguity - it's just
    geometry, not an interpolation edge case.

    Diameters (GRAIN_ARROW_SHAFT_DIAMETER/HEAD_DIAMETER) are fixed
    regardless of `length` - only the shaft/head lengths scale with it -
    so a long dragged arrow reads as a long, normal-thickness arrow, not
    an oversized cone."""
    if kind == links.ARROW_FLAT:
        parent_obj = links.flat_object(mesh_obj, piece)
        name = _flat_arrow_object_name(parent_obj)
    else:
        parent_obj = mesh_obj
        name = _arrow_object_name(mesh_obj, piece)

    head_length = min(length * 0.3, length * 0.9)
    shaft_length = length - head_length
    shaft_radius = GRAIN_ARROW_SHAFT_DIAMETER / 2.0
    head_radius = GRAIN_ARROW_HEAD_DIAMETER / 2.0

    direction_local = direction_local.normalized()
    up = Vector((0.0, 0.0, 1.0)) if abs(direction_local.z) < 0.99 else Vector((1.0, 0.0, 0.0))
    side1 = direction_local.cross(up).normalized()
    side2 = direction_local.cross(side1).normalized()

    bm = bmesh.new()

    def ring(z, radius):
        verts = []
        for i in range(GRAIN_ARROW_SEGMENTS):
            theta = 2.0 * math.pi * i / GRAIN_ARROW_SEGMENTS
            offset = side1 * (radius * math.cos(theta)) + side2 * (radius * math.sin(theta))
            verts.append(bm.verts.new(start_local + direction_local * z + offset))
        return verts

    base = ring(0.0, shaft_radius)
    shaft_top = ring(shaft_length, shaft_radius)
    head_base = ring(shaft_length, head_radius)  # same z as shaft_top - a real step, not a taper
    base_center = bm.verts.new(start_local)
    apex = bm.verts.new(start_local + direction_local * length)  # a plain single-point cone tip

    n = GRAIN_ARROW_SEGMENTS
    smooth_faces = []
    for i in range(n):
        j = (i + 1) % n
        smooth_faces.append(bm.faces.new((base[i], base[j], shaft_top[j], shaft_top[i])))  # shaft side (round)
        bm.faces.new((base_center, base[j], base[i]))  # base cap (flat)
        bm.faces.new((shaft_top[i], shaft_top[j], head_base[j], head_base[i]))  # shoulder flare (flat)
        smooth_faces.append(bm.faces.new((head_base[i], head_base[j], apex)))  # head cone side (round)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Smooth shading only on the actually-curved faces (shaft cylinder,
    # head cone) - the base cap and the shoulder flare are genuinely flat
    # discs/annuli and should keep their crisp edges, not get blended into
    # the curved surface's shading.
    for face in smooth_faces:
        face.smooth = True

    obj = links.grain_arrow(mesh_obj, piece, kind)
    if obj is not None and obj.type != "MESH":
        # Migrates any arrow object left over from the old Curve-based
        # version, cheaply and idempotently.
        bpy.data.objects.remove(obj, do_unlink=True)
        obj = None
    if obj is None:
        mesh_data = bpy.data.meshes.new(name)
        obj = bpy.data.objects.new(name, mesh_data)
        _get_or_create_arrow_collection(context).objects.link(obj)
    else:
        obj.data.clear_geometry()

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    links.tag(obj, mesh_obj, piece)
    obj[links.KIND_PROP] = kind
    obj.parent = parent_obj
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.show_in_front = True
    obj.color = GRAIN_ARROW_COLOR
    mat = _get_or_create_grain_arrow_material()
    if mat.name not in (m.name for m in obj.data.materials if m):
        obj.data.materials.append(mat)
    return obj


def _place_flat_arrow(context, mesh_obj, piece, flat_map, anchor, direction):
    mapped = flat_map.direction(anchor, direction) if flat_map is not None else None
    if mapped is None:
        return
    size = max(links.flat_object(mesh_obj, piece).dimensions)
    _place_arrow(context, mesh_obj, piece, links.ARROW_FLAT, *mapped, size * 0.15 if size > 0 else 0.05)


def refresh_grain_arrow(context, mesh_obj, piece):
    """(Re)builds the persistent grain-direction arrows for one piece: one
    on the curved source mesh, anchored exactly where the user clicked
    (piece.grain_anchor), and - if the piece has been flattened - a second
    one on the flattened pattern piece, mapped through the piece's own
    3D->2D triangle correspondence (see geometry.flat_map). Safe to
    call repeatedly. Removes both arrows if the piece has no grain
    direction set (has_grain_direction False)."""
    flat_obj = links.flat_object(mesh_obj, piece)

    if not piece.has_grain_direction:
        _remove_arrow(mesh_obj, piece, links.ARROW_CURVED)
        _remove_arrow(mesh_obj, piece, links.ARROW_FLAT)
        return None

    direction = Vector(piece.grain_direction)
    if direction.length < 1e-8:
        return None
    direction = direction.normalized()
    max_dim = max(mesh_obj.dimensions) if max(mesh_obj.dimensions) > 0 else 1.0
    length = max_dim * 0.12
    start = Vector(piece.grain_anchor)
    arrow = _place_arrow(context, mesh_obj, piece, links.ARROW_CURVED, start, direction, length)

    if flat_obj is not None:
        _place_flat_arrow(context, mesh_obj, piece, FlatMap.from_mesh(flat_obj.data), start, direction)
    return arrow


# (mesh session_uid, piece uuid) of pieces whose fur still has to catch up
# with an edited grain direction.
_pending_grain_fur = set()


def _run_pending_grain_fur():
    pending = list(_pending_grain_fur)
    _pending_grain_fur.clear()
    for mesh_uid, piece_uuid in pending:
        mesh_obj = next((o for o in bpy.data.objects if o.session_uid == mesh_uid), None)
        for piece in mesh_obj.seams_to_fur_pieces if mesh_obj is not None else ():
            if piece.uuid == piece_uuid:
                fur.refresh_piece_fur_full(bpy.context, mesh_obj, piece)
                break
    return None


def refresh_grain_after_edit(context, mesh_obj, piece):
    """For grain_direction edits made outside the drag tool (the N-panel
    field, or a script). The arrow follows immediately. The fur has to be
    re-aligned, which is too slow for every step of a slider drag, so with
    a UI it waits until the value has stopped changing."""
    if links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED) is not None:
        refresh_grain_arrow(context, mesh_obj, piece)
    if fur.piece_fur_modifier(mesh_obj, piece)[1] is None:
        return
    if bpy.app.background:
        fur.refresh_piece_fur_full(context, mesh_obj, piece)
        return
    _pending_grain_fur.add((mesh_obj.session_uid, piece.uuid))
    if bpy.app.timers.is_registered(_run_pending_grain_fur):
        bpy.app.timers.unregister(_run_pending_grain_fur)
    bpy.app.timers.register(_run_pending_grain_fur, first_interval=0.25)


def _mirrored(mesh_obj, direction):
    """direction, in the mesh's local space, seen in its mirror plane."""
    normal = curve_display.mirror_plane_for(mesh_obj)[1]
    matrix = mesh_obj.matrix_world.to_3x3()
    world = matrix @ direction
    return (matrix.inverted() @ (world - normal * (2.0 * world.dot(normal)))).normalized()


def _directions_like(context, mesh_obj, edited, direction):
    """[(piece, direction)] for every piece that an edit of one piece's grain
    direction applies to. The others get the same direction, except that with
    mirroring it's reflected for those on the opposite side."""
    mirrored = _mirrored(mesh_obj, direction) if selection.mirroring(mesh_obj) else None
    point, normal, _found, _merge = curve_display.mirror_plane_for(mesh_obj)

    def side(piece):
        return (mesh_obj.matrix_world @ Vector(piece.sample_point) - point).dot(normal) >= 0.0

    return [
        (piece, direction if mirrored is None or side(piece) == side(edited) else mirrored)
        for piece in selection.targets(context, mesh_obj, edited)
    ]


def set_directions(context, mesh_obj, edited, value):
    """The grain direction field of the panel."""
    direction = Vector(value)
    if direction.length < 1e-8:
        return
    for piece, own in _directions_like(context, mesh_obj, edited, direction):
        if piece == edited:
            piece.grain_direction = value  # exactly what was typed
        elif piece.has_grain_direction:
            piece.grain_direction = own


def _clear_grain_direction(context, mesh_obj, piece):
    piece.has_grain_direction = False
    piece.grain_direction = (1.0, 0.0, 0.0)
    piece.grain_anchor = (0.0, 0.0, 0.0)
    refresh_grain_arrow(context, mesh_obj, piece)
    fur.refresh_piece_fur_full(context, mesh_obj, piece)


def _piece_bvhs(mesh_obj):
    """[(piece, BVH)] from the 3D piece objects, which are in mesh_obj's own
    local space. piece is None for one that isn't in the piece list yet."""
    pieces = {piece.uuid: piece for piece in mesh_obj.seams_to_fur_pieces}
    result = []
    for obj in links.preview_objects(mesh_obj):
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        result.append((pieces.get(obj.get(links.PIECE_UUID_PROP)), BVHTree.FromBMesh(bm)))
        bm.free()
    return result


class SEAMS_TO_FUR_OT_set_grain_direction(Operator):
    """Click a piece in the 3D preview then drag across it to set that
    piece's fabric/fur grain direction. Release to confirm; Esc cancels
    without changing anything. Which piece is edited is determined entirely
    by where you click - no piece needs to be pre-selected in the piece
    list first. Shows the 3D preview automatically if it isn't already.

    If that piece is one of several selected ones, they all get the same
    direction. With Mirror Selection on, the drag is also mirrored onto
    whichever piece sits at the click point's reflection."""

    bl_idname = "seams_to_fur.set_grain_direction"
    bl_label = "Set Grain Direction"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return not jobs.busy() and context.area is not None and context.area.type == "VIEW_3D" and obj is not None and len(obj.seams_to_fur_pieces) > 0

    def _build_bvhs(self, context):
        """Builds one BVH over the whole evaluated base mesh, used to track
        the drag continuously, plus one BVH per 3D piece object
        (same local space as the base mesh - see operators.preview), used to
        identify *which* piece a given local-space point belongs to and to
        get an accurate surface normal there for tangent-constraining the
        arrow."""
        depsgraph = context.evaluated_depsgraph_get()
        eval_obj = self.mesh_obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(eval_mesh)
        self.bvh = BVHTree.FromBMesh(bm)
        bm.free()
        eval_obj.to_mesh_clear()

        self.piece_bvhs = _piece_bvhs(self.mesh_obj)
        self.flat_maps = {}

    def _place_flat_preview(self, context, piece, anchor_local, direction_local):
        # Built once per drag: rebuilding it on every mouse move would make
        # the arrow lag.
        if piece.uuid not in self.flat_maps:
            flat_obj = links.flat_object(self.mesh_obj, piece)
            self.flat_maps[piece.uuid] = FlatMap.from_mesh(flat_obj.data) if flat_obj is not None else None
        _place_flat_arrow(
            context, self.mesh_obj, piece, self.flat_maps[piece.uuid], anchor_local, direction_local
        )

    def _raycast(self, context, event):
        region = context.region
        rv3d = context.region_data
        coord = (event.mouse_region_x, event.mouse_region_y)
        ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)

        mat_inv = self.mesh_obj.matrix_world.inverted()
        local_origin = mat_inv @ ray_origin
        local_dir = (mat_inv.to_3x3() @ ray_dir).normalized()

        location, _normal, _face_index, _dist = self.bvh.ray_cast(local_origin, local_dir)
        return location

    def _piece_at(self, point_local, exclude=None):
        """Nearest piece (by its 3D piece object's surface) to a local-space
        point, plus the nearest surface point and its normal there - used
        both to identify the piece under the click (and get an on-surface
        anchor/normal for it) and, with a mirrored point, to find whichever
        piece sits at the mirror-plane reflection of the click. Returns
        (None, None, None) if there are no pieces to check, and no piece but a
        point if what's there isn't in the piece list yet."""
        best_piece, best_co, best_normal, best_dist = None, None, None, None
        for piece, bvh in self.piece_bvhs:
            if exclude is not None and piece is exclude:
                continue
            hit_co, hit_normal, _i, dist = bvh.find_nearest(point_local)
            if hit_co is not None and (best_dist is None or dist < best_dist):
                best_piece, best_co, best_normal, best_dist = piece, hit_co, hit_normal, dist
        return best_piece, best_co, best_normal

    def _mirror_local_point(self, point_local):
        mat_world = self.mesh_obj.matrix_world
        world = mat_world @ point_local
        offset = (world - self.mirror_point).dot(self.mirror_normal)
        mirrored_world = world - self.mirror_normal * (2.0 * offset)
        return mat_world.inverted() @ mirrored_world

    def _mirror_local_direction(self, direction_local):
        mat3 = self.mesh_obj.matrix_world.to_3x3()
        world_dir = mat3 @ direction_local
        mirrored_world_dir = world_dir - self.mirror_normal * (2.0 * world_dir.dot(self.mirror_normal))
        return (mat3.inverted() @ mirrored_world_dir).normalized()

    def invoke(self, context, event):
        self.mesh_obj = target.resolve_mesh_obj(context)
        try:
            preview.show_pieces(context, self.mesh_obj)
        except TopologyError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._build_bvhs(context)

        (
            self.mirror_point,
            self.mirror_normal,
            self.has_real_mirror,
            _mirror_merge_threshold,
        ) = curve_display.mirror_plane_for(self.mesh_obj)
        self.mirror_edit = self.mesh_obj.seams_to_fur_mirror_selection and self.has_real_mirror

        self.piece = None
        self.mirror_piece = None
        self.start = None
        self.start_normal = None
        self.mirror_anchor = None
        self.mirror_anchor_normal = None

        context.area.header_text_set(
            "Click a piece then drag to set grain direction | Esc: cancel"
        )
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _apply(self, context, direction, length, commit):
        """Places (and, if commit, saves) the arrow(s) for a drag currently
        ending direction/length away from self.start. direction is already
        surface-tangent at self.start; the mirror piece's direction is
        derived fresh from it each call, not stored/reused, so it stays
        correct even if the primary direction changes mid-drag."""
        _place_arrow(context, self.mesh_obj, self.piece, links.ARROW_CURVED, self.start, direction, length)
        self._place_flat_preview(context, self.piece, self.start, direction)
        if commit:
            with suspend_updates():
                self.piece.grain_anchor = tuple(self.start)
                self.piece.grain_direction = tuple(direction)
                self.piece.has_grain_direction = True
            fur.refresh_piece_fur_full(context, self.mesh_obj, self.piece)

        if self.mirror_piece is not None:
            mirrored_raw = self._mirror_local_direction(direction)
            mirrored_dir = _project_tangent(mirrored_raw, self.mirror_anchor_normal) or mirrored_raw
            _place_arrow(
                context,
                self.mesh_obj,
                self.mirror_piece,
                links.ARROW_CURVED,
                self.mirror_anchor,
                mirrored_dir,
                length,
            )
            self._place_flat_preview(context, self.mirror_piece, self.mirror_anchor, mirrored_dir)
            if commit:
                with suspend_updates():
                    self.mirror_piece.grain_anchor = tuple(self.mirror_anchor)
                    self.mirror_piece.grain_direction = tuple(mirrored_dir)
                    self.mirror_piece.has_grain_direction = True
                fur.refresh_piece_fur_full(context, self.mesh_obj, self.mirror_piece)

    def _apply_to_rest(self, context, direction):
        """Gives the other selected pieces the direction the drag gave the
        clicked one. Returns them."""
        done = [self.piece] + ([self.mirror_piece] if self.mirror_piece is not None else [])
        surfaces = {piece.uuid: bvh for piece, bvh in self.piece_bvhs if piece is not None}
        changed = []
        for piece, own in _directions_like(context, self.mesh_obj, self.piece, direction):
            if piece in done or piece.uuid not in surfaces:
                continue
            anchor, normal, _face, _distance = surfaces[piece.uuid].find_nearest(Vector(piece.sample_point))
            tangent = _project_tangent(own, normal) if anchor is not None else None
            if tangent is None:
                continue  # it points straight out of the surface there
            with suspend_updates():
                piece.grain_anchor = tuple(anchor)
                piece.grain_direction = tuple(tangent)
                piece.has_grain_direction = True
            refresh_grain_arrow(context, self.mesh_obj, piece)
            fur.refresh_piece_fur_full(context, self.mesh_obj, piece)
            changed.append(piece)
        return changed

    def modal(self, context, event):
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            hit = self._raycast(context, event)
            self.piece = self.mirror_piece = None
            self.start = self.start_normal = None
            self.mirror_anchor = self.mirror_anchor_normal = None
            if hit is not None:
                piece, co, normal = self._piece_at(hit)
                if piece is None:
                    self.report({"WARNING"}, "This piece is new since the last flatten - run Flatten All first")
                else:
                    self.piece, self.start, self.start_normal = piece, co, normal
                    if self.mirror_edit:
                        mirrored_point = self._mirror_local_point(self.start)
                        mpiece, mco, mnormal = self._piece_at(mirrored_point, exclude=self.piece)
                        if mpiece is not None:
                            self.mirror_piece, self.mirror_anchor, self.mirror_anchor_normal = mpiece, mco, mnormal
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE" and self.start is not None:
            hit = self._raycast(context, event)
            if hit is not None and (hit - self.start).length > 1e-8:
                raw_direction = (hit - self.start).normalized()
                length = (hit - self.start).length
                direction = _project_tangent(raw_direction, self.start_normal)
                if direction is not None:
                    self._apply(context, direction, length, commit=False)
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.start is not None:
                hit = self._raycast(context, event)
                if hit is not None and (hit - self.start).length > 1e-8:
                    raw_direction = (hit - self.start).normalized()
                    length = (hit - self.start).length
                    direction = _project_tangent(raw_direction, self.start_normal)
                    if direction is not None:
                        self._apply(context, direction, length, commit=True)
                        names = [self.piece.name]
                        if self.mirror_piece is not None:
                            names.append(self.mirror_piece.name)
                        names += [piece.name for piece in self._apply_to_rest(context, direction)]
                        self.report({"INFO"}, f"Grain direction set for {', '.join(repr(n) for n in names)}")
            context.area.header_text_set(None)
            return {"FINISHED"}

        if event.type == "ESC":
            context.area.header_text_set(None)
            if self.start is not None:
                # Drop the live preview arrow(s); restore the committed one (if any).
                if self.piece is not None:
                    refresh_grain_arrow(context, self.mesh_obj, self.piece)
                if self.mirror_piece is not None:
                    refresh_grain_arrow(context, self.mesh_obj, self.mirror_piece)
            return {"CANCELLED"}

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} or event.alt:
            return {"PASS_THROUGH"}

        return {"RUNNING_MODAL"}


class SEAMS_TO_FUR_OT_reset_grain_direction(Operator):
    """Clear the selected pieces' grain direction and remove their arrows"""

    bl_idname = "seams_to_fur.reset_grain_direction"
    bl_label = "Reset Grain Direction"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return not jobs.busy() and obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        pieces = selection.targets(context, mesh_obj)
        for piece in pieces:
            _clear_grain_direction(context, mesh_obj, piece)
        self.report({"INFO"}, f"Grain direction reset for {', '.join(repr(p.name) for p in pieces)}")
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_reset_all_grain_directions(Operator):
    """Clear every piece's grain direction and remove all arrows"""

    bl_idname = "seams_to_fur.reset_all_grain_directions"
    bl_label = "Reset All Grain Directions"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        for piece in mesh_obj.seams_to_fur_pieces:
            _clear_grain_direction(context, mesh_obj, piece)
        self.report({"INFO"}, f"Grain direction reset for {len(mesh_obj.seams_to_fur_pieces)} piece(s)")
        return {"FINISHED"}


def grain_arrows_exist():
    """One shared collection across every source mesh in the scene (unlike
    the per-mesh 3D preview) - arrows are cheap and
    already built on-demand as each grain direction is set, so there's no
    refresh/cache concept here, just this existence check (for the panel
    to grey out the toggle when there's nothing to show/hide) and the
    visibility flip below."""
    coll = bpy.data.collections.get(GRAIN_ARROW_COLLECTION)
    return coll is not None and len(coll.objects) > 0


def grain_arrows_visible():
    coll = bpy.data.collections.get(GRAIN_ARROW_COLLECTION)
    return coll is not None and not coll.hide_viewport


class SEAMS_TO_FUR_OT_toggle_grain_arrows(Operator):
    """Show/hide every grain-direction arrow in the scene at once"""

    bl_idname = "seams_to_fur.toggle_grain_arrows"
    bl_label = "Toggle Grain Direction Arrows"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, context, properties):
        if not grain_arrows_exist():
            return "No grain direction arrows to show/hide yet"
        return "Hide all grain direction arrows" if grain_arrows_visible() else "Show all grain direction arrows"

    def execute(self, context):
        coll = bpy.data.collections.get(GRAIN_ARROW_COLLECTION)
        if coll is None or len(coll.objects) == 0:
            self.report({"WARNING"}, "No grain direction arrows to show/hide yet")
            return {"CANCELLED"}
        coll.hide_viewport = not coll.hide_viewport
        return {"FINISHED"}


_classes = (
    SEAMS_TO_FUR_OT_set_grain_direction,
    SEAMS_TO_FUR_OT_reset_grain_direction,
    SEAMS_TO_FUR_OT_reset_all_grain_directions,
    SEAMS_TO_FUR_OT_toggle_grain_arrows,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    if bpy.app.timers.is_registered(_run_pending_grain_fur):
        bpy.app.timers.unregister(_run_pending_grain_fur)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
