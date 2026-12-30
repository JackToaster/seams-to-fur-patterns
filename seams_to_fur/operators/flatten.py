import concurrent.futures
import math
import traceback

import bmesh
import bpy
from bpy.types import Operator
from mathutils import Matrix, Vector

from ..backends import bff
from ..geometry import (
    boundary,
    curve_display,
    island_cache,
    islands,
    layout,
    polygon_offset,
)
from . import links, target
from .links import PATTERN_COLLECTION_PREFIX
from .links import find_seam_curves as _find_seam_curves_for


def _addon_dir():
    import os

    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _face_area_3d(verts, face):
    # Fan-triangulate from vertex 0 for area, fine for the small convex-ish
    # faces produced by ordinary modeling; good enough for the global scale
    # correction below (not used for the flattening itself).
    if len(face) < 3:
        return 0.0
    area = 0.0
    v0 = Vector(verts[face[0]])
    for i in range(1, len(face) - 1):
        v1 = Vector(verts[face[i]])
        v2 = Vector(verts[face[i + 1]])
        area += (v1 - v0).cross(v2 - v0).length / 2.0
    return area


def _polygon_area_2d(points):
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i][0], points[i][1]
        x2, y2 = points[(i + 1) % n][0], points[(i + 1) % n][1]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _unit_scale(context):
    """Meters per scene unit."""
    return context.scene.unit_settings.scale_length or 1.0


def _scale_matrix(mesh_obj):
    """The part of mesh_obj's world transform that changes its shape (scale,
    and any shear inherited from a parent) as a 3x3 matrix, or None if
    there is none. Everything is cut and stored in the mesh's local space;
    this is what turns local coordinates into real-world size wherever that
    matters - flattening, material thickness, areas.

    Rotation is left out so that rotating an object doesn't change its
    pattern."""
    matrix = mesh_obj.matrix_world
    _loc, rotation, _scale = matrix.decompose()
    scale = rotation.to_matrix().transposed() @ matrix.to_3x3()
    if all(abs(scale[i][j] - (i == j)) < 1e-5 for i in range(3) for j in range(3)):
        return None
    if abs(scale.determinant()) < 1e-12:
        raise islands.TopologyError(f"'{mesh_obj.name}' has a scale of zero on some axis")
    # Rounded so float noise from the rotation can't mark pieces dirty.
    return Matrix([[round(value, 6) for value in row] for row in scale])


def _real_size_geometry(verts, faces, scale):
    """An island's geometry at real-world size, ready to flatten. A negative
    scale mirrors the shape without reversing its faces, so they're reversed
    here - otherwise the piece would come out seen from the inside."""
    if scale is None:
        return verts, faces
    verts = [tuple(scale @ Vector(v)) for v in verts]
    if scale.determinant() < 0.0:
        faces = [list(reversed(f)) for f in faces]
    return verts, faces


def _center_of(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def _place_new_flat_object(context, mesh_obj, piece, flat_obj, placement):
    """placement is where the piece's center goes in the grid layout; only
    used if mesh_obj.seams_to_fur_placement_mode is 'GRID' (non-overlapping,
    for exporting/printing). 'ORIGIN' puts the center where the curved
    piece's center is in 3D, for an "exploded view" against the model."""
    flat_obj.matrix_basis = Matrix.Identity(4)
    if mesh_obj.seams_to_fur_placement_mode == "ORIGIN":
        flat_obj.location = mesh_obj.matrix_world @ Vector(piece.sample_point)
    else:
        flat_obj.location = (placement[0], placement[1], 0.0)


def _build_or_update_flat_object(context, mesh_obj, piece, verts2d, faces, orig_verts_3d=None):
    """Creates or updates the piece's flat object. Its vertices are centered
    on its own origin, so where the piece sits is entirely in the object's
    transform: re-baking an existing object changes only its shape, and it
    stays wherever the automatic layout or the user put it. A new object
    still has to be placed - see _place_new_flat_object.

    orig_verts_3d, if given (same length/order as verts2d - the caller is
    responsible for reconciling this against BFF's own vertex numbering,
    which does NOT always match its input 1:1 - see _flatten_run_one), is
    stamped onto the flat mesh as a per-vertex "seams_to_fur_orig_co" attribute: the point's
    original pre-flatten position (mesh_obj's local space, pre-cut/curved
    surface). It's what maps grain directions, notches and fur between the
    curved and the flat piece."""
    center = _center_of(verts2d)
    centered = [(x - center[0], y - center[1], 0.0) for (x, y, _z) in verts2d]

    flat_obj = links.flat_object(mesh_obj, piece)
    if flat_obj is not None:
        flat_mesh = flat_obj.data
        if flat_mesh.vertices:
            # Files from before pieces were centered kept the grid offset
            # in the vertices. Move it to the object so the piece stays put.
            old = _center_of([v.co for v in flat_mesh.vertices])
            if math.hypot(*old) > 1e-4:
                flat_obj.location += flat_obj.matrix_basis.to_3x3() @ Vector((old[0], old[1], 0.0))
        flat_mesh.clear_geometry()
    else:
        name = f"{mesh_obj.name}.{piece.name}"
        flat_mesh = bpy.data.meshes.new(name)
        flat_obj = bpy.data.objects.new(name, flat_mesh)
        links.get_or_create_collection(context, PATTERN_COLLECTION_PREFIX, mesh_obj).objects.link(flat_obj)

    flat_mesh.from_pydata(centered, [], faces)
    flat_mesh.update()

    if orig_verts_3d is not None and len(orig_verts_3d) == len(centered):
        attr = flat_mesh.attributes.get("seams_to_fur_orig_co")
        if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_VECTOR":
            if attr is not None:
                flat_mesh.attributes.remove(attr)
            attr = flat_mesh.attributes.new("seams_to_fur_orig_co", "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", [c for co in orig_verts_3d for c in co])

    links.tag(flat_obj, mesh_obj, piece)
    piece.flat_object = flat_obj
    piece.flattened_object = ""
    return flat_obj


def _remove_cut_line(mesh_obj, piece):
    old = links.cut_line(mesh_obj, piece)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    piece.cut_line = None
    piece.cut_line_object = ""


def _update_cut_line(context, mesh_obj, piece, flat_obj, boundary_loop_2d):
    """The cut line shown in the viewport. Exports compute their own from
    the piece's boundary - see export_common."""
    if piece.offset_mm == 0.0:
        _remove_cut_line(mesh_obj, piece)
        return

    offset_units = piece.offset_mm / 1000.0 / _unit_scale(context)
    try:
        offset_points = polygon_offset.offset_polygon(boundary_loop_2d, offset_units)
    except polygon_offset.OffsetError as exc:
        _remove_cut_line(mesh_obj, piece)  # rather than show an outdated one
        raise RuntimeError(f"Piece '{piece.name}': {exc}") from exc

    curve_obj = links.cut_line(mesh_obj, piece)
    if curve_obj is not None:
        curve_data = curve_obj.data
        curve_data.splines.clear()
    else:
        curve_name = f"{flat_obj.name}.cut_line"
        curve_data = bpy.data.curves.new(curve_name, type="CURVE")
        curve_data.dimensions = "3D"
        curve_obj = bpy.data.objects.new(curve_name, curve_data)
        links.get_or_create_collection(context, PATTERN_COLLECTION_PREFIX, mesh_obj).objects.link(curve_obj)

    spline = curve_data.splines.new(type="POLY")
    spline.points.add(len(offset_points) - 1)
    for i, (x, y) in enumerate(offset_points):
        spline.points[i].co = (x, y, 0.0, 1.0)
    spline.use_cyclic_u = True

    curve_obj.parent = flat_obj
    piece.cut_line = curve_obj
    piece.cut_line_object = ""


def refresh_cut_line(context, mesh_obj, piece):
    """Redraws the piece's cut line after its seam allowance was edited.
    Needs only the already-flattened boundary, not a re-bake."""
    flat_obj = links.flat_object(mesh_obj, piece)
    if flat_obj is None:
        return
    try:
        loop = boundary.ordered_boundary_loop([list(p.vertices) for p in flat_obj.data.polygons])
        points = [flat_obj.data.vertices[i].co for i in loop]
        _update_cut_line(context, mesh_obj, piece, flat_obj, [(p.x, p.y) for p in points])
    except (RuntimeError, boundary.BoundaryError) as exc:
        piece.error_message = str(exc)
    else:
        # A piece that isn't dirty flattened fine, so the only thing its
        # error can have been about is an allowance that didn't fit.
        if not piece.flatten_dirty:
            piece.error_message = ""


def _evaluated_bmesh(context, mesh_obj):
    """Builds a BMesh from the object's fully evaluated (post-modifier)
    mesh, so e.g. a Subdivision Surface modifier's smoothed result gets
    flattened rather than the low-poly base cage. If seams_to_fur_thickness_mm is
    set, the surface is shelled outward along its normals by that amount
    first, so the flattened pattern accounts for material thickness (e.g.
    foam) instead of just the bare mesh surface."""
    depsgraph = context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()

    bm = bmesh.new()
    bm.from_mesh(eval_mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    eval_obj.to_mesh_clear()

    # Triangulate up front: geometry.mesh_cut's face-walking cut assumes
    # each face is planar (it projects points into a 2D basis derived from
    # the face's own normal+one vertex) to test path/edge crossings - a
    # generative modifier stack (Subdivision Surface, geometry nodes) can
    # leave genuinely non-planar n-gons, where that 2D projection doesn't
    # faithfully represent the face's real shape and can miss a crossing
    # that's geometrically really there (confirmed on a real mesh: several
    # percent of seam segments silently failed to find any exit on such
    # faces). Triangles are always exactly planar, removing the ambiguity
    # at the source rather than working around it in the cutter.
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces.ensure_lookup_table()

    thickness_mm = getattr(mesh_obj, "seams_to_fur_thickness_mm", 0.0)
    if thickness_mm:
        thickness_units = thickness_mm / 1000.0 / _unit_scale(context)
        # Offset at real-world size, so the thickness is the same all over
        # even if the object is scaled unevenly.
        scale = _scale_matrix(mesh_obj)
        if scale is not None:
            for v in bm.verts:
                v.co = scale @ v.co
            if scale.determinant() < 0.0:
                thickness_units = -thickness_units  # its normals now point inward
        bm.normal_update()
        offsets = [v.normal * thickness_units for v in bm.verts]
        for v, offset in zip(bm.verts, offsets):
            v.co += offset
        if scale is not None:
            to_local = scale.inverted()
            for v in bm.verts:
                v.co = to_local @ v.co
            bm.normal_update()

    return bm


def _active_piece_uuid(mesh_obj):
    index = mesh_obj.seams_to_fur_active_piece_index
    pieces = mesh_obj.seams_to_fur_pieces
    return pieces[index].uuid if 0 <= index < len(pieces) else None


def current_signature(context, mesh_obj, seam_curves=None):
    """island_cache.compute_signature with everything it reads brought up to
    date first: transforms set by a script, and edits still in Edit Mode."""
    if seam_curves is None:
        seam_curves = _find_seam_curves_for(mesh_obj)
    for obj in (mesh_obj, *seam_curves):
        if obj.mode == "EDIT":
            obj.update_from_editmode()
    context.view_layer.update()
    return island_cache.compute_signature(mesh_obj, seam_curves)


def compute_islands(context, mesh_obj, seam_curves=None):
    """Run the full expensive pipeline - build the evaluated+triangulated
    BMesh, resolve every seam curve into a real mesh cut, flood-fill into
    islands (folding away sliver islands), and reconcile
    mesh_obj.seams_to_fur_pieces with the islands found - returning ``(bm,
    face_island, seam_edges, island_count)``.

    Shared verbatim by flatten, distortion, and (on an island_cache miss)
    the color sync/preview operators, so all of them derive island
    membership identically - the numbering in face_island is what
    sync_piece_settings turns into piece_id, so it must not diverge between
    callers.

    Returns:
      - bm: the cut BMesh - the caller OWNS it and must bm.free() it.
      - face_island: dict face_index -> island_id (== piece_id).
      - seam_edges: set of bm edge indices marking the resolved cut.
      - island_count: number of islands (pieces).
    """
    links.migrate()
    links.ensure_own_identity(mesh_obj)
    if seam_curves is None:
        seam_curves = _find_seam_curves_for(mesh_obj)
    signature = current_signature(context, mesh_obj, seam_curves)
    scale = _scale_matrix(mesh_obj)

    bm = _evaluated_bmesh(context, mesh_obj)

    # resolve_curve_seam_edges returns actual BMEdge objects (not indices -
    # those go stale the moment anything else touches bm, and this function
    # calls it once per curve, mutating bm each time). BMEdge references
    # themselves stay valid handles across those later mutations even
    # though their .index does; ensure_lookup_table() + is_valid right
    # before use (below) is all that's needed to read a trustworthy .index
    # once every curve is done.
    seam_edge_objs = set()
    for curve_obj in seam_curves:
        seam_edge_objs |= islands.resolve_curve_seam_edges(bm, curve_obj, mesh_obj)

    bm.edges.ensure_lookup_table()
    seam_edges = {e.index for e in seam_edge_objs if e.is_valid}

    face_island, island_count = islands.isolate_islands(bm, seam_edges)
    if seam_curves:
        # Bodge for the thin sliver islands ribbon-based bisection can
        # occasionally leave on strongly curved surfaces (see
        # geometry.mesh_cut) - fold anything implausibly small back into
        # its real neighbor rather than treating it as its own piece.
        segment_length = curve_display.segment_length_for(mesh_obj)
        min_area = (segment_length * 0.25) ** 2
        seam_edges = islands.merge_small_islands(bm, face_island, seam_edges, min_area, scale)
        island_count = len(set(face_island.values()))

    active_uuid = _active_piece_uuid(mesh_obj)
    flat_objects_before = links.owned_flat_objects(mesh_obj)
    islands.sync_piece_settings(mesh_obj, bm, face_island, island_count, scale)
    islands.populate_seam_partners(mesh_obj, bm, face_island, seam_edges)
    links.remove_orphans(mesh_obj, flat_objects_before)
    mesh_obj.seams_to_fur_cut_signature = signature
    # Pieces are renumbered by the sync; keep the same one selected.
    for i, piece in enumerate(mesh_obj.seams_to_fur_pieces):
        if piece.uuid == active_uuid:
            mesh_obj.seams_to_fur_active_piece_index = i

    return bm, face_island, seam_edges, island_count


def _flatten_prepare(context, mesh_obj, piece_uuids):
    """Stage 1 (must run on the main thread - builds/reads a live bmesh):
    the cut/flood-fill, plus per-piece topology validation and island
    splitting down to plain vertex/face lists. Flattens every dirty piece,
    or exactly the pieces in piece_uuids if given. Returns a state dict to
    hand to _flatten_run_one (stage 2, safe to run on a background
    thread per piece - see that function) and then _flatten_finish
    (stage 3, main thread again).

    Raises bff.BFFError if the BFF binary is missing and
    islands.TopologyError if the seams can't be cut at all."""
    # First, so a missing binary doesn't cost a full cut to find out.
    binary_path = bff.find_binary(_addon_dir())

    # Pieces are given by UUID because this renumbers them.
    seam_curves = _find_seam_curves_for(mesh_obj)
    bm, face_island, seam_edges, island_count = compute_islands(context, mesh_obj, seam_curves)

    # Feed the appearance-side cache: after a bake, coloring by piece needs
    # exactly this mapping and shouldn't re-cut to get it.
    island_cache.store_from_islands(mesh_obj, seam_curves, bm, face_island)

    scale = _scale_matrix(mesh_obj)
    errors = []
    pending = []  # (piece_uuid, piece_name, verts_list, faces_local)
    island_hashes = {}

    if piece_uuids is not None and not piece_uuids <= {p.uuid for p in mesh_obj.seams_to_fur_pieces}:
        errors.append("The selected piece no longer exists since the seams changed - select a piece and try again")

    for piece in mesh_obj.seams_to_fur_pieces:
        if piece_uuids is not None and piece.uuid not in piece_uuids:
            continue
        if not piece.flatten_dirty and piece_uuids is None:
            continue

        piece.error_message = ""

        island_face_indices = [i for i, isl in face_island.items() if isl == piece.piece_id]
        # Duplicates vertices along any seam edges internal to this island
        # (e.g. a dart cut) so the cut can actually open up when flattened,
        # rather than BFF seeing a fully-connected mesh with no cut at all.
        verts_list, faces_local = islands.split_island_for_flatten(
            bm, island_face_indices, seam_edges
        )
        try:
            islands.validate_disk_topology(faces_local)
        except islands.TopologyError as exc:
            msg = str(exc)
            piece.error_message = msg
            piece.flatten_dirty = True
            errors.append(f"Piece '{piece.name}': {msg}")
            continue

        pending.append((piece.uuid, piece.name, *_real_size_geometry(verts_list, faces_local, scale)))
        island_hashes[piece.uuid] = piece.island_hash

    return {
        "bm": bm,
        "binary_path": binary_path,
        "pending": pending,
        "errors": errors,
        "scale": scale,
        "island_hashes": island_hashes,
        "signature": mesh_obj.seams_to_fur_cut_signature,
        "reset_placement": set(),
        # Not the object itself: undo replaces every object, and a reference
        # from before it is dead. This stays the same.
        "mesh_uid": mesh_obj.session_uid,
    }


def _mesh_from_state(state):
    return next((o for o in bpy.data.objects if o.session_uid == state["mesh_uid"]), None)


def _flatten_run_one(binary_path, verts_list, faces_local):
    """Stage 2, one piece: the BFF subprocess call plus all the pure-Python
    post-processing around it (scale correction, boundary loop ordering,
    orig-vertex reconciliation). Touches no bpy/bmesh data at all - just
    plain lists/tuples in, plain tuples out - which is what makes this the
    one piece of the pipeline safe to run on a background thread (see
    SEAMS_TO_FUR_OT_flatten_all, which runs one of these per piece on a
    ThreadPoolExecutor instead of one at a time on the main thread).

    Returns (out_verts, out_faces, loop_indices, orig_verts_3d,
    boundary_loop_2d). Raises bff.BFFError or boundary.BoundaryError on
    failure - the caller is responsible for turning that into a
    piece.error_message (each of those touches bpy data, so must happen
    back on the main thread)."""
    out_verts, out_faces = bff.flatten_island(binary_path, verts_list, faces_local)

    area_3d = sum(_face_area_3d(verts_list, f) for f in faces_local)
    area_2d = sum(_polygon_area_2d([out_verts[i] for i in f]) for f in out_faces)
    scale = math.sqrt(area_3d / area_2d) if area_2d > 1e-12 else 1.0
    out_verts = [(x * scale, y * scale, 0.0) for (x, y, _z) in out_verts]

    loop_indices = boundary.ordered_boundary_loop(out_faces)
    boundary_loop_2d = [(out_verts[i][0], out_verts[i][1]) for i in loop_indices]

    # BFF's out_verts/out_faces are NOT guaranteed to be verts_list/
    # faces_local 1:1 by index - BFF's own internal mesh only keeps
    # face-referenced vertices, so any vertex in verts_list that no
    # face actually uses (confirmed: split_island_for_flatten's wedge
    # grouping can produce one) is silently dropped, shifting every
    # later index. Rebuild the correspondence by FACE STRUCTURE
    # instead (out_faces and faces_local have the same face count and
    # per-face corner order, just possibly-renumbered vertex indices),
    # so each debugging attribute value still lands on the right
    # vertex regardless of any such drop/renumbering.
    orig_by_out_index = {}
    for face_out, face_orig in zip(out_faces, faces_local):
        for out_i, orig_i in zip(face_out, face_orig):
            orig_by_out_index[out_i] = verts_list[orig_i]
    orig_verts_3d = [orig_by_out_index.get(i, (0.0, 0.0, 0.0)) for i in range(len(out_verts))]

    return out_verts, out_faces, loop_indices, orig_verts_3d, boundary_loop_2d


def _run_piece(binary_path, verts_list, faces_local):
    """_flatten_run_one as a (result, error string) pair."""
    try:
        return _flatten_run_one(binary_path, verts_list, faces_local), None
    except (bff.BFFError, boundary.BoundaryError) as exc:
        return None, str(exc)
    except Exception as exc:
        # One bad piece must not take down the rest of the bake.
        return None, f"Unexpected error while flattening: {type(exc).__name__}: {exc}"


def _placements_for(context, mesh_obj, results, new_uuids):
    """Where each new piece's center goes in the grid layout, clear of the
    pieces that are already placed."""
    boundaries, occupied = [], []
    for piece in mesh_obj.seams_to_fur_pieces:
        if piece.uuid in results:
            out_verts, _faces, loop, *_rest = results[piece.uuid]
            cx, cy = _center_of(out_verts)
            boundaries.append((piece.uuid, [(out_verts[i][0] - cx, out_verts[i][1] - cy) for i in loop]))
        flat_obj = links.flat_object(mesh_obj, piece)
        if flat_obj is None or not flat_obj.data.vertices:
            continue
        if piece.uuid not in results:
            boundaries.append((piece.uuid, [(v.co.x, v.co.y) for v in flat_obj.data.vertices]))
        if piece.uuid not in new_uuids:
            occupied.append(layout.bbox_2d([flat_obj.matrix_world @ v.co for v in flat_obj.data.vertices]))
    units = _unit_scale(context)
    return layout.place_new_pieces(
        boundaries, new_uuids, occupied, layout.SHELF_WIDTH / units, layout.MARGIN / units
    )


def _flatten_finish(context, _mesh_obj, state, piece_results):
    """Stage 3 (main thread - builds real bpy objects): given
    piece_results (dict piece_uuid -> (stage-2 result tuple, error string),
    exactly one entry per item in state["pending"]), lays out and
    builds/updates every flat object + cut line, then frees state["bm"].
    Returns the accumulated error list.

    Anything may have happened since stage 1 if stage 2 ran in the
    background - seams moved, pieces re-synced by a preview, undo - so the
    mesh and its pieces are looked up again here."""
    try:
        return _build_results(context, state, piece_results)
    finally:
        _free_state(state)


def _free_state(state):
    bm = state.pop("bm", None)
    if bm is not None:
        bm.free()


def _build_results(context, state, piece_results):
    errors = list(state["errors"])
    mesh_obj = _mesh_from_state(state)
    if mesh_obj is None:
        return errors + ["The source mesh was removed while it was being flattened"]

    context.view_layer.update()  # flat objects' matrix_world is read below
    # If the mesh or seams changed since stage 1, these shapes are already
    # out of date and must stay marked so.
    changed_since = current_signature(context, mesh_obj) != state["signature"]
    to_local = state["scale"].inverted() if state["scale"] is not None else None

    results = {}
    for piece_uuid, _name, _verts, _faces in state["pending"]:
        result, err = piece_results.get(piece_uuid, (None, "missing result"))
        piece = next((p for p in mesh_obj.seams_to_fur_pieces if p.uuid == piece_uuid), None)
        if piece is None:
            continue
        if err is not None:
            piece.error_message = err
            piece.flatten_dirty = True
            errors.append(f"Piece '{piece.name}': {err}")
            continue
        results[piece_uuid] = result

    new_uuids = {
        p.uuid
        for p in mesh_obj.seams_to_fur_pieces
        if p.uuid in results and (p.uuid in state["reset_placement"] or links.flat_object(mesh_obj, p) is None)
    }
    placements = _placements_for(context, mesh_obj, results, new_uuids) if new_uuids else {}

    for piece in mesh_obj.seams_to_fur_pieces:
        if piece.uuid not in results:
            continue
        out_verts, out_faces, loop_indices, orig_verts, _boundary_2d = results[piece.uuid]
        if to_local is not None:
            orig_verts = [tuple(to_local @ Vector(v)) for v in orig_verts]

        flat_obj = _build_or_update_flat_object(context, mesh_obj, piece, out_verts, out_faces, orig_verts)
        if piece.uuid in new_uuids:
            _place_new_flat_object(context, mesh_obj, piece, flat_obj, placements[piece.uuid])

        verts = flat_obj.data.vertices
        try:
            _update_cut_line(
                context, mesh_obj, piece, flat_obj, [(verts[i].co.x, verts[i].co.y) for i in loop_indices]
            )
        except RuntimeError as exc:
            piece.error_message = str(exc)
            errors.append(str(exc))

        if links.grain_arrow(mesh_obj, piece, links.ARROW_FLAT) is not None:
            from . import appearance

            appearance.refresh_grain_arrow(context, mesh_obj, piece)

        piece.baked_island_hash = state["island_hashes"][piece.uuid]
        piece.flatten_dirty = changed_since or piece.island_hash != piece.baked_island_hash

    return errors


def _flatten_pieces(context, mesh_obj, piece_uuids, reset_placement=False):
    """Synchronous, single-call convenience wrapper - runs stages 1-3 back
    to back on the calling thread. What flatten_piece/reset_placement
    (single-piece, already fast enough not to need the background path) use,
    and what flatten_all itself falls back to in a headless/background
    context (no window - so no event loop available to drive the async modal
    path). Returns a list of errors."""
    try:
        state = _flatten_prepare(context, mesh_obj, piece_uuids)
    except (bff.BFFError, islands.TopologyError) as exc:
        return [str(exc)]
    if reset_placement:
        state["reset_placement"] = set(piece_uuids)
    piece_results = {
        piece_uuid: _run_piece(state["binary_path"], verts_list, faces_local)
        for piece_uuid, _piece_name, verts_list, faces_local in state["pending"]
    }
    return _flatten_finish(context, mesh_obj, state, piece_results)


class SEAMS_TO_FUR_OT_flatten_piece(Operator):
    """Re-flatten the active pattern piece"""

    bl_idname = "seams_to_fur.flatten_piece"
    bl_label = "Flatten Piece"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        if mesh_obj.seams_to_fur_active_piece_index >= len(mesh_obj.seams_to_fur_pieces):
            self.report({"ERROR"}, "No active piece selected")
            return {"CANCELLED"}
        piece = mesh_obj.seams_to_fur_pieces[mesh_obj.seams_to_fur_active_piece_index]
        # _flatten_pieces re-syncs (clears + rebuilds) seams_to_fur_pieces, which
        # invalidates this reference - don't touch `piece` after the call.
        piece_uuid, piece_name = piece.uuid, piece.name

        errors = _flatten_pieces(context, mesh_obj, {piece_uuid})
        if errors:
            self.report({"ERROR"}, "; ".join(errors))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Flattened '{piece_name}'")
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_flatten_all(Operator):
    """Re-flatten every piece that has changed since it was last flattened.

    Interactively (a real window is available), stage 2 of the pipeline -
    the per-piece BFF flattening, the one part that's genuinely independent
    per piece and touches no bpy/bmesh data at all (see _flatten_run_one) -
    runs on a background thread pool instead of one piece at a time on the
    main thread, and a modal timer drives waiting for it instead of
    blocking execute(), so Blender's UI (viewport redraws, other windows,
    the Esc key) stays responsive for however long that takes. Stage 1
    (compute_islands - the mesh cut/flood-fill) still runs synchronously up
    front regardless: it touches live bmesh/bpy data, which Blender's
    Python API isn't safe to touch from a background thread without a much
    larger refactor - so on a very heavy mesh there's still a real pause
    before the background part even starts.

    In a headless/background context (no window - e.g. the test suite),
    there's no event loop available to drive a modal timer at all, so this
    falls back to running every stage synchronously and returning
    immediately - identical in behavior/output to how this operator worked
    before it grew the background-thread path."""

    bl_idname = "seams_to_fur.flatten_all"
    bl_label = "Flatten All"
    bl_options = {"REGISTER", "UNDO"}

    _timer = None
    _executor = None
    _futures = None  # list[(piece_uuid, Future)]
    _state = None

    @classmethod
    def poll(cls, context):
        return target.resolve_mesh_obj(context) is not None

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)

        # bpy.app.background, not context.window is None - confirmed live
        # that -b/--background mode still has a (non-functional, no real
        # display) Window object in the default startup file, so
        # context.window is never actually None there; but there's no
        # windowing event loop running to ever call modal() in that mode
        # either, so a modal_handler_add()'d operator would just return
        # RUNNING_MODAL and hang forever - bpy.app.background is the
        # actual documented way to detect "no event loop available".
        if bpy.app.background or context.window is None:
            wm = context.window_manager
            wm.progress_begin(0, 1)
            try:
                errors = _flatten_pieces(context, mesh_obj, None)
            finally:
                wm.progress_end()
            return self._finish_report(mesh_obj, errors)

        try:
            self._state = _flatten_prepare(context, mesh_obj, None)
        except (bff.BFFError, islands.TopologyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        pending = self._state["pending"]

        if not pending:
            errors = _flatten_finish(context, mesh_obj, self._state, {})
            return self._finish_report(mesh_obj, errors)

        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(pending)))
        self._futures = [
            (
                piece_uuid,
                self._executor.submit(_run_piece, self._state["binary_path"], verts_list, faces_local),
            )
            for piece_uuid, _name, verts_list, faces_local in pending
        ]

        wm = context.window_manager
        wm.progress_begin(0, len(self._futures))
        self._timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self._cleanup(context)
            self.report({"WARNING"}, "Flatten All cancelled")
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        done_count = sum(1 for _uuid, future in self._futures if future.done())
        context.window_manager.progress_update(done_count)
        if done_count < len(self._futures):
            return {"PASS_THROUGH"}

        state = self._state
        try:
            piece_results = {piece_uuid: future.result() for piece_uuid, future in self._futures}
            errors = _flatten_finish(context, None, state, piece_results)
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, f"Flatten All failed: {exc}")
            return {"CANCELLED"}
        finally:
            self._cleanup(context)
        return self._finish_report(_mesh_from_state(state), errors)

    def cancel(self, context):
        self._cleanup(context)

    def _cleanup(self, context):
        context.window_manager.progress_end()
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._futures = None
        if self._state is not None:
            _free_state(self._state)
            self._state = None

    def _finish_report(self, mesh_obj, errors):
        n_pieces = len(mesh_obj.seams_to_fur_pieces) if mesh_obj is not None else 0
        if errors:
            self.report({"ERROR"}, "; ".join(errors))
            if len(errors) >= n_pieces:
                return {"CANCELLED"}
        self.report({"INFO"}, f"Flattened {n_pieces - len(errors)}/{n_pieces} pieces")
        return {"FINISHED"}


class SEAMS_TO_FUR_OT_reset_placement(Operator):
    """Reset the active piece's flattened object back to the automatic grid layout"""

    bl_idname = "seams_to_fur.reset_placement"
    bl_label = "Reset Placement"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        mesh_obj = target.resolve_mesh_obj(context)
        piece_uuid = _active_piece_uuid(mesh_obj)
        if piece_uuid is None:
            self.report({"ERROR"}, "No active piece selected")
            return {"CANCELLED"}

        errors = _flatten_pieces(context, mesh_obj, {piece_uuid}, reset_placement=True)
        if errors:
            self.report({"ERROR"}, "; ".join(errors))
            return {"CANCELLED"}
        return {"FINISHED"}


_classes = (
    SEAMS_TO_FUR_OT_flatten_piece,
    SEAMS_TO_FUR_OT_flatten_all,
    SEAMS_TO_FUR_OT_reset_placement,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
