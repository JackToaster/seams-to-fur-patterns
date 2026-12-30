"""The cut: a source mesh divided along its seams into islands.

Making it is the expensive part of the whole pipeline, and flattening and
the preview all need the same one. get_cut() makes it once and keeps it
until the signature of what it was made from changes. A Cut is plain data,
independent of Blender, so it can be kept across undo and read from any
thread. Getting one never changes the scene or the piece list - see
operators.pieces for that.

Islands are computed in "sized" space: the mesh's local space with the
object's scale applied, so every length and area is a real one. Rotation and
position are left out, so moving an object doesn't change its pattern.
"""

import hashlib
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector

from ..geometry import curve_display, islands, mesh_cut, seam_network
from ..geometry.islands import TopologyError
from . import links

# Part of the signature. Increase it when the same input starts giving a
# different cut, so patterns from before are recognized as outdated.
CUT_VERSION = 2


@dataclass(frozen=True)
class Island:
    """One future pattern piece. Vertices along a cut that ends inside the
    island (a dart) are doubled, so the cut can open up."""

    verts: list  # sized space
    faces: list  # wound so that normals point outward
    centroid: tuple  # local space
    hash: str


@dataclass(frozen=True)
class Cut:
    signature: str
    islands: list
    # {(island a, island b): [run, ...]}, a run being the local-space points
    # along one stretch of seam between the two.
    seam_runs: dict
    to_local: Matrix  # sized space -> local space
    mirrored: bool  # negative object scale: local faces are wound backwards

    def local_geometry(self, island):
        """island's (vertices, faces) as they are on the source mesh."""
        verts = [tuple(self.to_local @ Vector(v)) for v in island.verts]
        return verts, [face[::-1] for face in island.faces] if self.mirrored else island.faces


_cuts = {}  # mesh session_uid -> Cut


def unit_scale(context):
    """Meters per scene unit."""
    return context.scene.unit_settings.scale_length or 1.0


def scale_matrix(mesh_obj):
    """Local space -> sized space: what's left of the object's world
    transform without its rotation and position."""
    matrix = mesh_obj.matrix_world
    _location, rotation, _scale = matrix.decompose()
    return rotation.to_matrix().transposed() @ matrix.to_3x3()


# --- Signature ---------------------------------------------------------------


def _array(collection, attribute, size, dtype):
    values = np.empty(len(collection) * size, dtype)
    collection.foreach_get(attribute, values)
    return values


def _hash_matrix(digest, matrix):
    # + 0.0 turns -0.0 into 0.0
    digest.update((np.round(np.array(matrix, np.float64), 5) + 0.0).tobytes())


def _hash_evaluated(digest, obj, depsgraph, edges):
    evaluated = obj.evaluated_get(depsgraph)
    # In Edit Mode the evaluated object's own data is from before the edit.
    editing = obj.mode == "EDIT"
    mesh = evaluated.to_mesh() if editing else evaluated.data
    digest.update(_array(mesh.vertices, "co", 3, np.float32))
    if edges:
        digest.update(_array(mesh.edges, "vertices", 2, np.int32))
    else:
        digest.update(_array(mesh.loops, "vertex_index", 1, np.int32))
        digest.update(_array(mesh.polygons, "loop_start", 1, np.int32))
    if editing:
        evaluated.to_mesh_clear()


def _has_edges(curve_obj, depsgraph):
    evaluated = curve_obj.evaluated_get(depsgraph)
    if curve_obj.mode != "EDIT":
        return len(evaluated.data.edges) > 0
    count = len(evaluated.to_mesh().edges)
    evaluated.to_mesh_clear()
    return count > 0


def compute_signature(mesh_obj, depsgraph):
    """Identifies everything the cut is made from: the mesh and its seams
    with all modifiers applied, and the settings that affect cutting. The
    seams' positions are taken relative to the mesh, so moving everything
    together changes nothing."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(b"%d" % CUT_VERSION)
    _hash_evaluated(digest, mesh_obj, depsgraph, edges=False)
    _hash_matrix(digest, scale_matrix(mesh_obj))
    thickness = mesh_obj.seams_to_fur_thickness_mm
    if thickness:
        digest.update(b"%.6f/%.6f" % (thickness, depsgraph.scene.unit_settings.scale_length))
    to_local = mesh_obj.matrix_world.inverted_safe()
    point, normal, has_mirror, merge_distance = curve_display.mirror_plane_for(mesh_obj)
    if has_mirror:
        _hash_matrix(digest, (to_local @ point, to_local.to_3x3() @ normal))
        digest.update(b"%.6f" % merge_distance)
    for curve_obj in links.find_seam_curves(mesh_obj):
        if not _has_edges(curve_obj, depsgraph):
            continue  # cuts nothing, so adding one doesn't outdate anything
        _hash_matrix(digest, to_local @ curve_obj.matrix_world)
        _hash_evaluated(digest, curve_obj, depsgraph, edges=True)
    return digest.hexdigest()


def current_signature(context, mesh_obj):
    """compute_signature with everything it reads brought up to date first:
    transforms set by a script, and edits still in Edit Mode."""
    for obj in (mesh_obj, *links.find_seam_curves(mesh_obj)):
        if obj.mode == "EDIT":
            obj.update_from_editmode()
    context.view_layer.update()
    return compute_signature(mesh_obj, context.evaluated_depsgraph_get())


# Counts scene changes, so that redrawing the panel (which happens whenever
# the mouse moves over it) doesn't have to read the whole mesh again.
_revision = 0
_drawn = {}  # mesh session_uid -> (revision, signature)


def signature_for_drawing(context, mesh_obj):
    """The current signature, without updating anything: that isn't allowed
    while drawing. None in Edit Mode, where it can't be known."""
    if any(obj.mode == "EDIT" for obj in (mesh_obj, *links.find_seam_curves(mesh_obj))):
        return None
    revision, signature = _drawn.get(mesh_obj.session_uid, (None, None))
    if revision != _revision:
        signature = compute_signature(mesh_obj, context.view_layer.depsgraph)
        _drawn[mesh_obj.session_uid] = (_revision, signature)
    return signature


# --- Cutting -----------------------------------------------------------------


def get_cut(context, mesh_obj):
    """The mesh's current cut. Raises TopologyError if it can't be cut."""
    links.migrate()
    _check_modifiers_evaluated(context, mesh_obj)
    signature = current_signature(context, mesh_obj)
    cut = _cuts.get(mesh_obj.session_uid)
    if cut is None or cut.signature != signature:
        cut = _cuts[mesh_obj.session_uid] = _make_cut(context, mesh_obj, signature)
    return cut


def _check_modifiers_evaluated(context, mesh_obj):
    """Blender ignores the modifiers of an object that's disabled in
    viewports. A mirrored seam would silently cut one side only."""

    def enabled(obj, layer_collection):
        collection = layer_collection.collection
        if layer_collection.exclude or collection.hide_viewport:
            return False
        return obj.name in collection.objects or any(enabled(obj, child) for child in layer_collection.children)

    for obj in (mesh_obj, *links.find_seam_curves(mesh_obj)):
        if not any(m.show_viewport for m in obj.modifiers):
            continue
        if obj.hide_viewport or not enabled(obj, context.view_layer.layer_collection):
            raise TopologyError(
                f"'{obj.name}' or its collection is disabled in viewports (the monitor icon in the "
                f"Outliner), so its modifiers can't be applied - enable it, or hide it with the eye icon instead"
            )


def _sized_bmesh(context, mesh_obj, scale):
    """mesh_obj with its modifiers applied, triangulated, in sized space and
    shelled outward by the material thickness."""
    evaluated = mesh_obj.evaluated_get(context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(evaluated.to_mesh())
    evaluated.to_mesh_clear()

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

    for v in bm.verts:
        v.co = scale @ v.co
    if scale.determinant() < 0.0:
        # Mirrors the shape without reversing its faces, which would leave
        # the pattern seen from the inside.
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.normal_update()

    thickness = mesh_obj.seams_to_fur_thickness_mm / 1000.0 / unit_scale(context)
    if thickness:
        offsets = [v.normal * thickness for v in bm.verts]
        for v, offset in zip(bm.verts, offsets):
            v.co += offset
        bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def _make_cut(context, mesh_obj, signature):
    scale = scale_matrix(mesh_obj)
    if abs(scale.determinant()) < 1e-12:
        raise TopologyError(f"'{mesh_obj.name}' has a scale of zero on some axis")
    to_local = scale.inverted()
    sized_from_world = scale.to_4x4() @ mesh_obj.matrix_world.inverted()

    depsgraph = context.evaluated_depsgraph_get()
    skeletons = []
    for curve_obj in links.find_seam_curves(mesh_obj):
        verts, edges = curve_display.evaluated_skeleton_geometry(curve_obj, depsgraph)
        if not edges:
            raise TopologyError(f"Seam curve '{curve_obj.name}' needs at least one edge")
        skeletons.append(([sized_from_world @ v for v in verts], edges))

    segment_length = curve_display.segment_length_for(mesh_obj)
    bm = _sized_bmesh(context, mesh_obj, scale)
    try:
        if skeletons:
            oversized = mesh_cut.check_oversized_faces(bm, segment_length)
            if oversized:
                print(
                    f"Seams to Fur Patterns: '{mesh_obj.name}' has {oversized} face(s) much larger than its "
                    f"seams' resample spacing ({segment_length:.4g}) - the cut may follow the seams' "
                    f"curvature less precisely than the preview suggests there. Consider subdividing the mesh more."
                )
            point, normal, has_mirror, merge_distance = curve_display.mirror_plane_for(mesh_obj)
            mirror = None
            if has_mirror:
                mirror = (sized_from_world @ point, sized_from_world.to_3x3() @ normal, merge_distance)
            seam_network.cut_seams(bm, skeletons, segment_length, mirror)

        seam_edges = mesh_cut.seam_edge_indices(bm)
        face_island, count = islands.isolate_islands(bm, seam_edges)
        if skeletons:
            # A cut can leave slivers on strongly curved surfaces. Fold
            # anything implausibly small back into its real neighbor.
            seam_edges = islands.merge_small_islands(bm, face_island, seam_edges, (segment_length * 0.25) ** 2)
            count = len(set(face_island.values()))

        faces_of = [[] for _ in range(count)]
        for face_index, island_id in face_island.items():
            faces_of[island_id].append(face_index)
        made = []
        for face_indices in faces_of:
            verts, faces = islands.split_island_for_flatten(bm, face_indices, seam_edges)
            centroid = to_local @ islands.island_centroid(bm, face_indices)
            made.append(Island(verts, faces, tuple(centroid), islands.island_hash(verts, faces)))
        runs = {
            pair: [[to_local @ co for co in run] for run in pair_runs]
            for pair, pair_runs in islands.find_seam_partners(bm, face_island, seam_edges).items()
        }
    finally:
        bm.free()
    return Cut(signature, made, runs, to_local, scale.determinant() < 0.0)


# --- Registration ------------------------------------------------------------


@persistent
def _scene_changed(*_args):
    global _revision
    _revision += 1


@persistent
def _file_loaded(*_args):
    _cuts.clear()
    _drawn.clear()
    _scene_changed()


def _handlers():
    handlers = bpy.app.handlers
    changes = (handlers.depsgraph_update_post, handlers.frame_change_post, handlers.undo_post, handlers.redo_post)
    return [(group, _scene_changed) for group in changes] + [(handlers.load_post, _file_loaded)]


def register():
    for group, function in _handlers():
        if function not in group:
            group.append(function)


def unregister():
    for group, function in _handlers():
        if function in group:
            group.remove(function)
    _cuts.clear()
    _drawn.clear()
