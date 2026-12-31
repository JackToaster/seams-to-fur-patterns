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
import json
import pickle
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector

from ..geometry import curve_display, cut_job
from ..geometry.islands import TopologyError
from . import links

# Part of the signature. Increase it when the same input starts giving a
# different cut, so patterns from before are recognized as outdated.
CUT_VERSION = 3


@dataclass(frozen=True)
class Island:
    """One future pattern piece. Vertices along a cut that ends inside the
    island (a dart) are doubled, so the cut can open up."""

    verts: list  # sized space
    faces: list  # wound so that normals point outward
    centroid: tuple  # local space
    hash: str
    problem: str  # why it can't be flattened, or empty
    area: float


@dataclass(frozen=True)
class Cut:
    signature: str
    islands: list
    # {(island a, island b): [run, ...]}, a run being the local-space points
    # along one stretch of seam between the two.
    seam_runs: dict
    to_local: Matrix  # sized space -> local space
    mirrored: bool  # negative object scale: local faces are wound backwards
    warnings: tuple = ()  # (message, local-space positions) pairs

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
    """The mesh's current cut, made right now if need be, which can take many
    seconds. Raises TopologyError if it can't be cut."""
    cut, signature = _cached(context, mesh_obj)
    if cut is None:
        job = _job_for(context, mesh_obj)
        cut = _store(mesh_obj, signature, job, cut_job.run(job))
    return cut


def cut_steps(context, mesh_obj, background):
    """A generator for operators.jobs, after which get_cut has nothing left to
    do. With background, another process does the cutting. Raises
    TopologyError like get_cut does."""
    mesh_uid = mesh_obj.session_uid
    for _attempt in range(3):
        cut, signature = _cached(context, mesh_obj)
        if cut is not None:
            return
        job = _job_for(context, mesh_obj)
        if not background:
            _store(mesh_obj, signature, job, cut_job.run(job))
            return
        result = yield from _run_elsewhere(job)
        # Anything may have happened meanwhile, even undo, which replaces
        # every object.
        mesh_obj = links.object_by_uid(mesh_uid)
        if mesh_obj is None:
            raise TopologyError("The source mesh was removed while it was being cut")
        _store(mesh_obj, signature, job, result)
        # Usually returns the next time around: that was the current mesh.
    raise TopologyError("The mesh or its seams kept changing while they were being cut - try again")


def remember_warnings(mesh_obj, cut):
    """Keeps the cut's warnings with the mesh, since the cut itself only
    lasts for the session."""
    text = json.dumps(cut.warnings) if cut.warnings else ""
    if mesh_obj.seams_to_fur_cut_warnings != text:
        mesh_obj.seams_to_fur_cut_warnings = text


def warnings_of(mesh_obj):
    """[(message, local-space positions)] from the last cut that was used."""
    text = mesh_obj.seams_to_fur_cut_warnings
    return json.loads(text) if text else []


def _cached(context, mesh_obj):
    """(cut, signature), cut being None if it has to be made."""
    links.migrate()
    _check_modifiers_evaluated(context, mesh_obj)
    signature = current_signature(context, mesh_obj)
    cut = _cuts.get(mesh_obj.session_uid)
    return (cut if cut is not None and cut.signature == signature else None), signature


def _store(mesh_obj, signature, job, result):
    scale = Matrix(job["scale"])
    cut = _cuts[mesh_obj.session_uid] = Cut(
        signature,
        [Island(*island) for island in result["islands"]],
        result["seam_runs"],
        scale.inverted(),
        scale.determinant() < 0.0,
        tuple(result["warnings"]),
    )
    return cut


def _run_elsewhere(job):
    """Generator that has cut_worker.py do the job. Closing it stops that."""
    process = None
    with tempfile.TemporaryDirectory(prefix="seams_to_fur_cut_", ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        (folder / "job.pickle").write_bytes(pickle.dumps(job))
        worker = Path(__file__).resolve().parents[1] / "cut_worker.py"
        try:
            with open(folder / "log.txt", "wb") as log:
                process = subprocess.Popen(
                    [bpy.app.binary_path, "--background", "--factory-startup", "--python-exit-code", "1",
                     "--python", str(worker), "--", str(folder)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            while process.poll() is None:
                try:
                    fraction = float((folder / "progress.txt").read_text())
                except (OSError, ValueError):
                    fraction = 0.0
                yield fraction, "Cutting the mesh"
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
        result = folder / "result.pickle"
        if not result.exists():
            print((folder / "log.txt").read_text(errors="replace"))
            raise TopologyError("Cutting the mesh failed unexpectedly - see the system console for details")
        return pickle.loads(result.read_bytes())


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


def _job_for(context, mesh_obj):
    """Everything geometry.cut_job needs to know, in a form that can be sent
    to another process."""
    scale = scale_matrix(mesh_obj)
    if abs(scale.determinant()) < 1e-12:
        raise TopologyError(f"'{mesh_obj.name}' has a scale of zero on some axis")
    sized_from_world = scale.to_4x4() @ mesh_obj.matrix_world.inverted()

    depsgraph = context.evaluated_depsgraph_get()
    skeletons = []
    for curve_obj in links.find_seam_curves(mesh_obj):
        verts, edges = curve_display.evaluated_skeleton_geometry(curve_obj, depsgraph)
        if not edges:
            raise TopologyError(f"Seam curve '{curve_obj.name}' needs at least one edge")
        skeletons.append(([tuple(sized_from_world @ v) for v in verts], edges))

    mirror = None
    if skeletons:
        point, normal, has_mirror, merge_distance = curve_display.mirror_plane_for(mesh_obj)
        if has_mirror:
            mirror = (tuple(sized_from_world @ point), tuple(sized_from_world.to_3x3() @ normal), merge_distance)

    evaluated = mesh_obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    corners = _array(mesh.loops, "vertex_index", 1, np.int32).tolist()
    starts = _array(mesh.polygons, "loop_start", 1, np.int32).tolist()
    job = {
        "name": mesh_obj.name,
        "verts": _array(mesh.vertices, "co", 3, np.float32).reshape(-1, 3).tolist(),
        "edges": _array(mesh.edges, "vertices", 2, np.int32).reshape(-1, 2).tolist(),
        "faces": [corners[a:b] for a, b in zip(starts, starts[1:] + [len(corners)])],
        "scale": [tuple(row) for row in scale],
        "thickness": mesh_obj.seams_to_fur_thickness_mm / 1000.0 / unit_scale(context),
        "skeletons": skeletons,
        "segment_length": curve_display.segment_length_for(mesh_obj),
        "mirror": mirror,
        "mm": unit_scale(context) * 1000.0,
    }
    evaluated.to_mesh_clear()
    return job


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
