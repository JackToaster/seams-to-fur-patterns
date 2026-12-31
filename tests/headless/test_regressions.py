"""Headless regression tests for the bugs found in the 2026-12-27
architecture review (docs/handoff-2026-12-27-bugs/), run via:

    blender --background --factory-startup --python tests/headless/test_regressions.py

Numbers in the test names are the review's bug numbers. Same small
assert-based runner as the other headless suites.
"""

import math
import sys
import tempfile
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ADDON_MODULE = "bl_ext.user_default.seams_to_fur"
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "bee_plush.blend"

_results = []


def test(name):
    def decorator(fn):
        _results.append((name, fn))
        return fn

    return decorator


def _modules():
    from bl_ext.user_default.seams_to_fur.operators import export_common, flatten, links, preview, seam_curve

    return export_common, flatten, links, preview, seam_curve


def _clean_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    units = bpy.context.scene.unit_settings
    units.system = "METRIC"
    units.scale_length = 1.0


def _activate(obj):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


def _grid(size=0.6, name="G"):
    _clean_scene()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=size)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _seam(mesh_obj, x, half=0.3, name="S"):
    seam_curve = _modules()[4]
    points = [Vector((x, -half, 0)), Vector((x, half, 0))]
    return seam_curve.create_seam_curve_object(bpy.context, mesh_obj, points, False, name=name)


def _flatten_all(mesh_obj):
    _activate(mesh_obj)
    assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
    return mesh_obj.seams_to_fur_pieces


def _gather(mesh_obj, allowance=None, warnings=None):
    export_common = _modules()[0]
    scale = export_common.blender_units_to_mm(bpy.context)
    return export_common.gather_piece_export_data(bpy.context, mesh_obj, scale, allowance, warnings)


def _area(points):
    n = len(points)
    return sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1] for i in range(n)) / 2


def _export_error(mesh_obj):
    """The error export_svg reports, or None if it exported."""
    _activate(mesh_obj)
    path = Path(tempfile.mkdtemp()) / "out.svg"
    try:
        assert bpy.ops.seams_to_fur.export_svg(filepath=str(path)) == {"FINISHED"}
    except RuntimeError as exc:
        assert not path.exists(), "a blocked export must not write a file"
        return str(exc)
    assert path.exists()
    return None


def _world_box(obj):
    bpy.context.view_layer.update()
    points = [obj.matrix_world @ v.co for v in obj.data.vertices]
    return (
        min(p.x for p in points), min(p.y for p in points),
        max(p.x for p in points), max(p.y for p in points),
    )


def _assert_no_overlap(mesh_obj):
    boxes = [_world_box(p.flat_object) for p in mesh_obj.seams_to_fur_pieces]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            overlap = a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
            assert not overlap, f"flat pieces overlap: {a} and {b}"


@test("#1: a seam allowance edit reaches the export and the viewport without a re-bake")
def test_allowance_edit():
    mesh_obj = _grid()
    piece = _flatten_all(mesh_obj)[0]
    sew_area = abs(_area(_gather(mesh_obj)[0]["boundary_mm"]))
    for allowance in (5.0, 20.0):
        piece.offset_mm = allowance
        cut = _gather(mesh_obj, allowance=3.0)[0]["cut_line_mm"]
        expected = (600 + 2 * allowance) ** 2
        assert abs(abs(_area(cut)) - expected) < expected * 0.002, f"{allowance}: {_area(cut)} vs {expected}"
        assert piece.cut_line is not None, "no cut line shown in the viewport"
        shown = abs(_area([p.co for p in piece.cut_line.data.splines[0].points])) * 1e6
        assert abs(shown - expected) < expected * 0.002, "the viewport's cut line is outdated"
        assert not piece.flatten_dirty
    assert abs(sew_area - 360000) < 400
    piece.offset_mm = 0.0
    assert piece.cut_line is None and not [o for o in bpy.data.objects if o.type == "CURVE"]
    assert _export_error(mesh_obj) is None


@test("#2: object scale counts - even, uneven, inherited, and with material thickness")
def test_object_scale():
    for scale, expected in (((2, 2, 2), 1.44), ((2, 1, 1), 0.72), ((0.5, 3, 1), 0.54)):
        mesh_obj = _grid()
        mesh_obj.scale = scale
        mesh_obj.rotation_euler = (0.3, 0.8, 1.1)
        _flatten_all(mesh_obj)
        area = abs(_area(_gather(mesh_obj)[0]["boundary_mm"])) / 1e6
        assert abs(area - expected) < expected * 0.002, f"scale {scale}: {area} m2, expected {expected}"

    mesh_obj = _grid()
    parent = bpy.data.objects.new("P", None)
    bpy.context.scene.collection.objects.link(parent)
    mesh_obj.parent = parent
    _flatten_all(mesh_obj)
    parent.scale = (2, 2, 2)
    assert _export_error(mesh_obj) is not None, "rescaling must make the baked pieces outdated"
    piece = _flatten_all(mesh_obj)[0]
    assert abs(abs(_area(_gather(mesh_obj)[0]["boundary_mm"])) / 1e6 - 1.44) < 0.003
    # Grain and notches look positions up in the mesh's local space.
    originals = piece.flat_object.data.attributes["seams_to_fur_orig_co"].data
    assert abs(max(abs(item.vector.x) for item in originals) - 0.3) < 1e-4

    from bl_ext.user_default.seams_to_fur.operators import cutting

    _clean_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0)
    sphere = bpy.context.active_object
    for scale in ((2, 2, 2), (-2, 2, 2)):
        sphere.scale = scale
        sphere.seams_to_fur_thickness_mm = 100.0
        bpy.context.view_layer.update()
        bm = cutting.cut_job._build_bmesh(cutting._job_for(bpy.context, sphere), cutting.scale_matrix(sphere))
        radii = [v.co.length for v in bm.verts]
        assert all(f.normal.dot(f.calc_center_median()) > 0 for f in bm.faces), "the surface is inside out"
        bm.free()
        assert all(abs(r - 2.1) < 1e-3 for r in radii), f"{scale}: radii {min(radii)}..{max(radii)}, expected 2.1"


@test("#2: a mirrored object (negative scale) exports a mirrored pattern")
def test_negative_scale():
    def handedness(scale_x):
        _clean_scene()
        # An L with unequal arms: no rotation turns it into its mirror image.
        outline = [(0, 0), (0.6, 0), (0.6, 0.1), (0.2, 0.1), (0.2, 0.3), (0, 0.3)]
        mesh = bpy.data.meshes.new("L")
        mesh.from_pydata([(x, y, 0) for x, y in outline], [], [list(range(6))])
        mesh_obj = bpy.data.objects.new("L", mesh)
        bpy.context.scene.collection.objects.link(mesh_obj)
        mesh_obj.scale.x = scale_x
        _flatten_all(mesh_obj)
        points = _gather(mesh_obj)[0]["boundary_mm"]
        if _area(points) < 0:
            points = points[::-1]
        # Going counter-clockwise, which side follows the 600 mm one?
        sides = [math.dist(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]
        longest = sides.index(max(sides))
        return sides[(longest + 1) % len(sides)]

    assert abs(handedness(1) - 100) < 3
    assert abs(handedness(-1) - 300) < 3


@test("#3: export is blocked, naming the pieces, when anything is out of date or failed")
def test_export_blocked():
    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    assert _export_error(mesh_obj) is None

    curve = _seam(mesh_obj, 0.0)
    error = _export_error(mesh_obj)
    assert error and "changed" in error, error
    pieces = _flatten_all(mesh_obj)
    assert _export_error(mesh_obj) is None
    pieces[1].baked_island_hash = ""
    error = _export_error(mesh_obj)
    assert error and pieces[1].name in error and pieces[0].name not in error, error
    _flatten_all(mesh_obj)

    curve.location.x = 0.1
    assert _export_error(mesh_obj), "moving the seam object went unnoticed"
    _flatten_all(mesh_obj)
    assert _export_error(mesh_obj) is None
    mesh_obj.data.vertices[0].co.x -= 0.05
    assert _export_error(mesh_obj), "editing the mesh went unnoticed"
    _flatten_all(mesh_obj)
    mesh_obj.seams_to_fur_thickness_mm = 2.0
    assert _export_error(mesh_obj), "changing the thickness went unnoticed"
    _flatten_all(mesh_obj)
    # Moving the whole model changes nothing about its pattern.
    for obj in (mesh_obj, curve):
        obj.location.y += 1.0
    assert _export_error(mesh_obj) is None
    try:
        bpy.ops.seams_to_fur.export_dxf(filepath=str(Path(tempfile.mkdtemp()) / "x.dxf"))
    except RuntimeError as exc:
        raise AssertionError(f"DXF export should be up to date too: {exc}")


@test("#3: a piece whose last flatten failed blocks the export, even if it was clean before")
def test_export_blocked_after_failure():
    flatten = _modules()[1]
    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    original = flatten._flatten_run_one

    def fail(*_args):
        raise ValueError("boom")

    flatten._flatten_run_one = fail
    try:
        bpy.ops.seams_to_fur.flatten_piece()
        raise AssertionError("expected flatten_piece to report an error")
    except RuntimeError as exc:
        assert "boom" in str(exc)
    finally:
        flatten._flatten_run_one = original
    error = _export_error(mesh_obj)
    assert error and "boom" in error, error


@test("#4: Flatten Piece and Reset Placement act on the selected piece after pieces are renumbered")
def test_flatten_piece_identity():
    for op in ("flatten_piece", "reset_placement"):
        mesh_obj = _grid()
        _seam(mesh_obj, 0.1)
        _flatten_all(mesh_obj)
        _seam(mesh_obj, -0.1, name="S2")
        _activate(mesh_obj)
        mesh_obj.seams_to_fur_active_piece_index = 1
        wanted = mesh_obj.seams_to_fur_pieces[1].uuid
        assert getattr(bpy.ops.seams_to_fur, op)() == {"FINISHED"}
        pieces = mesh_obj.seams_to_fur_pieces
        assert len(pieces) == 3
        assert not next(p for p in pieces if p.uuid == wanted).flatten_dirty, f"{op} baked the wrong piece"
        assert any(p.flatten_dirty for p in pieces if p.uuid != wanted), "only one piece was asked for"
        assert pieces[mesh_obj.seams_to_fur_active_piece_index].uuid == wanted, "the selection moved to another piece"


@test("#5: renaming the mesh, a seam or a piece disconnects nothing")
def test_renames():
    _export, _flatten, links, preview, seam_curve = _modules()
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    pieces = _flatten_all(mesh_obj)
    for piece in pieces:
        piece.grain_anchor, piece.grain_direction = piece.sample_point, (0, 1, 0)
        piece.has_grain_direction = True
        from bl_ext.user_default.seams_to_fur.operators import grain

        grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    bpy.ops.seams_to_fur.show_preview(mode="FUR", fur_density=20)
    uuids = sorted(p.uuid for p in pieces)
    n_objects, n_collections = len(bpy.data.objects), len(bpy.data.collections)

    mesh_obj.name, curve.name = "Renamed", "Other Seam"
    pieces[0].name = "Belly"
    pieces[0].flat_object.name = "whatever"
    assert _export_error(mesh_obj) is None, "a rename must not make anything outdated"
    # A new mesh taking the old name must not take over the seam.
    decoy = bpy.data.objects.new("G", bpy.data.meshes.new("G"))
    bpy.context.scene.collection.objects.link(decoy)

    pieces = _flatten_all(mesh_obj)
    seam_curve.refresh_display(bpy.context, curve, force=True)
    for piece in pieces:
        grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR", fur_density=20) == {"FINISHED"}  # 12c
    assert bpy.ops.seams_to_fur.show_preview(mode="DISTORTION") == {"FINISHED"}
    assert sorted(p.uuid for p in pieces) == uuids
    # Only the decoy is new.
    assert len(bpy.data.objects) == n_objects + 1, sorted(o.name for o in bpy.data.objects)
    assert len(bpy.data.collections) == n_collections, sorted(c.name for c in bpy.data.collections)


@test("#5: links survive saving and loading")
def test_links_survive_reload():
    mesh_obj = _grid()
    _seam(mesh_obj, 0.0)
    _flatten_all(mesh_obj)
    mesh_obj.name = "Renamed"
    path = str(Path(tempfile.mkdtemp()) / "x.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    mesh_obj = bpy.data.objects["Renamed"]
    assert _export_error(mesh_obj) is None, "an unchanged file must still count as up to date after a reload"
    assert len(_flatten_all(mesh_obj)) == 2


@test("#5: a file saved with name links is migrated on load, and then survives a rename")
def test_migrates_old_files():
    _export, _flatten, links, _preview, _seam_curve = _modules()
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    pieces = _flatten_all(mesh_obj)
    # Put everything back to how it was stored before links.py.
    tube = links.tube_for(curve)
    del tube[links.SEAM_CURVE_PROP]
    curve[links.SEAM_SOURCE_PROP] = "G"
    for coll in bpy.data.collections:
        for key in (links.KIND_PROP, links.SOURCE_PROP):
            if key in coll:
                del coll[key]
    for i, piece in enumerate(pieces):
        flat_obj = piece.flat_object
        name = flat_obj.name
        flat_obj[links.SOURCE_PROP] = "G"
        piece.flat_object = None
        piece.flattened_object = name
        # Grid offsets used to be in the vertices, all objects at the origin.
        for v in flat_obj.data.vertices:
            v.co += flat_obj.location
        flat_obj.location = (0, 0, 0)
    mesh_obj.seams_to_fur_cut_signature = ""
    boxes = [_world_box(p.flat_object or bpy.data.objects[p.flattened_object]) for p in pieces]

    path = str(Path(tempfile.mkdtemp()) / "old.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    mesh_obj = bpy.data.objects["G"]
    assert all(p.flat_object is not None for p in mesh_obj.seams_to_fur_pieces)
    mesh_obj.name = "Renamed"
    error = _export_error(mesh_obj)
    assert error and "Flatten All" in error, "can't know an old file's pieces are current"
    n_objects = len(bpy.data.objects)
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.baked_island_hash = ""
    pieces = _flatten_all(mesh_obj)
    assert len(pieces) == 2 and len(bpy.data.objects) == n_objects
    for before, piece in zip(boxes, pieces):
        after = _world_box(piece.flat_object)
        assert all(abs(a - b) < 2e-3 for a, b in zip(before, after)), f"piece jumped: {before} -> {after}"
    assert _export_error(mesh_obj) is None


@test("#5: the bundled example still opens, survives a rename, and exports after Flatten All")
def test_example_file():
    bpy.ops.wm.open_mainfile(filepath=str(EXAMPLE))
    mesh_obj = bpy.data.objects["Bee Body"]
    settings = sorted((p.uuid, tuple(p.color), p.fur_length) for p in mesh_obj.seams_to_fur_pieces)
    assert len(settings) == 8
    mesh_obj.name = "Renamed Bee"
    pieces = _flatten_all(mesh_obj)
    assert sorted((p.uuid, tuple(p.color), p.fur_length) for p in pieces) == settings
    assert _export_error(mesh_obj) is None


@test("#6: a seam moved while pieces flatten in the background leaves them marked outdated")
def test_edit_during_flatten():
    from bl_ext.user_default.seams_to_fur.operators import pieces

    flatten = _modules()[1]
    for refresh_preview in (True, False):
        mesh_obj = _grid()
        curve = _seam(mesh_obj, 0.0)
        _activate(mesh_obj)
        state = flatten._flatten_prepare(bpy.context, mesh_obj, None)
        results = {u: flatten._run_piece(state["binary_path"], v, f) for u, _n, v, f in state["pending"]}
        for v in curve.data.vertices:
            v.co.x = 0.15
        curve.data.update()
        if refresh_preview:
            bpy.ops.seams_to_fur.show_preview(mode="COLOR")
        flatten._flatten_finish(bpy.context, state, results)
        assert len(pieces.outdated(bpy.context, mesh_obj)) == 2
        assert _export_error(mesh_obj)
        _flatten_all(mesh_obj)
        areas = sorted(abs(_area(p["boundary_mm"])) for p in _gather(mesh_obj))
        assert abs(areas[0] - 90000) < 1500 and abs(areas[1] - 270000) < 1500, areas
        assert _export_error(mesh_obj) is None


@test("#7: undo while pieces flatten in the background doesn't break the finish step")
def test_undo_during_flatten():
    flatten = _modules()[1]
    mesh_obj = _grid()
    _seam(mesh_obj, 0.0)
    _activate(mesh_obj)
    bpy.ops.ed.undo_push(message="before")
    _flatten_all(mesh_obj)
    bpy.ops.ed.undo_push(message="flattened")
    mesh_obj = bpy.data.objects["G"]
    _activate(mesh_obj)
    mesh_obj.seams_to_fur_pieces[0].baked_island_hash = ""
    state = flatten._flatten_prepare(bpy.context, mesh_obj, None)
    results = {u: flatten._run_piece(state["binary_path"], v, f) for u, _n, v, f in state["pending"]}
    assert results
    assert bpy.ops.ed.undo() == {"FINISHED"}
    flatten._flatten_finish(bpy.context, state, results)
    mesh_obj = bpy.data.objects["G"]
    assert len(_flatten_all(mesh_obj)) == 2
    assert _export_error(mesh_obj) is None

    # And if the mesh is gone altogether:
    mesh_obj.seams_to_fur_pieces[0].baked_island_hash = ""
    state = flatten._flatten_prepare(bpy.context, mesh_obj, None)
    bpy.data.objects.remove(mesh_obj, do_unlink=True)
    errors = flatten._flatten_finish(bpy.context, state, {})
    assert errors and "removed" in errors[0]


@test("#8: Mirror Seam Curve mirrors about the mesh's own plane, not the world's")
def test_mirror_away_from_origin():
    seam_curve = _modules()[4]
    from bl_ext.user_default.seams_to_fur.geometry import curve_display

    mesh_obj = _grid()
    mesh_obj.location.x = 2.0
    mesh_obj.modifiers.new("M", "MIRROR")
    bpy.context.view_layer.update()
    points = [Vector((2.1, -0.3, 0)), Vector((2.1, 0.3, 0))]
    curve = seam_curve.create_seam_curve_object(bpy.context, mesh_obj, points, False)
    _activate(curve)
    assert bpy.ops.seams_to_fur.mirror_seam_curve() == {"FINISHED"}
    verts, _edges = curve_display.evaluated_skeleton_geometry(curve, bpy.context.evaluated_depsgraph_get())
    assert {round(v.x, 3) for v in verts} == {1.9, 2.1}


@test("#9: re-baking, adding and resetting pieces never stacks them")
def test_no_stacking():
    mesh_obj = _grid()
    _seam(mesh_obj, -0.1)
    _flatten_all(mesh_obj)
    _assert_no_overlap(mesh_obj)
    before = [_world_box(p.flat_object) for p in mesh_obj.seams_to_fur_pieces]
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.baked_island_hash = ""
    _flatten_all(mesh_obj)
    after = [_world_box(p.flat_object) for p in mesh_obj.seams_to_fur_pieces]
    assert all(abs(a - b) < 1e-5 for x, y in zip(before, after) for a, b in zip(x, y)), "a re-bake moved a piece"

    _seam(mesh_obj, 0.1, name="S2")
    _flatten_all(mesh_obj)
    assert len(mesh_obj.seams_to_fur_pieces) == 3
    _assert_no_overlap(mesh_obj)

    mesh_obj.seams_to_fur_active_piece_index = 1
    flat_obj = mesh_obj.seams_to_fur_pieces[1].flat_object
    flat_obj.location.x += 5.0
    flat_obj.rotation_euler.z = 1.0
    assert bpy.ops.seams_to_fur.reset_placement() == {"FINISHED"}
    assert mesh_obj.seams_to_fur_pieces[1].flat_object == flat_obj
    assert flat_obj.location.x < 4.0 and flat_obj.rotation_euler.z == 0.0
    _assert_no_overlap(mesh_obj)


@test("#10: allowance and fur length presets are real-world sizes at any unit scale")
def test_unit_scale():
    mesh_obj = _grid(size=600)
    bpy.context.scene.unit_settings.scale_length = 0.001
    _seam(mesh_obj, 0.0, half=300)
    pieces = _flatten_all(mesh_obj)
    _assert_no_overlap(mesh_obj)
    pieces[0].offset_mm = 5.0
    shown = abs(_area([p.co for p in pieces[0].cut_line.data.splines[0].points]))
    assert abs(shown - 610 * 310) < 610 * 310 * 0.01, shown
    mesh_obj.seams_to_fur_active_piece_index = 0
    assert bpy.ops.seams_to_fur.set_fur_length(length_m=0.0254) == {"FINISHED"}
    assert abs(pieces[0].fur_length - 25.4) < 1e-4
    assert any(p["fur_type"].startswith("25 mm") for p in _gather(mesh_obj)), "the export's label should read 25 mm"


@test("#11: a duplicated mesh gets pieces of its own, and leaves the original's alone")
def test_duplicated_mesh():
    mesh_obj = _grid()
    _seam(mesh_obj, 0.0)
    _flatten_all(mesh_obj)
    originals = {p.uuid: (p.flat_object, _world_box(p.flat_object)) for p in mesh_obj.seams_to_fur_pieces}

    # Just the mesh, without its seams.
    copy = mesh_obj.copy()
    copy.data = mesh_obj.data.copy()
    bpy.context.scene.collection.objects.link(copy)
    assert _export_error(copy), "the copy has no flat pieces of its own yet"
    pieces = _flatten_all(copy)
    assert len(pieces) == 1 and pieces[0].uuid not in originals
    assert pieces[0].flat_object not in [obj for obj, _box in originals.values()]

    # The mesh and its seam together (Shift-D).
    curve = next(o for o in bpy.data.objects if o.name == "S")
    _activate(mesh_obj)
    curve.select_set(True)
    bpy.ops.object.duplicate()
    copy = bpy.context.view_layer.objects.active
    assert copy != mesh_obj
    pieces = _flatten_all(copy)
    assert len(pieces) == 2 and not {p.uuid for p in pieces} & set(originals)

    _flatten_all(mesh_obj)
    for piece in mesh_obj.seams_to_fur_pieces:
        flat_obj, box = originals[piece.uuid]
        assert piece.flat_object == flat_obj and _world_box(flat_obj) == box
    assert _export_error(mesh_obj) is None


@test("#12: a removed piece leaves nothing behind, and the preview follows the cut")
def test_previews_follow_flatten():
    _export, _flatten, links, _preview, _seam_curve = _modules()
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    for piece in _flatten_all(mesh_obj):
        piece.offset_mm = 5.0
    bpy.ops.seams_to_fur.show_preview(mode="COLOR")
    assert len(links.preview_objects(mesh_obj)) == 2

    # A copy the user made of a flat piece isn't ours to delete.
    keep = mesh_obj.seams_to_fur_pieces[0].flat_object.copy()
    bpy.context.scene.collection.objects.link(keep)
    keep_name = keep.name
    bpy.data.objects.remove(curve)
    pieces = _flatten_all(mesh_obj)
    assert len(pieces) == 1
    assert len(links.preview_objects(mesh_obj)) == 1
    bpy.ops.seams_to_fur.show_preview(mode="COLOR")
    objs = links.preview_objects(mesh_obj)
    assert len(objs) == 1 and _world_box(objs[0])[0] < -0.29 and _world_box(objs[0])[2] > 0.29
    flats = [o.name for o in links.get_collection(links.PATTERN_COLLECTION_PREFIX, mesh_obj).objects]
    assert len(flats) == 2, f"expected one piece and its cut line, got {flats}"
    assert keep_name in bpy.data.objects


@test("#13: previews go stale when a seam or a modifier's target changes, not when nothing did")
def test_signature():
    from bl_ext.user_default.seams_to_fur.operators import cutting

    def signature():
        return cutting.current_signature(bpy.context, mesh_obj)

    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0, 0, 1))
    cutter = bpy.context.active_object
    boolean = mesh_obj.modifiers.new("B", "BOOLEAN")
    boolean.object = cutter
    mirror = curve.modifiers.new("M", "MIRROR")

    def move_seam():
        curve.location.x += 0.1

    def move_target():
        cutter.location.z -= 0.95

    def edit_target():
        cutter.data.vertices[0].co.x += 0.1

    def mirror_axis():
        mirror.use_axis = (False, True, False)

    def scale_mesh():
        mesh_obj.scale.x = 1.5

    for change in (move_seam, move_target, edit_target, mirror_axis, scale_mesh):
        before = signature()
        assert before == signature(), "the signature isn't stable"
        change()
        assert signature() != before, f"{change.__name__} went unnoticed"

    before = signature()
    mesh_obj.name, curve.name, cutter.name = "A", "B", "C"
    boolean.show_expanded = not boolean.show_expanded
    boolean.show_render = not boolean.show_render
    assert signature() == before, "a rename or UI toggle made everything stale"


@test("#15: a missing BFF binary is a normal error, reported before the cut")
def test_missing_binary():
    from bl_ext.user_default.seams_to_fur.backends import bff
    from bl_ext.user_default.seams_to_fur.operators import cutting

    mesh_obj = _grid()
    _activate(mesh_obj)
    original_find, original_cut = bff.find_binary, cutting.get_cut

    def missing(_dir):
        raise bff.BFFError("no binary here")

    def no_cut(*_args):
        raise AssertionError("cut the mesh before checking for the binary")

    bff.find_binary, cutting.get_cut = missing, no_cut
    try:
        try:
            bpy.ops.seams_to_fur.flatten_all()
            raise AssertionError("flatten_all should have reported an error")
        except RuntimeError as exc:
            assert "no binary here" in str(exc) and "Traceback" not in str(exc), exc
    finally:
        bff.find_binary, cutting.get_cut = original_find, original_cut


@test("#16: a tube with one lengthwise seam flattens to its unrolled rectangle")
def test_slit_tube():
    seam_curve = _modules()[4]
    _clean_scene()
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.1, depth=0.3, end_fill_type="NOTHING")
    tube = bpy.context.active_object
    try:
        bpy.ops.seams_to_fur.flatten_all()
        raise AssertionError("an uncut tube isn't a disk")
    except RuntimeError as exc:
        assert "more of a tube" in str(exc), exc
    # Down the middle of a flat side, off the mesh's own edges.
    angle = math.pi / 24
    r = 0.1 * math.cos(angle)
    points = [Vector((r * math.cos(angle), r * math.sin(angle), z)) for z in (-0.15, 0.15)]
    seam_curve.create_seam_curve_object(bpy.context, tube, points, False)
    assert len(_flatten_all(tube)) == 1
    area = abs(_area(_gather(tube)[0]["boundary_mm"]))
    expected = 24 * 2 * 100 * math.sin(math.pi / 24) * 300
    assert abs(area - expected) < expected * 0.01, f"{area} vs {expected}"


@test("#20: editing the grain direction directly moves the arrow and the fur")
def test_grain_edit():
    _export, _flatten, links, _preview, _seam_curve = _modules()
    from bl_ext.user_default.seams_to_fur.operators import grain

    mesh_obj = _grid()
    piece = _flatten_all(mesh_obj)[0]
    piece.grain_anchor, piece.grain_direction = piece.sample_point, (1, 0, 0)
    assert links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED) is None
    piece.has_grain_direction = True
    grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    bpy.ops.seams_to_fur.show_preview(mode="FUR", fur_density=20)
    piece = mesh_obj.seams_to_fur_pieces[0]
    arrow = links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED)
    uv = links.preview_object(mesh_obj, piece).data.uv_layers[0].data
    uv_before = [tuple(item.uv) for item in uv]
    assert max(v.co.x for v in arrow.data.vertices) > 0.05

    piece.grain_direction = (0, 1, 0)
    arrow = links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED)
    assert max(v.co.y for v in arrow.data.vertices) > 0.05 > max(v.co.x for v in arrow.data.vertices)
    uv = links.preview_object(mesh_obj, piece).data.uv_layers[0].data
    assert any((Vector(item.uv) - Vector(old)).length > 0.01 for item, old in zip(uv, uv_before))


@test("#21: an allowance that can't be applied is reported, and is no reason to call the piece outdated")
def test_impossible_allowance():
    from bl_ext.user_default.seams_to_fur.geometry import polygon_offset

    mesh_obj = _grid()
    piece = _flatten_all(mesh_obj)[0]
    piece.offset_mm = 5.0
    original = polygon_offset.offset_polygon

    def too_far(_points, distance):
        raise polygon_offset.OffsetError(f"can't offset by {distance}")

    polygon_offset.offset_polygon = too_far
    try:
        piece.offset_mm = 20.0
        assert piece.cut_line is None and piece.error_message, "an outdated cut line is still shown"
        warnings = []
        exported = _gather(mesh_obj, warnings=warnings)
        assert exported[0]["cut_line_mm"] is None
        assert len(warnings) == 1 and "Piece 1" in warnings[0], warnings
        assert _export_error(mesh_obj) is None
    finally:
        polygon_offset.offset_polygon = original
    piece.offset_mm = 5.0
    assert not piece.error_message and piece.cut_line is not None


@test("#22: drawing the panel reads the mesh at most once, and not at all if nothing changed")
def test_panel_signature_cost():
    from bl_ext.user_default.seams_to_fur.operators import cutting
    from bl_ext.user_default.seams_to_fur.ui import panels

    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    for mode in ("COLOR", "FUR", "DISTORTION"):
        bpy.ops.seams_to_fur.show_preview(mode=mode)

    class Layout:
        """Accepts any layout call; every sub-layout is itself."""

        labels = []

        def label(self, text="", **_kwargs):
            self.labels.append(text)

        def __getattr__(self, _name):
            return lambda *_args, **_kwargs: self

    class FakePanel:
        layout = Layout()

    def draw():
        calls.clear()
        Layout.labels.clear()
        for panel in (panels.SEAMS_TO_FUR_PT_main, panels.SEAMS_TO_FUR_PT_appearance):
            panel.draw(FakePanel, bpy.context)
        return len(calls), "Changed since the last flatten" in Layout.labels

    calls = []
    original = cutting.compute_signature
    cutting.compute_signature = lambda *args: calls.append(1) or original(*args)
    try:
        bpy.context.view_layer.update()
        reads, changed = draw()
        assert reads <= 1 and not changed
        assert draw() == (0, False)
        mesh_obj.data.vertices[0].co.x -= 0.1
        mesh_obj.data.update()
        bpy.context.view_layer.update()
        assert draw() == (1, True), "the panel doesn't show that the mesh changed"
        assert draw() == (0, True)
    finally:
        cutting.compute_signature = original


@test("#17: disabling the add-on removes every property it added")
def test_unregister_clean():
    _clean_scene()
    bpy.ops.preferences.addon_disable(module=ADDON_MODULE)
    try:
        leftovers = [name for name in dir(bpy.types.Object) if name.startswith("seams_to_fur")]
        assert not leftovers, leftovers
        handlers = bpy.app.handlers
        names = [f.__module__ for f in list(handlers.load_post) + list(handlers.depsgraph_update_post)]
        assert not [name for name in names if "seams_to_fur" in name], names
    finally:
        bpy.ops.preferences.addon_enable(module=ADDON_MODULE)


@test("looking at the preview never changes the piece list")
def test_preview_keeps_pieces():
    links = _modules()[2]
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    pieces = _flatten_all(mesh_obj)
    for i, piece in enumerate(pieces):
        piece.offset_mm = 5.0 + i
        piece.color = (0.1 * i, 0.5, 0.5, 1.0)

    def state():
        return [(p.uuid, p.name, p.offset_mm, tuple(p.color), p.flat_object.name) for p in pieces]

    before = state()
    # Mid-edit, the seam doesn't divide the mesh any more...
    for v in curve.data.vertices:
        v.co.y *= 0.5
    curve.data.update()
    for mode in ("COLOR", "DISTORTION", "FUR"):
        assert bpy.ops.seams_to_fur.show_preview(mode=mode) == {"FINISHED"}
        assert len(links.preview_objects(mesh_obj)) == 1
        assert state() == before, "a preview changed or removed pieces"
    # ...and finished, everything is as it was.
    for v in curve.data.vertices:
        v.co.y *= 2.0
    curve.data.update()
    _flatten_all(mesh_obj)
    assert state() == before

    # A part that isn't in the list yet is shown, but in gray.
    _seam(mesh_obj, 0.15, name="S2")
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    shown = links.preview_objects(mesh_obj)
    assert len(shown) == 3 and sum(links.PIECE_UUID_PROP not in o for o in shown) == 1 and state() == before
    assert len(_flatten_all(mesh_obj)) == 3
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    assert all(links.PIECE_UUID_PROP in o for o in links.preview_objects(mesh_obj))


@test("only the pieces a seam edit actually changed are flattened again")
def test_only_changed_pieces_reflatten():
    flatten = _modules()[1]
    mesh_obj = _grid()
    _seam(mesh_obj, 0.0)
    _flatten_all(mesh_obj)
    flattened = []
    original = flatten._flatten_run_one
    flatten._flatten_run_one = lambda *args: flattened.append(1) or original(*args)
    try:
        _flatten_all(mesh_obj)
        assert not flattened
        # Splits the right piece only.
        _seam(mesh_obj, 0.15, name="S2")
        assert len(_flatten_all(mesh_obj)) == 3
        assert len(flattened) == 2, f"{len(flattened)} pieces were flattened"
    finally:
        flatten._flatten_run_one = original
    assert _export_error(mesh_obj) is None


@test("a dart along the mesh's own edges makes its piece outdated")
def test_dart_on_existing_edges():
    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    seam_curve = _modules()[4]
    x = mesh_obj.data.vertices[0].co.x
    xs = sorted({round(v.co.x, 6) for v in mesh_obj.data.vertices})
    x = xs[len(xs) // 2]
    seam_curve.create_seam_curve_object(bpy.context, mesh_obj, [Vector((x, -0.3, 0)), Vector((x, 0.0, 0))], False)
    piece = mesh_obj.seams_to_fur_pieces[0]
    vertices = len(piece.flat_object.data.vertices)
    piece = _flatten_all(mesh_obj)[0]
    assert len(piece.flat_object.data.vertices) > vertices, "the dart wasn't cut open"


@test("distortion matches a known stretch, and needs an up-to-date flat piece")
def test_distortion_values():
    links = _modules()[2]
    mesh_obj = _grid()
    mesh_obj.scale = (2, 1, 1)
    piece = _flatten_all(mesh_obj)[0]

    def values():
        assert bpy.ops.seams_to_fur.show_preview(mode="DISTORTION") == {"FINISHED"}
        obj = links.preview_object(mesh_obj, mesh_obj.seams_to_fur_pieces[0])
        attribute = obj.data.attributes.get("seams_to_fur_distortion")
        return obj, [item.value for item in attribute.data] if attribute else None

    _obj, flat = values()
    assert all(abs(v - 1.0) < 1e-3 for v in flat), f"a flat sheet isn't distorted: {min(flat)}..{max(flat)}"
    for v in piece.flat_object.data.vertices:
        v.co.x *= 1.3
    _obj, stretched = values()
    assert all(abs(v - 1.3) < 2e-3 for v in stretched), f"{min(stretched)}..{max(stretched)}, expected 1.3"

    mesh_obj.data.vertices[0].co.x -= 0.1
    mesh_obj.data.update()
    obj, _values = values()
    assert obj.data.materials[0].name == "STF No Data", "showed distortion from an outdated flat piece"
    # Flattening brings a distortion preview that's on screen up to date.
    _flatten_all(mesh_obj)
    obj = links.preview_object(mesh_obj, mesh_obj.seams_to_fur_pieces[0])
    assert obj.data.materials[0].name != "STF No Data"
    assert abs(obj.data.attributes["seams_to_fur_distortion"].data[0].value - 1.0) < 2e-2


@test("seams that are disabled in viewports are reported if that would lose their modifiers")
def test_disabled_seam():
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.1)
    mirror = curve.modifiers.new("M", "MIRROR")
    mirror.mirror_object = mesh_obj
    assert len(_flatten_all(mesh_obj)) == 3
    coll = curve.users_collection[0]
    for hide, show in (
        (lambda: setattr(curve, "hide_viewport", True), lambda: setattr(curve, "hide_viewport", False)),
        (lambda: setattr(coll, "hide_viewport", True), lambda: setattr(coll, "hide_viewport", False)),
    ):
        hide()
        _activate(mesh_obj)
        try:
            bpy.ops.seams_to_fur.flatten_all()
            raise AssertionError("cut with a seam whose modifiers Blender ignores")
        except RuntimeError as exc:
            assert "disabled in viewports" in str(exc), exc
        assert len(mesh_obj.seams_to_fur_pieces) == 3
        show()
        assert _export_error(mesh_obj) is None
    # The eye icon is fine.
    curve.hide_set(True)
    assert _export_error(mesh_obj) is None and len(_flatten_all(mesh_obj)) == 3


def _count_pieces(mesh_obj, seams):
    seam_curve = _modules()[4]
    for i, (points, closed) in enumerate(seams):
        seam_curve.create_seam_curve_object(bpy.context, mesh_obj, [Vector(p) for p in points], closed, name=f"S{i}")
    return len(_flatten_all(mesh_obj))


@test("separate seams can cross, meet, and stop just short of each other")
def test_separate_seams_join():
    horizontal = ([(-0.3, 0.013, 0), (0.3, 0.041, 0)], False)
    vertical = ([(0.02, -0.3, 0), (-0.04, 0.3, 0)], False)
    assert _count_pieces(_grid(), [horizontal, vertical]) == 4
    assert _count_pieces(_grid(), [vertical, horizontal]) == 4

    main = ([(-0.3, 0.0, 0), (0.3, 0.0, 0)], False)
    for gap in (0.0, 0.0015, -0.0015):  # exact, short of it, past it
        branch = ([(0.05, gap, 0), (0.08, 0.3, 0)], False)
        assert _count_pieces(_grid(), [main, branch]) == 3, gap
        assert _count_pieces(_grid(), [branch, main]) == 3, gap
    # Two ends from opposite sides, not quite at the same spot.
    ends = [([(0.05, 0.001, 0), (0.08, 0.3, 0)], False), ([(0.051, -0.001, 0), (0.0, -0.3, 0)], False)]
    assert _count_pieces(_grid(), [*ends, main]) == 4
    # One seam continuing another.
    assert _count_pieces(_grid(), [([(-0.3, 0, 0), (0.01, 0.02, 0)], False), ([(0.011, 0.02, 0), (0.3, 0, 0)], False)]) == 2
    # An end that's clearly meant to stop short stays a dart.
    assert _count_pieces(_grid(), [main, ([(0.05, 0.02, 0), (0.08, 0.3, 0)], False)]) == 2


@test("the example's seams cut the same as separate objects as they do as one")
def test_separate_example_seams():
    _clean_scene()
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=0.1)
    body = bpy.context.active_object

    def loop(z):
        r = math.sqrt(0.01 - z * z)
        return [(r * math.cos(a), r * math.sin(a), z) for a in (2 * math.pi * i / 48 for i in range(48))]

    def lengthwise(angle, overshoot):
        lats = [-0.65 - overshoot + (1.3 + 2 * overshoot) * i / 16 for i in range(17)]
        return [(0.1 * math.cos(t) * math.cos(angle), 0.1 * math.cos(t) * math.sin(angle), 0.1 * math.sin(t)) for t in lats]

    heights = [0.1 * math.sin(t) for t in (-0.65, -0.2, 0.25, 0.65)]
    seams = [(loop(z), True) for z in heights]
    seams += [(lengthwise(0.07, 0.0), False), (lengthwise(0.07 + math.pi, 0.05), False)]
    assert _count_pieces(body, seams) == 8
    areas = [abs(_area(p["boundary_mm"])) for p in _gather(body)]
    assert abs(sum(areas) - 4 * math.pi * 100**2) < 4 * math.pi * 100**2 * 0.02


@test("a file with the old separate previews is cleaned up on load")
def test_retired_previews():
    links = _modules()[2]
    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    for kind, prefix in enumerate(links._RETIRED_COLLECTION_PREFIXES):
        coll = bpy.data.collections.new(f"{prefix}G")
        bpy.context.scene.collection.children.link(coll)
        coll[links.KIND_PROP], coll[links.SOURCE_PROP] = prefix, mesh_obj
        obj = bpy.data.objects.new(f"old{kind}", mesh_obj.data.copy())
        coll.objects.link(obj)
        links.tag(obj, mesh_obj)
    mine = bpy.data.objects.new("mine", None)
    coll.objects.link(mine)
    mesh_obj.hide_set(True)
    path = str(Path(tempfile.mkdtemp()) / "x.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    mesh_obj = bpy.data.objects["G"]
    assert not mesh_obj.hide_get(), "nothing left to look at"
    assert not [o.name for o in bpy.data.objects if o.name.startswith("old")]
    assert "mine" in bpy.data.objects, "deleted something the user put there"
    assert _export_error(mesh_obj) is None


@test("a seam that skims along a mesh edge has no gaps")
def test_seam_along_mesh_edge():
    # One of its vertices ends up exactly on an edge that isn't its own,
    # which used to leave the seam broken there.
    _clean_scene()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=2)
    sheet = bpy.context.active_object

    def height(x, y):
        return 0.5 * math.cos(x * 1.2) * math.cos(y * 1.1)

    for v in sheet.data.vertices:
        v.co.z = height(v.co.x, v.co.y)
    bpy.ops.object.shade_smooth()
    sheet.modifiers.new("Subdivision", "SUBSURF").levels = 1

    def line(a, b):
        points = [Vector(a).lerp(Vector(b), i / 9) for i in range(10)]
        return [(x, y, height(x, y)) for x, y in points], False

    main = line((-1.0, 0.1685), (1.0, 0.1685))
    branch = line((-0.5153, 0.1669), (-0.4954, -1.0))
    assert _count_pieces(sheet, [main, branch]) == 3


@test("deleting a seam takes its display tube with it, and leaves other seams' tubes alone")
def test_deleted_seam_takes_its_tube():
    _export, _flatten, links, _preview, seam_curve = _modules()
    mesh_obj = _grid()
    doomed, kept = _seam(mesh_obj, 0.0), _seam(mesh_obj, 0.4)
    doomed_tube, kept_tube = links.tube_for(doomed).name, links.tube_for(kept).name
    assert not links.orphan_tubes()

    # What the viewport's delete does: out of the scene, still in bpy.data.
    with bpy.context.temp_override(selected_objects=[doomed], selected_ids=[doomed]):
        bpy.ops.object.delete()
    assert [t.name for t in links.orphan_tubes()] == [doomed_tube]
    assert bpy.app.timers.is_registered(seam_curve._run_deferred_refreshes), "nothing noticed the delete"
    seam_curve._run_deferred_refreshes()
    assert doomed_tube not in bpy.data.objects and kept_tube in bpy.data.objects


@test("tubes left behind in a saved file are removed on load, and the display handlers survive it")
def test_leftover_tubes_removed_on_load():
    _export, _flatten, links, _preview, seam_curve = _modules()
    mesh_obj = _grid()
    gone, kept, old = _seam(mesh_obj, 0.0), _seam(mesh_obj, 0.4), _seam(mesh_obj, -0.4)
    names = [links.tube_for(c).name for c in (gone, kept, old)]
    del links.tube_for(old)[links.SEAM_CURVE_PROP]  # as older versions saved it
    mine = bpy.data.objects.new("mine", None)
    bpy.data.collections[links.TUBE_COLLECTION].objects.link(mine)
    bpy.data.objects.remove(gone)
    bpy.data.objects.remove(old)
    path = str(Path(tempfile.mkdtemp()) / "x.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    assert [name in bpy.data.objects for name in names] == [False, True, False]
    assert "mine" in bpy.data.objects
    handlers = bpy.app.handlers
    assert seam_curve._refresh_display_handler in handlers.depsgraph_update_post
    assert seam_curve._undo_handler in handlers.undo_post and seam_curve._undo_handler in handlers.redo_post


@test("an empty seam curve opens in Edit Mode, changes nothing, and cuts once it has edges")
def test_add_empty_seam_curve():
    import bmesh

    _export, _flatten, links, _preview, _seam_curve = _modules()
    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    bpy.context.view_layer.objects.active = mesh_obj
    assert bpy.ops.seams_to_fur.add_empty_seam_curve() == {"FINISHED"}
    curve = bpy.context.active_object
    assert curve.mode == "EDIT" and not curve.data.vertices and links.source_mesh(curve) == mesh_obj
    assert bpy.context.selected_objects == [curve]

    bpy.ops.object.mode_set(mode="OBJECT")
    assert _export_error(mesh_obj) is None, "an empty seam must not count as a change"
    bpy.context.view_layer.objects.active = curve
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(curve.data)
    size = max(mesh_obj.dimensions)
    bm.edges.new([bm.verts.new((0.0, y, 0.0)) for y in (-size, size)])
    bmesh.update_edit_mesh(curve.data)
    assert _export_error(mesh_obj) is not None
    bpy.ops.object.mode_set(mode="OBJECT")
    assert len(_flatten_all(mesh_obj)) == 2


def _circle_seam(mesh_obj, radius, center=(0.0, 0.0), n=24):
    points = [
        Vector((center[0] + radius * math.cos(2 * math.pi * i / n), center[1] + radius * math.sin(2 * math.pi * i / n), 0))
        for i in range(n)
    ]
    return _modules()[4].create_seam_curve_object(bpy.context, mesh_obj, points, True)


def _delete_faces(mesh_obj, unwanted):
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if unwanted(f.calc_center_median())], context="FACES")
    bm.to_mesh(mesh_obj.data)
    bm.free()


@test("holes: a closed seam leaves a hole the size of the piece inside it")
def test_hole_from_seam():
    mesh_obj = _grid(0.4)
    _circle_seam(mesh_obj, 0.06)
    pieces = _flatten_all(mesh_obj)
    assert len(pieces) == 2 and not any(p.error_message for p in pieces)

    inner, outer = sorted(_gather(mesh_obj, 5.0), key=lambda p: abs(_area(p["boundary_mm"])))
    assert not inner["holes_mm"] and len(outer["holes_mm"]) == 1
    hole = outer["holes_mm"][0]
    circle = math.pi * 60**2
    assert abs(abs(_area(outer["boundary_mm"])) - 400**2) < 400
    assert abs(abs(_area(hole["boundary_mm"])) - circle) < circle * 0.03
    assert abs(abs(_area(hole["cut_line_mm"])) - math.pi * 55**2) < circle * 0.03
    # Matching notches: into the hole on one side, out of the disk on the other.
    assert len(inner["notches_mm"]) == len(outer["notches_mm"]) == 3
    from bl_ext.user_default.seams_to_fur.export import notch

    for n in outer["notches_mm"]:
        start, end = notch.slit_for(outer, n)
        cx = sum(p[0] for p in hole["boundary_mm"]) / len(hole["boundary_mm"])
        cy = sum(p[1] for p in hole["boundary_mm"]) / len(hole["boundary_mm"])
        assert math.dist(end, (cx, cy)) < math.dist(start, (cx, cy)) - 4.0
    assert all(math.dist(outer["label_pos_mm"], p) > 5.0 for p in hole["boundary_mm"])
    assert not notch.point_in_polygon(outer["label_pos_mm"], hole["boundary_mm"])
    assert _export_error(mesh_obj) is None


@test("holes: an L-shaped hole doesn't distort a flat piece")
def test_hole_no_distortion():
    links = _modules()[2]
    mesh_obj = _grid(0.6)
    _delete_faces(mesh_obj, lambda c: (-0.2 < c.x < -0.1 and -0.2 < c.y < 0.2) or (-0.2 < c.x < 0.2 and -0.2 < c.y < -0.1))
    piece = _flatten_all(mesh_obj)[0]
    flat = links.flat_object(mesh_obj, piece).data
    original = flat.attributes["seams_to_fur_orig_co"].data
    for edge in flat.edges:
        a, b = edge.vertices
        real = (original[a].vector - original[b].vector).length
        assert abs((flat.vertices[a].co - flat.vertices[b].co).length - real) < real * 0.001
    gathered = _gather(mesh_obj)[0]
    assert len(gathered["holes_mm"]) == 1
    assert bpy.ops.seams_to_fur.show_preview(mode="DISTORTION") == {"FINISHED"}
    assert piece.cut_line is None
    piece.offset_mm = 5.0
    assert len(piece.cut_line.data.splines) == 2, "the hole has a cut line of its own"


@test("holes: too small for the allowance means marked, not cut, and a warning")
def test_hole_too_small():
    mesh_obj = _grid(0.4)
    _circle_seam(mesh_obj, 0.012)
    _flatten_all(mesh_obj)
    warnings = []
    outer = max(_gather(mesh_obj, 15.0, warnings), key=lambda p: abs(_area(p["boundary_mm"])))
    assert outer["cut_line_mm"] and outer["holes_mm"][0]["cut_line_mm"] is None
    assert any("too small for its seam allowance" in w for w in warnings), warnings


@test("holes: a dart running off a hole stays shut on a flat piece")
def test_hole_with_dart():
    seam_curve = _modules()[4]
    mesh_obj = _grid(0.6)
    _circle_seam(mesh_obj, 0.1)
    seam_curve.create_seam_curve_object(
        bpy.context, mesh_obj, [Vector((0.1, 0.0, 0)), Vector((0.2, 0.0, 0))], False
    )
    pieces = _flatten_all(mesh_obj)
    assert len(pieces) == 2 and not any(p.error_message for p in pieces), [p.error_message for p in pieces]
    outer = max(_gather(mesh_obj), key=lambda p: abs(_area(p["boundary_mm"])))
    assert abs(abs(_area(outer["boundary_mm"])) - 600**2) < 600


@test("holes: closing a one-edge nick next to polygons doesn't break the mesh")
def test_triangulate_reuses_no_edge():
    from collections import Counter

    from bl_ext.user_default.seams_to_fur.geometry import holes

    # Two polygons sharing the edges 0-1 and 1-2, like after closing a nick:
    # both would take the diagonal 0-2 if they could.
    verts = [(0, 0, 0), (1, 0, 0), (2, 0.2, 0), (1, 2, 0), (1, -2, 0), (0, -1, 0)]
    triangles = holes.triangulate(verts, [[2, 1, 0, 5, 4], [0, 1, 2, 3]])
    assert len(triangles) == 5
    edges = Counter(frozenset((t[i - 1], t[i])) for t in triangles for i in range(3))
    assert max(edges.values()) == 2, edges


def _failed(mesh_obj):
    links = _modules()[2]
    return {o for o in links.preview_objects(mesh_obj) if o.data.materials[0].name == "STF Can't Flatten"}


@test("a piece that can't be flattened stands out in the preview until it's fixed")
def test_failed_piece_highlight():
    seam_curve = _modules()[4]
    mesh_obj = _grid(0.6)
    _seam(mesh_obj, 0.0)
    # A cut on one side that reaches no edge.
    slit = seam_curve.create_seam_curve_object(
        bpy.context, mesh_obj, [Vector((0.15, -0.1, 0)), Vector((0.15, 0.1, 0))], False
    )
    _activate(mesh_obj)
    # Before anything was flattened.
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    (bad,) = _failed(mesh_obj)
    assert bad.show_in_front
    (label,) = _modules()[2].preview_labels(mesh_obj)
    assert label.show_name and label.name in ("Piece 1", "Piece 2"), label.name
    assert 0.1 < label.location.x < 0.2, "the name isn't on the failed piece"
    assert sum(v.co.x for v in bad.data.vertices) > 0.0, "the wrong half is highlighted"

    try:
        bpy.ops.seams_to_fur.flatten_all()
    except RuntimeError as exc:
        assert "doesn't reach its edge" in str(exc) and "magenta" in str(exc), exc
    else:
        raise AssertionError("expected an error")
    for mode in ("DISTORTION", "COLOR"):
        bpy.ops.seams_to_fur.show_preview(mode=mode)
        assert _failed(mesh_obj) == {bad}

    bpy.data.objects.remove(slit, do_unlink=True)
    _flatten_all(mesh_obj)
    assert not _failed(mesh_obj)
    assert not any(o.show_in_front for o in _modules()[2].preview_objects(mesh_obj))
    assert not _modules()[2].preview_labels(mesh_obj)


@test("a tube is refused rather than flattened into a ring, and highlighted")
def test_tube_refused():
    _clean_scene()
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.1, depth=0.3, end_fill_type="NOTHING")
    tube = bpy.context.active_object
    bpy.ops.seams_to_fur.show_preview(mode="COLOR")
    assert not _failed(tube), "not known until it's tried"
    try:
        bpy.ops.seams_to_fur.flatten_all()
        raise AssertionError("expected an error")
    except RuntimeError as exc:
        assert "more of a tube" in str(exc), exc
    assert len(_failed(tube)) == 1
    assert "failed to flatten" in _export_error(tube)



@test("cutting in another process gives the same result as cutting right here, and can be stopped")
def test_background_cut():
    from bl_ext.user_default.seams_to_fur.operators import cutting, jobs

    mesh_obj = _grid()
    _seam(mesh_obj, 0.05)
    bpy.context.view_layer.update()
    here = cutting.get_cut(bpy.context, mesh_obj)
    cutting._cuts.clear()
    steps = cutting.cut_steps(bpy.context, mesh_obj, True)
    fraction, text = next(steps)
    assert 0.0 <= fraction <= 1.0 and text
    jobs.finish(steps)
    assert mesh_obj.session_uid in cutting._cuts, "nothing was stored"
    there = cutting.get_cut(bpy.context, mesh_obj)
    assert there is not here and there.signature == here.signature
    assert there.islands == here.islands and there.seam_runs == here.seam_runs

    # Stopped halfway: the process is gone, and nothing was stored.
    cutting._cuts.clear()
    started = []
    original = cutting.subprocess.Popen

    def popen(*args, **kwargs):
        started.append(original(*args, **kwargs))
        return started[-1]

    cutting.subprocess.Popen = popen
    try:
        steps = cutting.cut_steps(bpy.context, mesh_obj, True)
        next(steps)
        steps.close()
    finally:
        cutting.subprocess.Popen = original
    assert len(started) == 1 and started[0].poll() is not None, "still running"
    assert not cutting._cuts


@test("a mesh edited or undone while another process cuts it is cut again, not given the old result")
def test_edit_during_background_cut():
    from bl_ext.user_default.seams_to_fur.operators import cutting, jobs

    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    bpy.context.view_layer.update()
    steps = cutting.cut_steps(bpy.context, mesh_obj, True)
    next(steps)
    for v in curve.data.vertices:
        v.co.x = 0.15
    curve.data.update()
    bpy.context.view_layer.update()
    jobs.finish(steps)
    cut = cutting._cuts[mesh_obj.session_uid]
    assert cut.signature == cutting.current_signature(bpy.context, mesh_obj)
    areas = sorted(i.area for i in cut.islands)
    assert abs(areas[0] - 0.09) < 1e-3 and abs(areas[1] - 0.27) < 1e-3, areas

    cutting._cuts.clear()
    steps = cutting.cut_steps(bpy.context, mesh_obj, True)
    next(steps)
    bpy.data.objects.remove(mesh_obj, do_unlink=True)
    try:
        jobs.finish(steps)
        raise AssertionError("expected an error")
    except cutting.TopologyError as exc:
        assert "removed" in str(exc)


@test("seam tubes can't be selected, also those in older files")
def test_tubes_not_selectable():
    links = _modules()[2]
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    tube = links.tube_for(curve)
    assert tube.hide_select and not curve.hide_select
    tube.hide_select = False
    tube.select_set(True)
    links.migrate()
    assert tube.hide_select and not tube.select_get()


@test("mirrored halves that aren't welded at the center are reported and marked, and only those")
def test_unwelded_center_warning():
    from bl_ext.user_default.seams_to_fur.operators import cutting, links

    def half_grid(offset, merge=True):
        """A mirrored grid with an opening at both ends of its center line,
        whose middle center vertices are offset from it."""
        mesh_obj = _grid()
        bm = bmesh.new()
        bm.from_mesh(mesh_obj.data)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.x < -1e-5], context="VERTS")
        for v in bm.verts:
            if abs(v.co.x) < 1e-5:
                v.co.x = offset if abs(v.co.y) < 0.12 else 0.0
        bm.to_mesh(mesh_obj.data)
        bm.free()
        mirror = mesh_obj.modifiers.new("Mirror", "MIRROR")
        mirror.merge_threshold = 0.0001
        mirror.use_mirror_merge = merge
        _seam(mesh_obj, 0.1)
        _flatten_all(mesh_obj)
        return mesh_obj

    for offset, merge in ((0.0, True), (0.00004, True), (0.0004, False)):
        assert cutting.warnings_of(half_grid(offset, merge)) == [], (offset, merge)

    for offset in (0.0004, -0.0004):  # a slit, or overlapping
        mesh_obj = half_grid(offset)
        warnings = cutting.warnings_of(mesh_obj)
        assert len(warnings) == 1 and "0.8 mm" in warnings[0][0], warnings
        assert len(warnings[0][1]) == 1 and abs(warnings[0][1][0][1]) < 0.12, warnings
        assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
        assert [label.name.split(".")[0] for label in links.preview_labels(mesh_obj)] == ["Not joined"]
        for v in mesh_obj.data.vertices:
            if abs(v.co.x) < 0.001:
                v.co.x = 0.0
        mesh_obj.data.update()
        _flatten_all(mesh_obj)
        assert cutting.warnings_of(mesh_obj) == [] and links.preview_labels(mesh_obj) == []


@test("a seam step that can't be connected is reported, but not one between two open edges")
def test_seam_gap_warning():
    from bl_ext.user_default.seams_to_fur.geometry import mesh_cut

    bm = bmesh.new()
    # Two overlapping sheets that share nothing.
    for x0, x1 in ((-1.0, 0.05), (-0.05, 1.0)):
        bm.faces.new([bm.verts.new((x, y, 0)) for x, y in ((x0, -1), (x1, -1), (x1, 1), (x0, 1))])
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    gaps = []
    mesh_cut.cut_path_into_mesh(bm, [Vector((-0.5, 0, 0)), Vector((0.5, 0.1, 0))], gaps=gaps)
    bm.free()
    assert len(gaps) == 1 and -0.5 < gaps[0].x < 0.6, gaps


def run_all():
    bpy.ops.preferences.addon_enable(module=ADDON_MODULE)

    failures = []
    for name, fn in _results:
        try:
            fn()
            print(f"PASS: {name}")
        except Exception:
            failures.append(name)
            print(f"FAIL: {name}")
            traceback.print_exc()

    total = len(_results)
    print(f"\n{total - len(failures)}/{total} tests passed")
    if failures:
        print("Failed: " + ", ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    run_all()
