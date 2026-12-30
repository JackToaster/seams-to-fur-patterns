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

    flatten = _modules()[1]
    _clean_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0)
    sphere = bpy.context.active_object
    for scale in ((2, 2, 2), (-2, 2, 2)):
        sphere.scale = scale
        sphere.seams_to_fur_thickness_mm = 100.0
        bpy.context.view_layer.update()
        bm = flatten._evaluated_bmesh(bpy.context, sphere)
        radii = [(sphere.matrix_world @ v.co).length for v in bm.verts]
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
    assert error and "Piece 1" in error, error
    _flatten_all(mesh_obj)
    assert _export_error(mesh_obj) is None

    # None of these set the dirty flag on their own.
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
        assert [p.uuid for p in pieces if not p.flatten_dirty] == [wanted], f"{op} baked the wrong piece"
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
        from bl_ext.user_default.seams_to_fur.operators import appearance

        appearance.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    bpy.ops.seams_to_fur.refresh_fur_preview(density=20)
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
        appearance.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    assert bpy.ops.seams_to_fur.refresh_fur_preview(density=20) == {"FINISHED"}  # 12c
    assert bpy.ops.seams_to_fur.refresh_preview(kind="CUT") == {"FINISHED"}
    assert sorted(p.uuid for p in pieces) == uuids
    # Only the decoy, and the cut preview with its collection, are new.
    assert len(bpy.data.objects) == n_objects + 2, sorted(o.name for o in bpy.data.objects)
    assert len(bpy.data.collections) == n_collections + 1, sorted(c.name for c in bpy.data.collections)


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
        piece.flatten_dirty = True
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
            bpy.ops.seams_to_fur.refresh_preview(kind="CUT")
        flatten._flatten_finish(bpy.context, mesh_obj, state, results)
        assert all(p.flatten_dirty for p in mesh_obj.seams_to_fur_pieces)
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
    mesh_obj.seams_to_fur_pieces[0].flatten_dirty = True
    state = flatten._flatten_prepare(bpy.context, mesh_obj, None)
    results = {u: flatten._run_piece(state["binary_path"], v, f) for u, _n, v, f in state["pending"]}
    assert results
    assert bpy.ops.ed.undo() == {"FINISHED"}
    flatten._flatten_finish(bpy.context, mesh_obj, state, results)
    mesh_obj = bpy.data.objects["G"]
    assert len(_flatten_all(mesh_obj)) == 2
    assert _export_error(mesh_obj) is None

    # And if the mesh is gone altogether:
    mesh_obj.seams_to_fur_pieces[0].flatten_dirty = True
    state = flatten._flatten_prepare(bpy.context, mesh_obj, None)
    bpy.data.objects.remove(mesh_obj, do_unlink=True)
    errors = flatten._flatten_finish(bpy.context, None, state, {})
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
        piece.flatten_dirty = True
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
    assert any(p["fur_type"].startswith('1"') for p in _gather(mesh_obj)), "the export's label should read 1 inch"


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


@test("#12: syncing colors after a flatten updates the previews, and removed pieces leave nothing behind")
def test_previews_follow_flatten():
    _export, _flatten, links, preview, _seam_curve = _modules()
    mesh_obj = _grid()
    curve = _seam(mesh_obj, 0.0)
    for piece in _flatten_all(mesh_obj):
        piece.offset_mm = 5.0
    bpy.ops.seams_to_fur.sync_piece_colors()
    bpy.ops.seams_to_fur.refresh_preview(kind="SLICED")
    bpy.ops.seams_to_fur.refresh_preview(kind="DISTORTION")
    cut = links.preview_object(links.CUT_PREVIEW_COLLECTION_PREFIX, mesh_obj)
    assert any(e.use_seam for e in cut.data.edges)

    # A copy the user made of a flat piece isn't ours to delete.
    keep = mesh_obj.seams_to_fur_pieces[0].flat_object.copy()
    bpy.context.scene.collection.objects.link(keep)
    keep_name = keep.name
    bpy.data.objects.remove(curve)
    pieces = _flatten_all(mesh_obj)
    assert len(pieces) == 1
    bpy.ops.seams_to_fur.sync_piece_colors()
    cut = links.preview_object(links.CUT_PREVIEW_COLLECTION_PREFIX, mesh_obj)
    assert not any(e.use_seam for e in cut.data.edges), "the cut preview still shows the deleted seam"
    for prefix, count in ((links.SLICED_COLLECTION_PREFIX, 1), (links.DISTORTION_COLLECTION_PREFIX, 1)):
        assert len(links.get_collection(prefix, mesh_obj).objects) == count
    flats = [o.name for o in links.get_collection(links.PATTERN_COLLECTION_PREFIX, mesh_obj).objects]
    assert len(flats) == 2, f"expected one piece and its cut line, got {flats}"
    assert keep_name in bpy.data.objects


@test("#13: previews go stale when a seam or a modifier's target changes, not when nothing did")
def test_signature():
    _export, _flatten, links, preview, _seam_curve = _modules()

    def signature():
        bpy.context.view_layer.update()
        return preview.source_signature(mesh_obj)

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
        cutter.location.z -= 0.5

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

    _export, flatten, _links, preview, _seam_curve = _modules()
    mesh_obj = _grid()
    _activate(mesh_obj)
    original_find, original_cut = bff.find_binary, flatten.compute_islands

    def missing(_dir):
        raise bff.BFFError("no binary here")

    def no_cut(*_args):
        raise AssertionError("cut the mesh before checking for the binary")

    bff.find_binary, flatten.compute_islands = missing, no_cut
    try:
        for op, kwargs in (("flatten_all", {}), ("refresh_preview", {"kind": "DISTORTION"})):
            try:
                getattr(bpy.ops.seams_to_fur, op)(**kwargs)
                raise AssertionError(f"{op} should have reported an error")
            except RuntimeError as exc:
                assert "no binary here" in str(exc) and "Traceback" not in str(exc), exc
    finally:
        bff.find_binary, flatten.compute_islands = original_find, original_cut
    assert not mesh_obj.hide_get(), "a preview that couldn't be built must not hide the mesh"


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
        assert "not a single disk" in str(exc), exc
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
    from bl_ext.user_default.seams_to_fur.operators import appearance

    mesh_obj = _grid()
    piece = _flatten_all(mesh_obj)[0]
    piece.grain_anchor, piece.grain_direction = piece.sample_point, (1, 0, 0)
    assert links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED) is None
    piece.has_grain_direction = True
    appearance.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    bpy.ops.seams_to_fur.refresh_fur_preview(density=20)
    piece = mesh_obj.seams_to_fur_pieces[0]
    arrow = links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED)
    uv = links.sliced_object(mesh_obj, piece).data.uv_layers[0].data
    uv_before = [tuple(item.uv) for item in uv]
    assert max(v.co.x for v in arrow.data.vertices) > 0.05

    piece.grain_direction = (0, 1, 0)
    arrow = links.grain_arrow(mesh_obj, piece, links.ARROW_CURVED)
    assert max(v.co.y for v in arrow.data.vertices) > 0.05 > max(v.co.x for v in arrow.data.vertices)
    uv = links.sliced_object(mesh_obj, piece).data.uv_layers[0].data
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


@test("#22: drawing the panel reads the mesh at most once per panel")
def test_panel_signature_cost():
    from bl_ext.user_default.seams_to_fur.geometry import island_cache
    from bl_ext.user_default.seams_to_fur.ui import panels

    preview = _modules()[3]
    mesh_obj = _grid()
    _flatten_all(mesh_obj)
    for kind in preview.PREVIEW_KINDS:
        bpy.ops.seams_to_fur.refresh_preview(kind=kind)

    class Layout:
        """Accepts any layout call; every sub-layout is itself."""

        def __getattr__(self, _name):
            return lambda *_args, **_kwargs: self

    class FakePanel:
        layout = Layout()

    calls = []
    original = island_cache.compute_signature
    island_cache.compute_signature = lambda *args: calls.append(1) or original(*args)
    try:
        for panel in (panels.SEAMS_TO_FUR_PT_main, panels.SEAMS_TO_FUR_PT_appearance):
            calls.clear()
            panel.draw(FakePanel, bpy.context)
            assert len(calls) == 1, f"{panel.__name__} computed the signature {len(calls)} times"
    finally:
        island_cache.compute_signature = original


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
