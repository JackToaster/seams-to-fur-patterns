"""Body Scan Importer, run against the installed extension:

    blender --background --factory-startup --python tests/headless/test_body_scan_importer.py [-- RECONSTRUCTION_FOLDER]

Without a folder it uses a small made-up rig. With one, the poses are also compared
with the OBJ files that the reconstruction wrote.
"""

import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import addon_utils
import bpy

MODULE = "bl_ext.user_default.body_scan_importer"
ARMS = {"A-pose": 0.0, "T-pose": 45.0, "Standing": -20.0}  # degrees


def make_scan(folder):
    """A two-bone rig laid out like `bodyscan rig` writes it."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    link = bpy.context.scene.collection.objects.link
    me = bpy.data.meshes.new("Body")
    me.from_pydata([(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0.9)], [], [(0, 1, 2, 3)])
    body, rig = bpy.data.objects.new("Body", me), bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
    link(body), link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, tail in (("root", (0, 0, 1)), ("arm", (1, 0, 1))):
        b = rig.data.edit_bones.new(name)
        b.head, b.tail = (0, 0, 0 if name == "root" else 1), tail
    rig.data.edit_bones["arm"].parent = rig.data.edit_bones["root"]
    bpy.ops.object.mode_set(mode="OBJECT")
    body.vertex_groups.new(name="root").add([0, 1], 1, "ADD")
    body.vertex_groups.new(name="arm").add([2, 3], 1, "ADD")
    body.parent = rig
    body.modifiers.new("Armature", "ARMATURE").object = rig
    arm, root = rig.pose.bones["arm"], rig.pose.bones["root"]
    for name, deg in ARMS.items():
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        rig.animation_data_create().action = act
        arm.rotation_quaternion = (math.cos(math.radians(deg) / 2), 0, 0, math.sin(math.radians(deg) / 2))
        root.location = (0, deg / 1000, 0)
        for b in (arm, root):
            b.keyframe_insert("rotation_quaternion", frame=1)
        root.keyframe_insert("location", frame=1)
    folder.mkdir()
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "body_rigged.blend"))


def coords(body):
    bpy.context.view_layer.update()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [ev.matrix_world @ v.co for v in ev.data.vertices]


def apart(a, b):
    assert len(a) == len(b)
    return max((p - q).length for p, q in zip(a, b))


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable(MODULE, default_set=True)


def fails(fn, text):
    try:
        fn()
    except RuntimeError as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f"expected an error about {text!r}")


def test_import_and_every_pose(folder):
    fresh()
    assert bpy.ops.body_scan.import_rig(filepath=str(folder), pose="T") == {"FINISHED"}
    body = bpy.context.active_object
    rig = body.parent
    assert (body.name, rig.name) == (folder.name, folder.name + " Rig")
    assert not rig.animation_data or not rig.animation_data.action
    seen = {}
    for pose, obj in (("SCAN", "body_stance"), ("A", "body_apose"), ("T", "body_tpose")):
        assert bpy.ops.body_scan.apply_pose(pose=pose) == {"FINISHED"}
        seen[pose] = coords(body)
        if (folder / f"{obj}.obj").exists():
            bpy.ops.wm.obj_import(filepath=str(folder / f"{obj}.obj"))
            want = bpy.context.active_object
            off = apart(seen[pose], [want.matrix_world @ v.co for v in want.data.vertices])
            print(f"{pose} vs {obj}.obj: {1000 * off:.3f} mm")
            assert off < 0.0005
            bpy.data.objects.remove(want)
            bpy.context.view_layer.objects.active = body
    assert apart(seen["T"], seen["A"]) > 0.05 and apart(seen["SCAN"], seen["A"]) > 0.05
    for pose, want in seen.items():
        bpy.ops.body_scan.import_rig(filepath=str(folder), pose=pose)
        new = bpy.context.active_object
        assert apart(coords(new), want) < 1e-5, f"import as {pose}"
        bpy.data.objects.remove(new)
    # from the rig in Pose Mode too, over the user's own changes to any bone and channel
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    for b in rig.pose.bones:
        b.rotation_quaternion = (0.9, 0.3, 0.3, 0)
        b.scale, b.location = (2, 1, 1), (0.1, 0, 0)
    bpy.ops.body_scan.apply_pose(pose="SCAN")
    bpy.ops.object.mode_set(mode="OBJECT")
    assert apart(coords(body), seen["SCAN"]) < 1e-5


def test_two_scans_are_posed_separately(folder):
    fresh()
    bpy.ops.body_scan.import_rig(filepath=str(folder / "body_rigged.blend"), pose="A")
    first = bpy.context.active_object
    bpy.ops.body_scan.import_rig(filepath=str(folder), pose="A")
    second = bpy.context.active_object
    assert first != second and first.parent != second.parent
    before = coords(first)
    bpy.ops.body_scan.apply_pose(pose="T")
    assert apart(coords(first), before) == 0 and apart(coords(second), before) > 0.05


def test_poses_survive_saving(folder):
    fresh()
    bpy.ops.body_scan.import_rig(filepath=str(folder), pose="T")
    name, want = bpy.context.active_object.name, coords(bpy.context.active_object)
    bpy.ops.body_scan.apply_pose(pose="A")
    saved = Path(tempfile.mkdtemp()) / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(saved))
    bpy.ops.wm.open_mainfile(filepath=str(saved))
    bpy.ops.body_scan.apply_pose(pose="T")
    assert apart(coords(bpy.data.objects[name]), want) < 1e-6
    shutil.rmtree(saved.parent)


def test_scene_units(folder):
    fresh()
    bpy.ops.body_scan.import_rig(filepath=str(folder), pose="A")
    metres = coords(bpy.context.active_object)
    bpy.context.scene.unit_settings.scale_length = 0.001
    bpy.ops.body_scan.import_rig(filepath=str(folder), pose="A")
    assert apart([1000 * v for v in metres], coords(bpy.context.active_object)) < 0.5


def test_wrong_files_are_refused(folder):
    fresh()
    empty = Path(tempfile.mkdtemp())
    fails(lambda: bpy.ops.body_scan.import_rig(filepath=str(empty)), "bodyscan rig")
    (empty / "body_rigged.blend").write_text("not a blend file")
    fails(lambda: bpy.ops.body_scan.import_rig(filepath=str(empty)), "body_rigged.blend")
    (empty / "body_rigged.blend").unlink()
    bpy.ops.wm.save_as_mainfile(filepath=str(empty / "other.blend"), copy=True)
    fails(lambda: bpy.ops.body_scan.import_rig(filepath=str(empty / "other.blend")), "not a rigged body scan")
    assert not bpy.data.objects and not bpy.ops.body_scan.apply_pose.poll()
    shutil.rmtree(empty)


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    tmp = Path(tempfile.mkdtemp())
    folder = Path(args[0]).resolve() if args else tmp / "made-up"
    if not args:
        make_scan(folder)
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn(folder)
            print(f"ok   {name}")
        except Exception:
            failed += 1
            traceback.print_exc()
            print(f"FAIL {name}")
    shutil.rmtree(tmp)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(bool(failed))


main()
