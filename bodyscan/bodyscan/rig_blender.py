"""Runs inside Blender (see rig.py): rig.npz -> .blend with a skinned quad mesh."""

import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

src, target = sys.argv[sys.argv.index("--") + 1:]
d = np.load(src)
names = [str(n) for n in d["names"]]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

me = bpy.data.meshes.new("Body")
me.from_pydata(d["verts"].tolist(), [], d["quads"].tolist())
uv = me.uv_layers.new(name="UVMap")
uv.data.foreach_set("uv", d["uv"][d["uv_index"]].astype(np.float32).ravel())
me.shade_smooth()
me.validate()
body = bpy.data.objects.new("Body", me)
scene.collection.objects.link(body)

arm = bpy.data.armatures.new("Rig")
rig = bpy.data.objects.new("Rig", arm)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for n, h, t, p in zip(names, d["heads"], d["tails"], d["parents"]):
    b = arm.edit_bones.new(n)
    b.head, b.tail = Vector(h), Vector(t)
    b.align_roll(Vector((0, -1, 0)) if abs((b.tail - b.head).normalized().y) < 0.9 else Vector((0, 0, 1)))
    if p >= 0:
        b.parent = arm.edit_bones[names[p]]
bpy.ops.object.mode_set(mode="OBJECT")
arm.display_type = "STICK"
rig.show_in_front = True

groups = {"Fingers": ("finger", "metacarpal"), "Toes": ("toe",),
          "Face": ("eye", "jaw", "tongue", "oris", "levator", "special", "orbicularis", "risorius", "temporalis")}
sets = {k: arm.collections.new(k) for k in ("Body", *groups)}
for b in arm.bones:
    sets[next((k for k, v in groups.items() if b.name.startswith(v)), "Body")].assign(b)

for n in names:
    body.vertex_groups.new(name=n)
for v, (w, i) in enumerate(zip(d["weights"], d["weight_bones"])):
    for x, j in zip(w, i):
        if x > 0:
            body.vertex_groups[int(j)].add([v], float(x), "ADD")
body.parent = rig
body.modifiers.new("Armature", "ARMATURE").object = rig

rig.animation_data_create()
worst = 0.0
for k, (pose, D, want) in enumerate(zip(d["pose_names"], d["poses"], d["pose_verts"])):
    act = bpy.data.actions.new(str(pose))
    act.use_fake_user = True
    rig.animation_data.action = act
    M = {n: Matrix(D[j].tolist()) @ arm.bones[n].matrix_local for j, n in enumerate(names)}
    for j, n in enumerate(names):
        pb, p = rig.pose.bones[n], int(d["parents"][j])
        pb.rotation_mode = "QUATERNION"
        if p < 0:
            pb.matrix_basis = arm.bones[n].matrix_local.inverted() @ M[n]
        else:
            q = names[p]
            offset = arm.bones[q].matrix_local.inverted() @ arm.bones[n].matrix_local
            pb.matrix_basis = offset.inverted() @ M[q].inverted() @ M[n]
        pb.keyframe_insert("rotation_quaternion", frame=1)
        if p < 0:
            pb.keyframe_insert("location", frame=1)
    bpy.context.view_layer.update()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    co = np.empty(len(want) * 3, np.float32)
    ev.data.vertices.foreach_get("co", co)
    worst = max(worst, float(np.abs(co.reshape(-1, 3) - want).max()))
if worst > 0.0005:
    raise RuntimeError(f"the rig does not reproduce the fitted poses: {1000 * worst:.2f} mm off")
rig.animation_data.action = bpy.data.actions["A-pose"]
scene.frame_set(1)
scene.frame_end = 1
print(f"rig: {len(me.polygons)} faces, {sum(len(p.vertices) == 4 for p in me.polygons)} quads, {len(names)} bones, "
      f"poses {[str(p) for p in d['pose_names']]} within {1000 * worst:.3f} mm of the fit")
bpy.ops.wm.save_as_mainfile(filepath=target, compress=True)
