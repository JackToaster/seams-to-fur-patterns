"""Render a synthetic RGB-D scan in Blender (run inside Blender, not the venv).

    blender -b --factory-startup --python render_blender.py -- subject.npz OUT_DIR [--samples N] [--seed S] [--every K]

Builds a textured room with furniture (features for background tracking),
places the subject mesh, and for each frame updates the subject's vertices and
the camera, rendering a multilayer EXR with Combined, Depth and Object Index
passes to OUT_DIR/exr/. ``bodyscan synth`` then converts these into a
sequence with realistic stereo depth noise.
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("subject")
ap.add_argument("out")
ap.add_argument("--samples", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args(argv)

data = np.load(args.subject)
faces, posed, cams = data["faces"], data["posed"], data["cams"]
import json
info = json.loads((Path(args.subject).parent / "measurements.json").read_text())
intr = info["intrinsics"]
rng = np.random.default_rng(args.seed + 1000)
out = Path(args.out)
(out / "exr").mkdir(parents=True, exist_ok=True)

scene = bpy.context.scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)


# ---------------------------------------------------------------- materials
def textured_material(name, base, scale, kind="noise", contrast=0.6):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.8
    tc = nt.nodes.new("ShaderNodeTexCoord")
    if kind == "brick":
        tex = nt.nodes.new("ShaderNodeTexBrick")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Color1"].default_value = (*[c * 1.1 for c in base], 1)
        tex.inputs["Color2"].default_value = (*[c * 0.6 for c in base], 1)
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        col = tex.outputs["Color"]
    else:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = 8
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = scale * 2.3
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = 0.5
        nt.links.new(noise.outputs["Fac"], mix.inputs[6])
        nt.links.new(vor.outputs["Distance"], mix.inputs[7])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[c * (1 - contrast) for c in base], 1)
        ramp.color_ramp.elements[1].color = (*[min(1, c * (1 + contrast)) for c in base], 1)
        nt.links.new(mix.outputs[2], ramp.inputs["Fac"])
        col = ramp.outputs["Color"]
    nt.links.new(col, bsdf.inputs["Base Color"])
    return mat


def box(name, loc, size, mat):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = [s / 2 for s in size]
    ob.data.materials.append(mat)
    return ob


# ---------------------------------------------------------------- room
W, H = 7.0, 2.8
floor_mat = textured_material("floor", (0.45, 0.35, 0.25), 3.0, "brick")
wall_mats = [textured_material(f"wall{i}", tuple(rng.uniform(0.3, 0.8, 3)), rng.uniform(1.5, 4.0)) for i in range(4)]
box("floor", (0, 0, -0.05), (W, W, 0.1), floor_mat)
box("ceiling", (0, 0, H + 0.05), (W, W, 0.1), wall_mats[0])
for i, (x, y, sx, sy) in enumerate([(W / 2, 0, 0.1, W), (-W / 2, 0, 0.1, W), (0, W / 2, W, 0.1), (0, -W / 2, W, 0.1)]):
    box(f"wall{i}", (x, y, H / 2), (sx, sy, H), wall_mats[i])
# furniture along the walls: geometry for ICP, texture for photometric terms
for i in range(10):
    side = i % 4
    along = rng.uniform(-2.8, 2.8)
    size = rng.uniform([0.4, 0.4, 0.4], [1.2, 0.8, 1.8])
    off = W / 2 - 0.2 - size[1] / 2 - rng.uniform(0, 0.4)
    loc = [(off, along), (-off, along), (along, off), (along, -off)][side]
    ob = box(f"furn{i}", (loc[0], loc[1], size[2] / 2), size if side >= 2 else size[[1, 0, 2]],
             textured_material(f"fm{i}", tuple(rng.uniform(0.2, 0.9, 3)), rng.uniform(2, 8)))
    ob.rotation_euler[2] = rng.uniform(-0.3, 0.3)

# lights
for x, y in [(1.5, 1.5), (-1.5, 1.5), (1.5, -1.5), (-1.5, -1.5)]:
    bpy.ops.object.light_add(type="AREA", location=(x, y, H - 0.05))
    L = bpy.context.active_object
    L.data.energy = 250
    L.data.size = 1.0
scene.world = bpy.data.worlds.new("w")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.3

# ---------------------------------------------------------------- subject
me = bpy.data.meshes.new("subject")
me.from_pydata(posed[0].tolist(), [], faces.tolist())
me.update()
for p in me.polygons:
    p.use_smooth = True
subj = bpy.data.objects.new("subject", me)
scene.collection.objects.link(subj)
subj.pass_index = 1
subj.data.materials.append(textured_material("skin", (0.75, 0.55, 0.45), 30.0, contrast=0.25))

# ---------------------------------------------------------------- camera
cam_data = bpy.data.cameras.new("cam")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = 36.0
cam_data.lens = intr["fx"] * 36.0 / intr["width"]
cam_data.clip_start = 0.05
cam_data.clip_end = 20
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

# ---------------------------------------------------------------- render settings
scene.render.engine = "CYCLES"
scene.cycles.samples = args.samples
scene.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
for dev_type in ("HIP", "NONE"):
    try:
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == dev_type]
        if dev_type == "NONE" or gpus:
            for d in prefs.devices:
                d.use = d.type == dev_type or dev_type == "NONE"
            scene.cycles.device = "GPU" if dev_type != "NONE" else "CPU"
            print("render device:", dev_type, [d.name for d in gpus])
            break
    except TypeError:
        continue
scene.render.resolution_x = intr["width"]
scene.render.resolution_y = intr["height"]
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
vl = scene.view_layers[0]
vl.use_pass_z = True
vl.use_pass_object_index = True
scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
scene.render.image_settings.color_depth = "32"
scene.render.image_settings.exr_codec = "ZIP"
scene.view_settings.view_transform = "Standard"
scene.cycles.filter_width = 0.01  # crisp index/depth edges (stereo has no AA either)

cv2bl = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
frames = list(range(0, len(cams), args.every))
if args.limit:
    frames = frames[: args.limit]
for i in frames:
    co = posed[i].reshape(-1)
    me.vertices.foreach_set("co", co)
    me.update()
    cam.matrix_world = Matrix(cams[i].tolist()) @ cv2bl
    scene.render.filepath = str(out / "exr" / f"{i:06d}.exr")
    bpy.ops.render.render(write_still=True)
    print(f"rendered {i}/{len(cams)}", flush=True)
