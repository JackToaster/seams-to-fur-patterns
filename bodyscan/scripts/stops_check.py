"""Fit vs scan for a stops reconstruction: stops_check.py SCAN OUT -> OUT/check.png
Prints signed point-to-surface distance (mm, + = scan outside the fitted body) and
renders the fitted body per stop with the scan points coloured by it (red +10, blue -10)."""
import sys
import cv2, numpy as np, open3d as o3d, open3d.core as o3c, torch
from bodyscan.body import Body
from bodyscan.seq import Sequence
from bodyscan.stops import camera_pose, find_floor, load_stops, stop_points

torch.set_num_threads(1)
seq, out = Sequence.load(sys.argv[1]), sys.argv[2]
depths, empty, info = load_stops(seq)
intr = seq.intrinsics
cam = camera_pose(*find_floor(empty, intr, np.array(info["down"], float)))
frames, _ = stop_points(depths, empty, intr, cam)
fit = np.load(f"{out}/fit.npz")
body = Body()
F = body.faces_np
w = body.model.vertex_bone_weights.numpy(); idx = body.model.vertex_bone_indices.numpy()
dom = np.array(body.bone_labels)[idx[np.arange(len(idx)), w.argmax(1)]]
groups = {"torso": ("spine", "breast", "clavicle", "shoulder"), "pelvis": ("pelvis", "root"), "thigh": ("upperleg",), "shank": ("lowerleg",),
          "foot": ("foot", "toe"), "upperarm": ("upperarm",), "forearm": ("lowerarm",), "neck": ("neck",), "head": ("head", "jaw", "eye")}
part = np.full(len(dom), "other", object)
for g, pre in groups.items():
    part[[d.startswith(pre) for d in dom]] = g
Km = np.array([[intr.fx, 0, intr.cx + .5], [0, intr.fy, intr.cy + .5], [0, 0, 1]])
allr, allp, tiles = [], [], []
for f in frames:
    V = fit["posed"][f.index].astype(np.float32)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3c.Tensor(V), o3c.Tensor(F.astype(np.uint32)))
    r = sc.compute_signed_distance(o3c.Tensor(f.pts)).numpy() * 1000
    tri = sc.compute_closest_points(o3c.Tensor(f.pts))["primitive_ids"].numpy()
    allr.append(r); allp.append(part[F[tri, 0]])
    print(f"stop {f.index}: median {np.median(r):+5.1f}  |r| median {np.median(abs(r)):4.1f}  p90 {np.percentile(abs(r), 90):5.1f} mm")
    a = sc.cast_rays(sc.create_rays_pinhole(o3c.Tensor(Km), o3c.Tensor(np.linalg.inv(cam)), intr.width, intr.height))
    n = a["primitive_normals"].numpy()
    img = np.where(np.isfinite(a["t_hit"].numpy())[..., None], 60 + 150 * abs(n @ cam[:3, 2])[..., None], 25).repeat(3, -1).astype(np.uint8)
    side = img.copy()
    p = (f.pts - cam[:3, 3]) @ cam[:3, :3]
    u = np.round(p[:, 0] / p[:, 2] * intr.fx + intr.cx).astype(int).clip(0, intr.width - 1)
    v = np.round(p[:, 1] / p[:, 2] * intr.fy + intr.cy).astype(int).clip(0, intr.height - 1)
    c = np.clip(r / 10, -1, 1)
    side[v, u] = np.stack([255 * np.clip(1 + c, 0, 1), 255 * (1 - abs(c)), 255 * np.clip(1 - c, 0, 1)], 1)
    k = seq.meta["rotate_deg"] // 90
    tiles.append(np.hstack([cv2.resize(np.rot90(x, k).copy(), None, fx=.45, fy=.45, interpolation=cv2.INTER_AREA)[:, 60:300] for x in (img, side)]))
r, q = np.concatenate(allr), np.concatenate(allp)
for g in [*groups, "other"]:
    if (q == g).any():
        print(f"  {g:9s} median {np.median(r[q == g]):+5.1f}  |r| median {np.median(abs(r[q == g])):4.1f}  p90 {np.percentile(abs(r[q == g]), 90):5.1f} mm")
half = (len(tiles) + 1) // 2
tiles += [np.zeros_like(tiles[0])] * (2 * half - len(tiles))
cv2.imwrite(f"{out}/check.png", np.vstack([np.hstack(tiles[:half]), np.hstack(tiles[half:])])[..., ::-1])
