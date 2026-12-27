"""Fitter check on idealised observations: GT posed meshes raycast from the GT
cameras with stereo-like depth noise. No rendering, segmentation or tracking."""
import json, sys, time
import numpy as np, open3d as o3d, open3d.core as o3c
from bodyscan.body import Body
from bodyscan.fit import Fitter, FitConfig
from bodyscan.measure import measure
from bodyscan.points import FramePoints

work = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 40
opts = dict(a.split("=") for a in sys.argv[3:])
d = np.load(f"{work}/subject.npz"); info = json.load(open(f"{work}/measurements.json"))
intr = info["intrinsics"]; rng = np.random.default_rng(0)
Kmat = np.array([[intr["fx"], 0, intr["cx"] + 0.5], [0, intr["fy"], intr["cy"] + 0.5], [0, 0, 1]])  # O3D raycast convention
frames = []
for i in np.linspace(0, len(d["cams"]) - 1, K).astype(int):
    sc = o3d.t.geometry.RaycastingScene(); m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3c.Tensor(d["posed"][i]); m.triangle.indices = o3c.Tensor(d["faces"].astype(np.uint32)); sc.add_triangles(m)
    rays = sc.create_rays_pinhole(o3c.Tensor(Kmat), o3c.Tensor(np.linalg.inv(d["cams"][i])), intr["width"], intr["height"])
    a = sc.cast_rays(rays); t = a["t_hit"].numpy(); r = rays.numpy()
    ok = np.isfinite(t)
    dirs = r[..., 3:][ok]; t = t[ok]; o = r[..., :3][ok]
    n = a["primitive_normals"].numpy()[ok]
    cosang = -np.sum(n * dirs / np.linalg.norm(dirs, axis=1, keepdims=True), 1)
    keep = cosang > np.cos(np.radians(float(opts.get("max_inc", 75)))); t, dirs, o, n = t[keep], dirs[keep], o[keep], n[keep]
    z = t * (dirs @ d["cams"][i][:3, 2])
    sz = z * z / (intr["fx"] * 2 * 0.095) * float(opts.get("sigma_d", 0.2))
    t = t * (1 + sz * rng.standard_normal(len(z)) / z)
    p = o + dirs * t[:, None]
    key = np.unique(np.floor(p / 0.006).astype(np.int64), axis=0, return_index=True)[1]
    frames.append(FramePoints(int(i), float(d["t"][i]), d["cams"][i], p[key].astype(np.float32), n[key].astype(np.float32)))
print("points/frame", np.mean([len(f.pts) for f in frames]))
body = Body()
d0 = FitConfig()
cfg = FitConfig(per_frame_pose=opts.get("per_frame", "1") == "1", per_frame_root=opts.get("root", "1") == "1",
                per_frame_torso=opts.get("torso", "0") == "1", root_lateral_only=opts.get("lateral", "1") == "1", w_dpose=float(opts.get("w_dpose", d0.w_dpose)),
                w_view_depth=float(opts.get("w_view", d0.w_view_depth)), w_lap=float(opts.get("w_lap", d0.w_lap)),
                w_local=float(opts.get("w_local", d0.w_local)), w_m2d=float(opts.get("w_m2d", d0.w_m2d)), w_floor=float(opts.get("w_floor", d0.w_floor)),
                w_dpose_smooth=float(opts.get("w_smooth", d0.w_dpose_smooth)), iters=(120, 200, 250, int(opts.get("iters_c", 300))))
f = Fitter(body, frames, cfg)
t0 = time.time(); f.fit(); print("fit time", time.time() - t0)
res = f.result()
fm = measure(res["stance"], body, res["stance_bone_heads"])["cm"]
fc = measure(res["canonical"], body, res["bone_heads"])["cm"]
from bodyscan.synth.subject import gt_stance
gsv, gsh = gt_stance(body, d)
gt = measure(gsv, body, gsh)["cm"]
errs = {k: fm[k] - gt[k] for k in gt}
print(f"{'measure':18s} {'gt':>8s} {'stance':>8s} {'err':>7s} {'canon err':>9s}")
for k in gt: print(f"{k:18s} {gt[k]:8.2f} {fm[k]:8.2f} {errs[k]:+7.2f} {fc[k]-gt[k]:+9.2f}")
print("mean |err| cm", np.mean(np.abs(list(errs.values()))))
v_err = np.linalg.norm(res["canonical"] - d["canon"], axis=1)
print("canonical vertex err mm: median %.1f  p95 %.1f" % (np.median(v_err) * 1000, np.percentile(v_err, 95) * 1000))
np.savez(f"{work}/fit_ideal.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)}, frame_index=np.array(res["frame_index"]))

keys = ["bust", "waist", "hip", "thigh_left", "knee_left", "calf_left", "bicep_left", "wrist_left", "neck"]
pm = [measure(res["posed_local"][k].astype(float), body, res["posed_local_heads"][k])["cm"] for k in range(0, len(frames), 5)]
print("posed-frame (root removed) mean girth err:", {k: round(np.mean([m[k] for m in pm]) - gt[k], 2) for k in keys})
print("mean |d_bones| deg per bone:", np.degrees(np.abs(res["d_bones"]).mean((0, 2))).round(1).tolist())
print("|mean d_bones| deg per bone:", np.degrees(np.abs(res["d_bones"].mean(0)).max(1)).round(1).tolist())
from bodyscan.measure import surface_error
print("surface signed err mm by part (stance vs GT stance):", surface_error(res["stance"], gsv, body))
