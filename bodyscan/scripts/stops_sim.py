"""Fixed camera, subject turning on their own feet: how well can the fitter do?

Ideal-ish observations (raycast + stereo noise, no rendering or masks). Every
stop gets its own yaw error, floor position and pose.
usage: stops_sim.py SEED STOPS [torso=0|1] [pose=1.0] [shift=0.04] [yaw=10] [bias=0] [scale=1] [w_dpose=..]
  bias: smooth depth error amplitude in metres; scale: iteration multiplier
"""
import sys, time
import numpy as np, torch, open3d as o3d, open3d.core as o3c
from bodyscan.body import POSE_BONES, Body
from bodyscan.fit import FitConfig, Fitter
from bodyscan.measure import measure
from bodyscan.points import FramePoints
from bodyscan.synth.subject import look_at, off_model_bumps, random_shape

seed, K = int(sys.argv[1]), int(sys.argv[2])
o = dict(a.split("=") for a in sys.argv[3:])
g = lambda k, d: float(o.get(k, d))
torch.set_num_threads(int(g("threads", 1)))
rng = np.random.default_rng(seed)
body = Body()
phen, local = random_shape(body, rng)
# face=0.4: random face shape too (near symmetric); 0 keeps the default face
face = g("face", 0) * np.random.default_rng(2000 + seed).standard_normal(len(body.face_labels))
face[body.face_pairs[:, 1]] = face[body.face_pairs[:, 0]] + 0.1 * face[body.face_pairs[:, 1]]
rest = body.rest(phen, local, torch.tensor(np.clip(face, -1, 1), dtype=torch.float32))
rv = rest["rest_vertices"][0]
canon = off_model_bumps(body, rv.numpy().astype(float), body.vertex_normals(rv).numpy(), rng)
gt = measure(canon, body, rest["rest_bone_heads"][0].numpy())["cm"]

rng = np.random.default_rng(1000 + seed)  # same poses whatever the shape draws used
std = {"upperarm": 6, "lowerarm": 5, "wrist": 6, "upperleg01": 3, "lowerleg01": 2, "foot": 2,
       "spine": 1.5, "clavicle": 2, "neck": 2, "head": 4}
bones = np.zeros((K, len(POSE_BONES), 3))
for j, b in enumerate(POSE_BONES):
    s = next((v for k, v in std.items() if b.startswith(k)), 0)
    bones[:, j] = np.radians(g("pose", 1) * s) * rng.standard_normal((K, 3))
nominal = 2 * np.pi * np.arange(K) / K
yaw = nominal + np.radians(g("yaw", 10)) * rng.standard_normal(K)
yaw[0] = 0
rot = torch.tensor(np.c_[np.zeros((K, 2)), yaw], dtype=torch.float32)
t = np.c_[g("shift", 0.04) * rng.standard_normal((K, 2)), np.zeros(K)]
with torch.no_grad():
    V, _ = body.posed(rest, torch.tensor(canon, dtype=torch.float32),
                      body.pose_matrices(rot, torch.tensor(t, dtype=torch.float32), torch.tensor(bones, dtype=torch.float32)))
V = V.numpy()
V[..., 2] -= V[..., 2].min(1, keepdims=True)

if "e2e" in o:
    # whole path: raw frames of a sideways camera in a room -> Sequence -> reconstruct_stops
    from pathlib import Path
    from bodyscan.seq import Intrinsics
    from bodyscan.stops import reconstruct_stops
    from bodyscan.view import Frame, save_stops

    up = look_at(np.array([0, -g("dist", 1.3), 1.0]), np.array([0, 0, 0.9]))
    cam = up.copy()
    cam[:3, :3] = np.stack([-up[:3, 1], up[:3, 0], up[:3, 2]], 1)  # image +x points up, as with display rotation 90
    intr = Intrinsics(1280, 800, 611.4, 611.4, 639.5, 399.5)
    Km = np.array([[611.4, 0, 640], [0, 611.4, 400], [0, 0, 1.0]])
    room = o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh.create_box(6, 5, 0.1).translate((-3, -2.5, -0.1))
                                                   + o3d.geometry.TriangleMesh.create_box(6, 0.1, 3).translate((-3, 1.5, 0)))
    def shoot(verts, n=12):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(room)
        if verts is not None:
            sc.add_triangles(o3c.Tensor(verts.astype(np.float32)), o3c.Tensor(body.faces_np.astype(np.uint32)))
        z = sc.cast_rays(sc.create_rays_pinhole(o3c.Tensor(Km), o3c.Tensor(np.linalg.inv(cam)), 1280, 800))["t_hit"].numpy()
        z = np.where(np.isfinite(z), z, 0)
        out = []
        for i in range(n):
            zn = z + z * z / (611.4 * 0.095) * 0.2 * rng.standard_normal(z.shape)
            zn[rng.random(z.shape) < 0.05] = 0
            out.append(Frame(np.zeros((800, 1280, 3), np.uint8), np.round(zn * 1000).astype(np.uint16), i / 30))
        return out
    d = Path(o["e2e"])
    save_stops(d / "scan", intr, shoot(None), [shoot(v) for v in V], 1)
    s = g("scale", 1)
    rep = reconstruct_stops(d / "scan", d / "out", FitConfig(per_frame_torso=True, yaw_hypotheses=int(g("hyp", 1)),
                                                              iters=tuple(int(x * s) for x in (120, 200, 250, 300))))
    e = {k: rep["measurements_apose_cm"][k] - gt[k] for k in gt}
    print("e2e errors cm (A-pose):", {k: round(v, 1) for k, v in e.items()})
    print("true turns (deg):", np.degrees(yaw).round(1).tolist())
    sys.exit()

cam = look_at(np.array([0, -g("dist", 1.3), 1.0]), np.array([0, 0, 0.95]))
W, H, fx = 400, 640, 611.4 / 2
Km = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]])
def observe(V, cam, zmin=-1.0, voxel=0.006, head=False):
    frames = []
    for k in range(len(V)):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3c.Tensor(V[k].astype(np.float32)), o3c.Tensor(body.faces_np.astype(np.uint32)))
        rays = sc.create_rays_pinhole(o3c.Tensor(Km), o3c.Tensor(np.linalg.inv(cam)), W, H)
        a = sc.cast_rays(rays)
        th, r, n = a["t_hit"].numpy(), rays.numpy(), a["primitive_normals"].numpy()
        v_, u_ = np.mgrid[0:H, 0:W]
        wob = sum(np.sin(2 * np.pi * (u_ * rng.normal() + v_ * rng.normal()) / 250 + rng.uniform(0, 6.3)) for _ in range(4)) / 1.4
        ok = np.isfinite(th)
        d, org, n = r[..., 3:][ok], r[..., :3][ok], n[ok]
        n[np.sum(n * d, 1) > 0] *= -1
        # stereo disparity noise; a stop averages ~30 frames, but not perfectly
        z = th[ok]
        tt = z + z * z / (fx * 2 * 0.095) * g("sigma_d", 0.1) * rng.standard_normal(len(z)) + g("bias", 0) * wob[ok]
        keep = (org + d * tt[:, None])[:, 2] > zmin
        keep &= -np.sum(n * d, 1) / np.linalg.norm(d, axis=1) > np.cos(np.radians(72))
        p, n = (org + d * tt[:, None])[keep], n[keep]
        i = np.unique(np.floor(p / voxel).astype(int), axis=0, return_index=True)[1]
        # a sharp outline, optionally misplaced by outline_px (+ = outwards) and shifted sideways by outline_dx
        from bodyscan.seq import Intrinsics
        from bodyscan.stops import outline
        img = np.where(np.isfinite(th)[..., None], 200, 20).astype(np.uint8).repeat(3, -1)
        ol, on = outline(np.isfinite(th), img, np.full_like(img, 20))
        ol = ol + g("outline_px", 0) * on + np.array([g("outline_dx", 0), 0]) + rng.normal(0, 0.3, ol.shape)
        frames.append(FramePoints(k, float(k), cam, p[i].astype(np.float32), n[i].astype(np.float32),
                                  ol.astype(np.float32), on, Intrinsics(W, H, fx, fx, W / 2 - 0.5, H / 2 - 0.5), head))
    return frames


frames = observe(V, cam)

s = g("scale", 1)
cfg = FitConfig(w_outline=g("w_outline", FitConfig.w_outline), per_frame_torso=g("torso", 1) == 1, w_dpose=g("w_dpose", 1e-5), yaw_hypotheses=int(g("hyp", 1)),
                iters=tuple(int(x * s) for x in (120, 200, 250, 300)))
f = Fitter(body, frames, cfg, stop_yaw=nominal, log=print if "v" in o else (lambda *_: None))
t0 = time.time(); f.fit(); el = time.time() - t0
if g("heads", 0):  # level close-ups, then ones from above; camera height unknown to the fitter
    print("body only:", {k: round(v - gt[k], 1) for k, v in measure(f.result()["canonical"], body, f.result()["bone_heads"])["cm"].items() if k in ("neck", "head", "stature")}, flush=True)
    from bodyscan.landmarks import visible
    hb = bones.copy()
    hb += np.radians(2) * rng.standard_normal(hb.shape) * (np.abs(bones).sum((0, 2)) > 0)[None, :, None]
    with torch.no_grad():
        H_, _ = body.posed(rest, torch.tensor(canon, dtype=torch.float32), body.pose_matrices(
            rot, torch.tensor(t * 0.7, dtype=torch.float32), torch.tensor(hb, dtype=torch.float32)))
    H_ = H_.numpy()
    H_[..., 2] -= H_[..., 2].min(1, keepdims=True)
    top = float(H_[..., 2].max())
    hf = []
    for dz, aim in ((-0.12, -0.15), (0.30, -0.10))[: int(g("heads", 0))]:
        c = look_at(np.array([0, -0.65, top + dz]), np.array([0, 0, top + aim]))
        new = observe(H_, c, zmin=top - 0.42, voxel=0.003, head=True)
        for q, v, y in zip(new, H_, np.degrees(nominal)):
            if g("marks", 1):  # what the image detector would find, 4 px off
                x = np.stack([v[body.mark_verts()[n]].mean(0) for n in visible(y)]) if visible(y) else np.zeros((0, 3))
                x = (x - c[:3, 3]) @ c[:3, :3]
                uv = x[:, :2] / x[:, 2:] * fx + [W / 2 - 0.5, H / 2 - 0.5] + rng.normal(0, 4, (len(x), 2))
                q.marks = dict(zip(visible(y), uv))
            q.pts, q.cam = q.pts - np.float32([0, 0, c[2, 3]]), c - np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, c[2, 3]], [0, 0, 0, 0]])
        hf += new
    t1 = time.time()
    f.refine_head(hf, np.tile(nominal, int(g("heads", 0))))
    print(f"head stage {time.time() - t1:.0f}s, residuals mm", np.round(1000 * np.array(f.stop_residuals()[K:]), 1))
    # skull and face surface against the truth, after lining the heads up
    from bodyscan.reconstruct import _horn
    A, hm = f.result()["canonical"], f.head_mask.numpy() & (canon[:, 2] > canon[f.head_mask.numpy(), 2].max() - 0.22)
    T = _horn(A[hm], canon[hm])
    sc, A = f._stop_scene(canon), A @ T[:3, :3].T + T[:3, 3]
    for _ in range(15):
        T = _horn(A[hm], sc.compute_closest_points(o3c.Tensor(A[hm].astype(np.float32)))["points"].numpy())
        A = A @ T[:3, :3].T + T[:3, 3]
    e_ = np.abs(sc.compute_distance(o3c.Tensor(A[hm].astype(np.float32))).numpy()) * 1000
    v_ = np.linalg.norm(A[hm] - canon[hm], axis=1) * 1000
    print(f"head surface error mm: median {np.median(e_):.1f} p95 {np.percentile(e_, 95):.1f}; same-vertex: median {np.median(v_):.1f} p95 {np.percentile(v_, 95):.1f}")
res = f.result()
m = measure(res["canonical"], body, res["bone_heads"])["cm"]
e = {k: m[k] - gt[k] for k in gt}
girths = [k for k in e if not k.startswith(("stature", "inseam", "waist_h", "nape", "arm_l", "shoulder"))]
yerr = np.degrees((res["stop_yaw"][:K] - res["stop_yaw"][0]) - (yaw - yaw[0]))
print(f"seed {seed} stops {K} {' '.join(sys.argv[3:])} | girth {np.mean([abs(e[k]) for k in girths]):.2f} | "
      + " ".join(f"{k} {e[k]:+.1f}" for k in ("bust", "waist", "hip", "neck", "thigh_left", "calf_left", "calf_right", "bicep_left", "bicep_right", "head", "stature"))
      + f" | yaw err {np.abs(yerr).max():.1f} deg | {el:.0f}s", flush=True)
