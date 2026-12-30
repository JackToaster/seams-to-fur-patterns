"""End-to-end reconstruction of one sequence.

    masks -> background-only camera tracking -> floor-aligned world frame ->
    per-frame body points -> Anny fit -> meshes + measurements

Outputs in ``out``:
    body_stance.obj      fitted body in the subject's mean standing pose (Y-up OBJ for Blender)
    body_apose.obj       the same body in Anny's canonical A-pose
    measurements.json    girths/lengths (cm) measured on the stance mesh
    scan_points.ply      all body points (world frame), for checking the fit
    fit.npz              every fitted parameter, poses and correspondences
    cameras.npy          camera-to-world poses (world: floor z=0, z up)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import points as pts_mod
from .body import Body
from .fit import FitConfig, Fitter
from .measure import measure
from .seq import ScaledSequence, Sequence
from .track import backproject, gravity_align, track


def write_obj(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    """Z-up metres -> Y-up OBJ, so Blender's default OBJ import lands Z-up."""
    Vy = np.c_[V[:, 0], V[:, 2], -V[:, 1]]
    with open(path, "w") as f:
        f.write("# bodyscan Anny-topology mesh, metres, Y-up\n")
        np.savetxt(f, Vy, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, F + 1, fmt="f %d %d %d")


def write_ply(path: Path, P: np.ndarray, C: np.ndarray | None = None) -> None:
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
    if C is not None:
        pc.colors = o3d.utility.Vector3dVector(C.astype(np.float64))
    o3d.io.write_point_cloud(str(path), pc)


def compute_masks(seq, out: Path, use_gt: bool, log) -> list[np.ndarray]:
    mdir = out / "masks"
    mdir.mkdir(parents=True, exist_ok=True)
    masks = []
    seg = None
    for i in range(len(seq)):
        p = mdir / f"{i:06d}.png"
        if p.exists():
            masks.append(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0)
            continue
        if use_gt:
            m = cv2.imread(str(seq.root / "gt" / "mask" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        else:
            from .segment import PersonSegmenter, depth_refine

            seg = seg or PersonSegmenter()
            m = depth_refine(seg(seq.color(i)), seq.depth(i))
        cv2.imwrite(str(p), m.astype(np.uint8) * 255)
        masks.append(m)
        if i % 50 == 0:
            log(f"  masks {i}/{len(seq)}")
    return masks


def reconstruct(seq_dir: Path, out: Path, cfg: FitConfig | None = None, use_gt_masks=False,
                use_gt_poses=False, stride: int = 1, log=print) -> dict:
    t0 = time.time()
    seq = Sequence.load(seq_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = cfg or FitConfig()
    intr = seq.intrinsics
    # masks and tracking run at <= 640 px wide; body points use full resolution
    work = ScaledSequence(seq, min(1.0, 640 / intr.width))
    wintr = work.intrinsics
    full_mask = lambda m: cv2.resize(m.astype(np.uint8), (intr.width, intr.height), interpolation=cv2.INTER_NEAREST) > 0

    log("[1/5] person masks")
    masks = compute_masks(work, out, use_gt_masks, log)

    log("[2/5] camera tracking on the background")
    if use_gt_poses:
        poses = np.load(seq.gt_path("poses.npy"))
    else:
        cache = out / "cameras_slam.npy"
        if cache.exists():
            poses_slam = np.load(cache)
            import open3d as o3d

            bg = o3d.t.io.read_point_cloud(str(out / "background.ply"))
        else:
            poses_slam, bg = track(work, masks, log=log)
            np.save(cache, poses_slam)
            import open3d as o3d

            o3d.t.io.write_point_cloud(str(out / "background.ply"), bg)
        # subject centre: median of person points
        c = []
        for i in range(0, len(seq), 10):
            P, _ = backproject(work.depth(i), wintr, masks[i], stride=4)
            if len(P):
                c.append(P @ poses_slam[i][:3, :3].T + poses_slam[i][:3, 3])
        subject = np.median(np.concatenate(c), 0)
        poses, W = gravity_align(poses_slam, bg, subject)
        np.save(out / "world_from_slam.npy", W)
    np.save(out / "cameras.npy", poses)

    log("[3/5] body points")
    centre = []
    for i in range(0, len(seq), 10):
        P, _ = backproject(work.depth(i), wintr, masks[i], stride=4)
        q = P @ poses[i][:3, :3].T + poses[i][:3, 3]
        centre.append(q[(q[:, 2] > 0.8) & (q[:, 2] < 1.4)])
    axis_xy = np.median(np.concatenate(centre)[:, :2], 0)
    keys = np.unique(np.linspace(0, len(seq) - 1, min(cfg.keyframes, len(seq))).astype(int))
    frames = [pts_mod.extract(seq.depth(i), intr, poses[i], full_mask(masks[i]), axis_xy, index=int(i), t=seq.timestamp(i))
              for i in keys]
    frames = [f for f in frames if len(f.pts) > 200]
    log(f"  {len(frames)} keyframes, {np.mean([len(f.pts) for f in frames]):.0f} points each, axis at {axis_xy.round(3)}")
    allp = np.concatenate([f.pts for f in frames])
    write_ply(out / "scan_points.ply", allp)

    log("[4/5] fitting Anny")
    body = Body()
    fitter = Fitter(body, frames, cfg, log=log)
    fitter.fit(center_xy=tuple(axis_xy))
    res = fitter.result()

    log("[5/5] export + measurements")
    F = body.faces_np
    on_floor = lambda V: V - np.array([0.0, 0.0, V[:, 2].min()])
    write_obj(out / "body_stance.obj", on_floor(res["stance"]), F)
    write_obj(out / "body_apose.obj", on_floor(res["canonical"]), F)
    write_obj(out / "body_tpose.obj", on_floor(res["tpose"]), F)
    m = measure(res["stance"], body, res["stance_bone_heads"])
    m_apose = measure(res["canonical"], body, res["bone_heads"])
    report = dict(measurements_cm=m["cm"], measurements_apose_cm=m_apose["cm"], levels_m=m["levels_m"],
                  phenotype=res["phenotype"],
                  keyframes=len(frames), seconds=round(time.time() - t0, 1), fit_config=asdict(cfg))
    np.savez_compressed(out / "fit.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)},
                        frame_index=np.array(res["frame_index"]))
    (out / "measurements.json").write_text(json.dumps(report, indent=1))
    log(f"done in {report['seconds']:.0f}s -> {out}")
    if seq.has_gt:
        report["evaluation"] = evaluate(seq, out, body, res, poses, log)
        (out / "measurements.json").write_text(json.dumps(report, indent=1))
    return report


def _horn(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rigid transform T with T(A) ~ B (Kabsch, no scale)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T


def _mean_girth_err(err: dict) -> float:
    lengths = ("stature", "inseam", "waist_height", "nape_to_waist", "shoulder_breadth")
    return float(np.mean([abs(v) for k, v in err.items() if k not in lengths and not k.startswith("arm_length")]))


def evaluate(seq: Sequence, out: Path, body: Body, res: dict, poses: np.ndarray, log=print) -> dict:
    gt_poses = np.load(seq.gt_path("poses.npy"))
    subj = np.load(seq.gt_path("subject.npz"))
    T = _horn(poses[:, :3, 3], gt_poses[:, :3, 3])
    est = np.einsum("ij,njk->nik", T, poses)
    ate = np.linalg.norm(est[:, :3, 3] - gt_poses[:, :3, 3], axis=1)
    rot_err = [np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))
               for a, b in zip(est, gt_poses)]
    from .synth.subject import gt_stance

    gsv, gsh = gt_stance(body, subj)
    gt_m = measure(gsv, body, gsh)["cm"]
    fit_m = measure(res["stance"], body, res["stance_bone_heads"])["cm"]
    err = {k: round(fit_m[k] - gt_m[k], 2) for k in gt_m}
    gt_a = measure(subj["canon"].astype(np.float64), body, subj["heads"])["cm"]
    fit_a = measure(res["canonical"], body, res["bone_heads"])["cm"]
    err_a = {k: round(fit_a[k] - gt_a[k], 2) for k in gt_a}
    ev = dict(camera_ate_mm=dict(median=float(np.median(ate) * 1000), max=float(ate.max() * 1000)),
              camera_rot_err_deg=dict(median=float(np.median(rot_err)), max=float(np.max(rot_err))),
              gt_cm=gt_m, error_cm=err, error_apose_cm=err_a,
              mean_abs_girth_err_cm=_mean_girth_err(err), mean_abs_girth_err_apose_cm=_mean_girth_err(err_a))
    log(f"  camera ATE median {ev['camera_ate_mm']['median']:.1f} mm (max {ev['camera_ate_mm']['max']:.1f}), "
        f"rot median {ev['camera_rot_err_deg']['median']:.2f} deg")
    log(f"  {'measure':18s} {'gt':>8s} {'fit':>8s} {'err':>7s} {'A-pose err':>10s}")
    for k in gt_m:
        log(f"  {k:18s} {gt_m[k]:8.2f} {fit_m[k]:8.2f} {err[k]:+7.2f} {err_a[k]:+10.2f}")
    log(f"  mean |girth err| stance {ev['mean_abs_girth_err_cm']:.2f} cm, A-pose {ev['mean_abs_girth_err_apose_cm']:.2f} cm")
    return ev
