"""Camera tracking against the static room, ignoring the (moving) person.

The person's pixels (dilated segmentation mask) are removed from depth before
tracking, so their wiggle can't drag the camera estimate.

  1. frame-to-keyframe RGB-D odometry (Open3D hybrid photometric+geometric)
  2. loop closures between keyframes that look at the same part of the room
     (point-to-plane ICP on background points)
  3. pose-graph optimisation; non-keyframes ride on their keyframe

Poses are camera-to-world in the frame of the first camera; ``gravity_align``
then moves them into a floor-aligned frame (z up, floor at z=0, origin under
the subject).
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
import open3d.core as o3c

from .seq import Intrinsics, Sequence

DEV = o3c.Device("CPU:0")
_ODO = o3d.t.pipelines.odometry
_REG = o3d.t.pipelines.registration


def background_depth(depth_m: np.ndarray, person_mask: np.ndarray, dilate_px: int = 15) -> np.ndarray:
    """uint16 mm depth with the (dilated) person removed."""
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    m = cv2.dilate(person_mask.astype(np.uint8), k).astype(bool)
    d = np.round(depth_m * 1000).astype(np.uint16)
    d[m] = 0
    return d


def _rot_deg(T: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))


class _Frames:
    """Lazily built background RGB-D images and point clouds."""

    def __init__(self, seq: Sequence, masks, depth_max: float):
        self.seq, self.masks, self.depth_max = seq, masks, depth_max
        self.K = o3c.Tensor(seq.intrinsics.K, o3c.float64)
        self._rgbd: dict[int, object] = {}
        self._pcd: dict[int, object] = {}

    def rgbd(self, i: int):
        if i not in self._rgbd:
            if len(self._rgbd) > 8:
                self._rgbd.pop(next(iter(self._rgbd)))
            d = background_depth(self.seq.depth(i), self.masks[i])
            c = self.seq.color(i).astype(np.float32) / 255.0
            self._rgbd[i] = o3d.t.geometry.RGBDImage(o3d.t.geometry.Image(np.ascontiguousarray(c)),
                                                     o3d.t.geometry.Image(np.ascontiguousarray(d)))
        return self._rgbd[i]

    def pcd(self, i: int, voxel=0.03):
        if i not in self._pcd:
            r = self.rgbd(i)
            p = o3d.t.geometry.PointCloud.create_from_depth_image(r.depth, self.K, depth_scale=1000.0,
                                                                  depth_max=self.depth_max)
            p = p.voxel_down_sample(voxel)
            p.estimate_normals(max_nn=30, radius=0.08)
            self._pcd[i] = p
        return self._pcd[i]


def _odometry(fr: _Frames, src: int, tgt: int, init: np.ndarray, depth_max: float):
    crit = [_ODO.OdometryConvergenceCriteria(n) for n in (20, 10, 5)]
    r = _ODO.rgbd_odometry_multi_scale(fr.rgbd(src), fr.rgbd(tgt), fr.K, o3c.Tensor(init), 1000.0, depth_max,
                                       crit, _ODO.Method.Hybrid)
    return r.transformation.numpy(), float(r.fitness), float(r.inlier_rmse)


def _icp(fr: _Frames, src: int, tgt: int, init: np.ndarray):
    """Coarse-to-fine robust point-to-plane ICP; returns (T, fitness, rmse, info)."""
    s, t = fr.pcd(src), fr.pcd(tgt)
    T = o3c.Tensor(init)
    for dist in (0.15, 0.06, 0.025):
        est = _REG.TransformationEstimationPointToPlane(
            _REG.robust_kernel.RobustKernel(_REG.robust_kernel.RobustKernelMethod.TukeyLoss, dist))
        r = _REG.icp(s, t, dist, T, est, _REG.ICPConvergenceCriteria(1e-6, 1e-6, 40))
        T = r.transformation
    info = _REG.get_information_matrix(s, t, 0.025, T).numpy()
    return T.numpy(), float(r.fitness), float(r.inlier_rmse), info


def track(seq, masks: list[np.ndarray], depth_max=4.5, kf_trans=0.12, kf_rot=10.0,
          max_loops_per_kf=3, log=print) -> tuple[np.ndarray, o3d.t.geometry.PointCloud]:
    """Returns (N,4,4) camera-to-world poses and the background point cloud."""
    fr = _Frames(seq, masks, depth_max)
    N = len(seq)
    poses = np.zeros((N, 4, 4))
    poses[0] = np.eye(4)
    kfs = [0]
    rel = {0: (0, np.eye(4))}  # frame -> (keyframe, T_kf_from_frame)
    odo_edges = []
    weak = 0
    for i in range(1, N):
        k = kfs[-1]
        # constant-velocity prediction: dense odometry only converges from
        # within a couple of centimetres / degrees
        vel = np.linalg.inv(poses[i - 2]) @ poses[i - 1] if i >= 2 else np.eye(4)
        init = np.linalg.inv(poses[k]) @ poses[i - 1] @ vel
        T, fit, rmse = _odometry(fr, i, k, init, depth_max)
        if fit < 0.2 or not np.isfinite(rmse):
            # fall back to the previous frame
            T2, fit2, _ = _odometry(fr, i, i - 1, vel, depth_max)
            T = np.linalg.inv(poses[k]) @ poses[i - 1] @ T2
            fit = fit2
            weak += fit2 < 0.2
        poses[i] = poses[k] @ T
        rel[i] = (k, T)
        if np.linalg.norm(T[:3, 3]) > kf_trans or _rot_deg(T) > kf_rot or fit < 0.35:
            info = _ODO.compute_odometry_information_matrix(fr.rgbd(i).depth, fr.rgbd(k).depth, fr.K,
                                                            o3c.Tensor(T), 0.07, 1000.0, depth_max).numpy()
            odo_edges.append((len(kfs), kfs.index(k), T, info))
            kfs.append(i)
            rel[i] = (i, np.eye(4))
        if i % 50 == 0:
            log(f"  odometry {i}/{N}  ({len(kfs)} keyframes)")
    if weak:
        log(f"  {weak} frames tracked weakly")

    # loop closures between keyframes that see the same part of the room
    pg = o3d.pipelines.registration.PoseGraph()
    for k in kfs:
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(poses[k]))
    for a, b, T, info in odo_edges:
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(a, b, T, info, uncertain=False))
    cands = []
    for a in range(len(kfs)):
        for b in range(a + 6, len(kfs)):
            Pa, Pb = poses[kfs[a]], poses[kfs[b]]
            dist = np.linalg.norm(Pa[:3, 3] - Pb[:3, 3])
            ang = np.degrees(np.arccos(np.clip(Pa[:3, 2] @ Pb[:3, 2], -1, 1)))
            if dist < 1.2 and ang < 40:
                cands.append((dist / 1.2 + ang / 40, a, b))
    # keep the most overlapping candidates, at most a few per keyframe
    cands.sort()
    per_kf: dict[int, int] = {}
    chosen = []
    for _, a, b in cands:
        if per_kf.get(a, 0) < max_loops_per_kf and per_kf.get(b, 0) < max_loops_per_kf:
            chosen.append((a, b))
            per_kf[a] = per_kf.get(a, 0) + 1
            per_kf[b] = per_kf.get(b, 0) + 1
    n_loop = 0
    for a, b in chosen:
        Pa, Pb = poses[kfs[a]], poses[kfs[b]]
        init = np.linalg.inv(Pa) @ Pb  # b -> a
        T, fit, rmse, info = _icp(fr, kfs[b], kfs[a], init)
        corr = np.linalg.inv(init) @ T
        if fit > 0.4 and rmse < 0.02 and np.linalg.norm(corr[:3, 3]) < 0.3 and _rot_deg(corr) < 15:
            pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(b, a, T, info, uncertain=True))
            n_loop += 1
    log(f"  {len(kfs)} keyframes, {n_loop}/{len(chosen)} loop closures accepted")
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    o3d.pipelines.registration.global_optimization(
        pg, o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        o3d.pipelines.registration.GlobalOptimizationOption(max_correspondence_distance=0.025,
                                                            edge_prune_threshold=0.25, reference_node=0))
    kf_pose = {k: np.asarray(pg.nodes[j].pose) for j, k in enumerate(kfs)}
    for i in range(N):
        k, T = rel[i]
        poses[i] = kf_pose[k] @ T

    # background map from the keyframes
    pts = []
    for k in kfs[:: max(1, len(kfs) // 60)]:
        p = fr.pcd(k).point.positions.numpy()
        pts.append(p @ kf_pose[k][:3, :3].T + kf_pose[k][:3, 3])
    bg = o3d.t.geometry.PointCloud(o3c.Tensor(np.concatenate(pts).astype(np.float32))).voxel_down_sample(0.02)
    return poses, bg


def backproject(depth_m: np.ndarray, intr: Intrinsics, mask: np.ndarray | None = None, stride: int = 1):
    """Camera-frame points (N,3) and their pixel coords (N,2) [OpenCV pixel centres]."""
    H, W = depth_m.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth_m[::stride, ::stride]
    ok = z > 0
    if mask is not None:
        ok &= mask[::stride, ::stride]
    u, v, z = u[ok], v[ok], z[ok]
    x = (u - intr.cx) / intr.fx * z
    y = (v - intr.cy) / intr.fy * z
    return np.c_[x, y, z], np.c_[u, v]


def gravity_align(poses: np.ndarray, bg: o3d.t.geometry.PointCloud, subject_xyz: np.ndarray):
    """Find the floor (largest plane below the cameras whose normal points at
    them) and return (aligned poses, 4x4 world transform W, floor plane)."""
    pts = bg.point.positions.numpy()
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    pcd = pcd.voxel_down_sample(0.02)
    cams = poses[:, :3, 3]
    # camera "down" is +y in OpenCV; the mean of it is a decent gravity prior
    down = np.mean(poses[:, :3, 1], 0)
    down /= np.linalg.norm(down)
    best = None
    rest = pcd
    for _ in range(4):
        if len(rest.points) < 500:
            break
        plane, inl = rest.segment_plane(0.015, 3, 2000)
        n = np.array(plane[:3])
        n /= np.linalg.norm(n)
        if np.dot(n, -down) < 0:
            n, plane = -n, -np.array(plane)
        cos = np.dot(n, -down)
        heights = cams @ n + plane[3] / np.linalg.norm(plane[:3])
        if cos > 0.8 and np.all(heights > 0.2):
            if best is None or len(inl) > best[2]:
                best = (n, plane[3] / np.linalg.norm(plane[:3]), len(inl))
        rest = rest.select_by_index(inl, invert=True)
    if best is None:
        raise RuntimeError("could not find the floor plane in the background map")
    n, d, _ = best
    # world: z = n, origin = subject projected to floor, x = first camera's right vector
    o = subject_xyz - (subject_xyz @ n + d) * n
    x = poses[0, :3, 0] - np.dot(poses[0, :3, 0], n) * n
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R = np.stack([x, y, n])  # rows: world axes in old coords
    W = np.eye(4)
    W[:3, :3] = R
    W[:3, 3] = -R @ o
    return np.einsum("ij,njk->nik", W, poses), W
