"""Fixed-camera scans: the subject turns on their own feet and pauses at a few
orientations.

A stops scan is an ordinary ``seq.Sequence`` of raw frames plus
``meta["stops"]``: the frame indices of the empty room and of each pause, and
the nominal turn per stop. Reconstruction

  1. fuses each pause (and the empty room) into one depth image by per-pixel median
  2. finds the floor in the empty room -> gravity-aligned camera pose
  3. keeps what is in front of the empty room, near the subject, above the floor
  4. fits one shared body with a free yaw, floor position and pose per stop
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .points import FramePoints, extract, point_map
from .seq import Intrinsics, Sequence


def fuse_depth(stack: np.ndarray, min_valid: float = 0.5, max_spread: float = 0.03) -> np.ndarray:
    """Per-pixel median of (N,H,W) depth in metres, 0 = invalid. Pixels seen in
    too few frames, or that jump about (moving silhouettes), are dropped."""
    n = (stack > 0).sum(0)
    ok = n >= max(1, int(np.ceil(min_valid * len(stack))))
    # sort invalid samples last, then index each pixel's quantiles among its
    # valid ones (np.nanpercentile does this too, but thousands of times slower)
    v = stack[:, ok].astype(np.float32)
    v[v <= 0] = np.inf
    v.sort(axis=0)
    m = n[ok] - 1
    lo, med, hi = (np.take_along_axis(v, np.round(q * m).astype(int)[None], 0)[0] for q in (0.2, 0.5, 0.8))
    out = np.zeros(stack.shape[1:], np.float32)
    out[ok] = np.where(hi - lo <= max_spread, med, 0)
    return out


def foreground(depth: np.ndarray, empty: np.ndarray, margin: float = 0.04) -> np.ndarray:
    """Pixels clearly nearer than the empty room. Where the empty room has no
    depth nothing can be compared, so those count as foreground and are left to
    the geometric selection."""
    fg = (depth > 0) & ((empty <= 0) | (depth < empty - margin * np.maximum(1, empty / 2)))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return fg.astype(bool)


def low_foreground(depth: np.ndarray, empty: np.ndarray, near: np.ndarray, intr: Intrinsics, cam: np.ndarray,
                   height: float = 0.012, reach: float = 0.12) -> np.ndarray:
    """Toes and heel edges: pixels a little above the empty room's floor and joined to
    the body ``near`` within ``reach`` metres. Seen at a slant they are too close to the
    floor for ``foreground``, which took 8 cm off a real foot."""
    z = lambda d: point_map(d, intr) @ cam[2, :3] + cam[2, 3]
    ze, zd = z(empty), z(depth)
    floor = (empty > 0) & (np.abs(ze) < 0.03)
    low = (depth > 0) & floor & (depth < empty) & (zd - ze > height) & (zd < 0.10)
    low = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    foot = near & (zd < 0.15)
    if not foot.any():
        return np.zeros_like(low)
    n, lab = cv2.connectedComponents((low | foot).astype(np.uint8))
    joined = np.zeros(n, bool)
    joined[np.unique(lab[foot])] = True
    joined[0] = False
    px = max(1, round(reach * intr.fx / float(np.median(depth[foot]))))
    close = cv2.distanceTransform((~foot).astype(np.uint8), cv2.DIST_L2, 5) < px
    return low & joined[lab] & close


def outline(mask: np.ndarray, color: np.ndarray, empty_color: np.ndarray, border: int = 6,
            min_contrast: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel body outline (M,2) and outward normals from colour.

    The depth mask only says where to look: its edge is a few pixels off. Along
    each normal the edge is where the difference to the empty room falls halfway
    from its level on the body to its level on the background. Places without
    clear contrast, or near the image border, are left out."""
    n_lab, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n_lab < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    m = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    far = cv2.dilate(m, np.ones((61, 61), np.uint8)) == 0
    c, e = color.astype(np.float32), empty_color.astype(np.float32)
    if far.sum() > 1000:  # auto-exposure differs between the empty room and the scan
        e = e * np.median(c[far] / np.maximum(e[far], 1), 0)
    diff = np.abs(cv2.GaussianBlur(c, (0, 0), 1) - cv2.GaussianBlur(e, (0, 0), 1)).max(-1)
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    p = np.concatenate([x[:, 0] for x in cs if len(x) > 60]).astype(np.float32)
    g = np.stack([gx, gy], -1)[p[:, 1].astype(int), p[:, 0].astype(int)]
    n = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    s = np.arange(-9, 11.01, 0.5, dtype=np.float32)
    q = p[:, None] + s[None, :, None] * n[:, None]
    prof = cv2.remap(diff, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside, outside = np.median(prof[:, s <= -4], 1), np.median(prof[:, s >= 7], 1)
    half = 0.5 * (inside + outside)
    below = prof < half[:, None]
    last = np.where(below.any(1), below.argmax(1), 0)  # first sample past the edge
    ok = (inside - outside > min_contrast) & (last > np.searchsorted(s, -4)) & below[:, -8:].all(1)
    i = np.nonzero(ok)[0]
    a, b = prof[i, last[i] - 1], prof[i, last[i]]
    at = s[last[i] - 1] + 0.5 * (a - half[i]) / np.maximum(a - b, 1e-6)
    p, n = p[i] + at[:, None] * n[i], n[i]
    H, W = m.shape
    keep = (p > border).all(1) & (p[:, 0] < W - 1 - border) & (p[:, 1] < H - 1 - border)
    return p[keep].astype(np.float32), n[keep].astype(np.float32)


def find_floor(empty: np.ndarray, intr: Intrinsics, down: np.ndarray, tol: float = 0.012,
               max_tilt_deg: float = 45.0, seed: int = 0) -> tuple[np.ndarray, float]:
    """RANSAC floor plane (n, d), n.x + d = 0 with n pointing up, camera frame.
    ``down`` is a rough gravity direction (which image edge is the bottom)."""
    P = point_map(empty, intr)[::4, ::4].reshape(-1, 3)
    P = P[(P[:, 2] > 0.3) & (P[:, 2] < 5)]
    rng = np.random.default_rng(seed)
    up = -down / np.linalg.norm(down)
    # the floor is below the camera
    P = P[P @ up < -0.2]
    if len(P) < 300:
        raise RuntimeError("too little depth below the camera to find the floor")
    best_n, best = 0, None
    for _ in range(1500):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n = n / np.linalg.norm(n)
        n = n if n @ up > 0 else -n
        if n @ up < np.cos(np.radians(max_tilt_deg)):
            continue
        d = -n @ a
        # a table or bed is not the floor: nothing much may lie below it
        s = P @ n + d
        score = int((np.abs(s) < tol).sum()) - 2 * int((s < -4 * tol).sum())
        if score > best_n:
            best_n, best = score, (n, d)
    if best is None:
        raise RuntimeError("could not find the floor in the empty-room frames; is the floor in view?")
    n, d = best
    for _ in range(3):
        q = P[np.abs(P @ n + d) < tol]
        c = q.mean(0)
        m = np.linalg.svd(q - c, full_matrices=False)[2][2]
        n = m if m @ up > 0 else -m
        d = float(-n @ c)
    return n, d


def camera_pose(n: np.ndarray, d: float) -> np.ndarray:
    """Camera-to-world for floor plane (n, d): z up, floor z=0, the camera above
    the origin and looking along +y (so an Anny body, facing -y, faces it)."""
    fwd = np.array([0, 0, 1.0]) - n[2] * n
    y = fwd / np.linalg.norm(fwd)
    x = np.cross(y, n)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, n])
    T[2, 3] = d
    return T


def stop_points(depths: list[np.ndarray], empty: np.ndarray, intr: Intrinsics, cam: np.ndarray,
                max_range: float = 3.0, colors=None, empty_color=None) -> tuple[list[FramePoints], np.ndarray]:
    """Fitting points per stop and the subject's median floor position."""
    masks = [foreground(z, empty) for z in depths]
    xy = []
    for z, m in zip(depths, masks):
        p = point_map(z, intr)[m & (z < max_range)] @ cam[:3, :3].T + cam[:3, 3]
        p = p[(p[:, 2] > 0.6) & (p[:, 2] < 1.5)]
        if len(p) < 500:
            raise RuntimeError("no person found in front of the empty room at one of the stops")
        xy.append(np.median(p[:, :2], 0))
    axis = np.median(xy, 0)
    # the visible surface is on the camera's side of the body axis
    axis = axis + 0.1 * axis / np.linalg.norm(axis)
    frames = [extract(z, intr, cam, m | low_foreground(z, empty, m, intr, cam), axis, radius=0.75, z_floor=0.015, max_range=max_range,
                      max_incidence_deg=72, mask_dilate=1, index=k, t=float(k))
              for k, (z, m) in enumerate(zip(depths, masks))]
    if colors is not None:
        for f, m, c in zip(frames, masks, colors):
            f.outline, f.outline_n = outline(m, c, empty_color)
            f.intr = intr
    return frames, axis


def head_points(depths: list[np.ndarray], empty: np.ndarray, intr: Intrinsics, cam: np.ndarray, colors=None,
                empty_color=None, below_top: float = 0.42, max_range: float = 1.4, first_index: int = 100) -> list[FramePoints]:
    """Fitting points of a close-up: head, neck and the top of the shoulders."""
    masks = [foreground(z, empty) & (z < max_range) for z in depths]
    frames = []
    for k, (z, m) in enumerate(zip(depths, masks)):
        p = point_map(z, intr)[m] @ cam[:3, :3].T + cam[:3, 3]
        if len(p) < 2000:
            raise RuntimeError(f"no head found in front of the empty room at stop {k}")
        # the highest 5 mm layer with a real patch of points, not a stray pixel
        h, e = np.histogram(p[:, 2], np.arange(p[:, 2].min(), p[:, 2].max() + 0.01, 0.005))
        top = e[1 + np.nonzero(h > 30)[0].max()]
        axis = np.median(p[p[:, 2] > top - 0.25][:, :2], 0)
        axis = axis + 0.05 * (axis - cam[:2, 3]) / np.linalg.norm(axis - cam[:2, 3])
        f = extract(z, intr, cam, m, axis, radius=0.32, z_floor=top - below_top, z_max=top + 0.02, max_range=max_range,
                    max_incidence_deg=72, voxel=0.003, mask_dilate=1, index=first_index + k, t=float(k))
        f.head = True
        if colors is not None:
            ol, on = outline(m, colors[k], empty_color)
            # arms and lap are posed differently than in the body scan: keep only
            # outline from the same height range, judged at the subject's distance
            ray = np.c_[(ol - [intr.cx, intr.cy]) / [intr.fx, intr.fy], np.ones(len(ol))] @ cam[:3, :3].T
            dist = np.linalg.norm(axis - cam[:2, 3])
            z_ol = cam[2, 3] + ray[:, 2] * dist / np.maximum(np.linalg.norm(ray[:, :2], axis=1), 1e-6)
            hi = z_ol > top - below_top + 0.05
            f.outline, f.outline_n, f.intr = ol[hi], on[hi], intr
        frames.append(f)
    return frames


def load_stops(seq: Sequence) -> tuple[list[np.ndarray], np.ndarray, dict]:
    info = seq.meta["stops"]
    fuse = lambda ids: fuse_depth(np.stack([seq.depth(i) for i in ids]))
    return [fuse(ids) for ids in info["frames"]], fuse(info["empty"]), info


def load_colors(seq: Sequence, max_frames: int = 9) -> tuple[list[np.ndarray], np.ndarray]:
    """Median colour image per stop, and of the empty room."""
    def med(ids):
        ids = [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, max_frames).astype(int))]
        return np.median(np.stack([seq.color(i) for i in ids]), 0).astype(np.uint8)
    info = seq.meta["stops"]
    return [med(ids) for ids in info["frames"]], med(info["empty"])


def reconstruct_stops(seq_dir: Path, out: Path, cfg=None, log=print, heads=(), foot_length=None) -> dict:
    """``foot_length``: measured (left, right) heel to longest toe, metres."""
    import torch

    from .body import Body
    from .fit import FitConfig, Fitter
    from .measure import measure
    from .reconstruct import write_obj, write_ply

    t0 = time.time()
    seq = Sequence.load(seq_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log("[1/4] fusing each stop")
    depths, empty, info = load_stops(seq)
    log("[2/4] floor and body points")
    n, d = find_floor(empty, seq.intrinsics, np.array(info["down"], float))
    cam = camera_pose(n, d)
    log(f"  camera {d:.2f} m above the floor, pitched {np.degrees(np.arcsin(-n[2])):+.0f} deg (negative = down)")
    colors, empty_color = load_colors(seq)
    frames, axis = stop_points(depths, empty, seq.intrinsics, cam, colors=colors, empty_color=empty_color)
    log(f"  outline points per stop: {[len(f.outline) for f in frames]}")
    log(f"  {len(frames)} stops, {[len(f.pts) for f in frames]} points, subject {axis[1]:.2f} m away")
    write_ply(out / "scan_points.ply", np.concatenate([f.pts for f in frames]))
    for f in frames:
        write_ply(out / f"stop_{f.index}.ply", f.pts)
    log("[3/4] fitting Anny")
    body = Body()
    cfg = cfg or FitConfig(per_frame_torso=True)
    if foot_length:
        cfg.foot_length = tuple(foot_length)
    fitter = Fitter(body, frames, cfg, log=log, stop_yaw=np.radians(info["yaw_deg"]))
    fitter.fit(center_xy=tuple(axis))
    body_mm = [round(1000 * x, 1) for x in fitter.stop_residuals()]
    head_mm = []
    if heads:
        log("  refining head and neck from close-ups")
        from .landmarks import FaceMarks
        find_marks = FaceMarks()
        hf, hy = [], []
        for h in heads:
            hs = Sequence.load(h)
            hi = hs.meta["stops"]
            if not hi.get("head"):
                raise RuntimeError(f"{h} is not a head close-up (record it with `bodyscan view --head`)")
            up = np.array(hi["up"] or [-x for x in hi["down"]], float)
            hd, he, _ = load_stops(hs)
            hc, hec = load_colors(hs)
            new = head_points(hd, he, hs.intrinsics, camera_pose(up / np.linalg.norm(up), 0.0), hc, hec,
                              first_index=100 + len(hf))
            for f, c, y in zip(new, hc, hi["yaw_deg"]):
                f.marks, f.intr = find_marks(c, f.cam, y), hs.intrinsics
            log(f"  eyes, nose and ears found per stop: {[len(f.marks) for f in new]}")
            log(f"  {h}: {len(new)} stops, {[len(f.pts) for f in new]} points")
            hf += new
            hy += list(np.radians(hi["yaw_deg"]))
        fitter.refine_head(hf, hy)
        head_mm = [round(1000 * x, 1) for x in fitter.stop_residuals()[len(frames):]]
        log(f"  median scan-to-body distance per close-up stop (mm): {head_mm}")
        if max(head_mm) > 4:
            log("  WARNING: a close-up stop did not fit; don't trust head and neck")
    res = fitter.result()
    fit_mm = body_mm
    log(f"  median scan-to-body distance per stop (mm): {fit_mm}")
    bad = [k for k, x in enumerate(fit_mm) if x > max(6.0, 2 * float(np.median(fit_mm)))]
    if bad:
        log(f"  WARNING: stops {bad} did not fit; don't trust these measurements")
    log("[4/4] export + measurements")
    drop = lambda V: V - np.array([0, 0, V[:, 2].min()])
    write_obj(out / "body_stance.obj", drop(res["stance"]), body.faces_np)
    write_obj(out / "body_apose.obj", drop(res["canonical"]), body.faces_np)
    write_obj(out / "body_tpose.obj", drop(res["tpose"]), body.faces_np)
    m, ma = (measure(res["stance"], body, res["stance_bone_heads"]), measure(res["canonical"], body, res["bone_heads"]))
    with torch.no_grad():
        feet = (100 * fitter.foot_lengths()).numpy().round(1).tolist()
    log(f"  foot length left/right: {feet} cm" + ("" if cfg.foot_length else " (a guess: pass --foot-length)"))
    foot_mm = round(1000 * fitter.foot_residual(), 1)
    log(f"  median scan-to-body distance at the feet: {foot_mm} mm")
    if foot_mm > 6:
        log("  WARNING: the feet did not fit; don't trust their shape or direction, or the ankles")
    report = dict(measurements_cm=m["cm"], measurements_apose_cm=ma["cm"], levels_m=m["levels_m"],
                  phenotype=res["phenotype"], stop_yaw_deg=np.degrees(res["stop_yaw"]).round(1).tolist(),
                  stop_fit_mm=fit_mm, bad_stops=bad, head_fit_mm=head_mm,
                  foot_length_cm=feet, foot_length_measured=bool(cfg.foot_length), foot_fit_mm=foot_mm,
                  camera_height_m=d, seconds=round(time.time() - t0, 1), fit_config=asdict(fitter.cfg))
    np.savez_compressed(out / "fit.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    (out / "measurements.json").write_text(json.dumps(report, indent=1))
    log(f"  fitted turns (deg): {report['stop_yaw_deg']}")
    log(f"done in {report['seconds']:.0f}s -> {out}")
    return report
