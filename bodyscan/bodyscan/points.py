"""Per-frame body point clouds in the gravity-aligned world frame.

Body points are selected geometrically: inside a vertical cylinder around the
subject and above the floor, intersected with a dilated person mask (which
keeps out anything else that wanders into the cylinder). Pixels next to depth
discontinuities are dropped - stereo depth there is "fattened" towards the
foreground, which would bias every girth outward.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .seq import Intrinsics


@dataclass
class FramePoints:
    index: int
    t: float
    cam: np.ndarray  # 4x4 camera-to-world
    pts: np.ndarray  # (N,3) world
    nrm: np.ndarray  # (N,3) world, facing the camera
    # optional body outline in the image: pixel positions, outward normals, camera
    outline: np.ndarray | None = None  # (M,2)
    outline_n: np.ndarray | None = None  # (M,2)
    intr: Intrinsics | None = None
    head: bool = False  # close-up of head and neck: feet unseen, camera height unknown
    marks: dict | None = None  # close-ups: pixel positions of eyes, nose, ears (landmarks.NAMES)


def point_map(depth: np.ndarray, intr: Intrinsics) -> np.ndarray:
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.dstack([(u - intr.cx) / intr.fx * depth, (v - intr.cy) / intr.fy * depth, depth])


def normal_map(P: np.ndarray, valid: np.ndarray, step: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Normals from central differences of the point map, facing the camera."""
    du = np.zeros_like(P)
    dv = np.zeros_like(P)
    du[:, step:-step] = P[:, 2 * step:] - P[:, :-2 * step]
    dv[step:-step] = P[2 * step:] - P[:-2 * step]
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(norm, 1e-12)
    flip = np.sum(n * P, -1) > 0
    n[flip] *= -1
    ok = valid.copy()
    ok[:, step:-step] &= valid[:, 2 * step:] & valid[:, :-2 * step]
    ok[step:-step] &= valid[2 * step:] & valid[:-2 * step]
    ok[:step] = ok[-step:] = False
    ok[:, :step] = ok[:, -step:] = False
    return n, ok & (norm[..., 0] > 0)


def discontinuity_mask(depth: np.ndarray, jump: float = 0.03, px: int = 2) -> np.ndarray:
    """True near depth jumps (or holes) larger than ``jump`` metres."""
    big = np.where(depth > 0, depth, 100).astype(np.float32)
    k = np.ones((2 * px + 1,) * 2, np.uint8)
    lo = cv2.erode(big, k)
    hi = cv2.dilate(np.where(depth > 0, depth, 0).astype(np.float32), k)
    return (hi - lo) > jump


def extract(depth: np.ndarray, intr: Intrinsics, cam: np.ndarray, person_mask: np.ndarray,
            axis_xy: np.ndarray, radius: float = 0.65, z_floor: float = 0.012, z_max: float = 2.4,
            max_range: float = 2.5, max_incidence_deg: float = 75.0, voxel: float = 0.006,
            index: int = 0, t: float = 0.0, mask_dilate: int | None = None) -> FramePoints:
    valid = (depth > 0) & (depth < max_range) & ~discontinuity_mask(depth)
    mask_dilate = mask_dilate or max(3, round(0.04 * depth.shape[1]))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mask_dilate + 1,) * 2)
    valid &= cv2.dilate(person_mask.astype(np.uint8), k).astype(bool)
    P = point_map(depth, intr)
    N, nok = normal_map(P, depth > 0)
    valid &= nok
    # incidence angle between the viewing ray and the surface normal
    ray = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-9)
    cos = -np.sum(ray * N, -1)
    valid &= cos > np.cos(np.radians(max_incidence_deg))
    p = P[valid] @ cam[:3, :3].T + cam[:3, 3]
    n = N[valid] @ cam[:3, :3].T
    keep = (np.linalg.norm(p[:, :2] - axis_xy, axis=1) < radius) & (p[:, 2] > z_floor) & (p[:, 2] < z_max)
    p, n = p[keep], n[keep]
    if voxel and len(p):
        key = np.floor(p / voxel).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        p, n = p[first], n[first]
    return FramePoints(index=index, t=t, cam=cam, pts=p.astype(np.float32), nrm=n.astype(np.float32))
