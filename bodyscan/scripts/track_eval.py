"""Tracking-only check: SLAM on the background vs. GT camera poses."""
import sys, time
import numpy as np
from pathlib import Path
from bodyscan.seq import Sequence
from bodyscan.reconstruct import compute_masks, _horn
from bodyscan.track import track, refine_to_map
seq = Sequence.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
use_gt = len(sys.argv) > 3 and sys.argv[3] == "gtmask"
masks = compute_masks(seq, out, use_gt, print)
gt = np.load(seq.gt_path("poses.npy"))
def ate(p):
    T = _horn(p[:, :3, 3], gt[:, :3, 3]); e = np.einsum("ij,njk->nik", T, p)
    d = np.linalg.norm(e[:, :3, 3] - gt[:, :3, 3], axis=1)
    r = [np.degrees(np.arccos(np.clip((np.trace(a[:3,:3].T @ b[:3,:3]) - 1) / 2, -1, 1))) for a, b in zip(e, gt)]
    return f"ATE median {np.median(d)*1000:.1f} mm, p95 {np.percentile(d,95)*1000:.1f}, max {d.max()*1000:.1f}; rot median {np.median(r):.2f} max {np.max(r):.2f} deg"
t = time.time(); p, bg = track(seq, masks); print("track", time.time() - t, ate(p))
p2 = p
np.save(out / "cameras_slam.npy", p2)
import open3d as o3d; o3d.t.io.write_point_cloud(str(out / "background.ply"), bg)
