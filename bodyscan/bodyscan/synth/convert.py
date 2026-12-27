"""Turn Blender EXR renders into a sequence that looks like Gemini 336L output.

Depth noise model (active IR stereo):
  * disparity noise sigma_d (px at the sensor's native 1280-wide resolution),
    spatially correlated over a few pixels like a block matcher's output, so
    sigma_z = z^2 / (f_native * baseline) * sigma_d
  * foreground edge fattening and flying pixels at depth discontinuities
  * dropouts at grazing angles and random small holes
  * optional global depth scale bias (an uncalibrated camera)
  * 1 mm quantisation (the camera's uint16 depth unit)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import OpenEXR

from ..seq import Intrinsics, SequenceWriter

BASELINE_M = 0.095
NATIVE_WIDTH = 1280


def read_exr(path: Path) -> dict[str, np.ndarray]:
    ch = {}
    for part in OpenEXR.File(str(path)).parts:
        ch.update({k: v.pixels for k, v in part.channels.items()})
    return dict(
        rgb=ch["ViewLayer.Combined"][..., :3],
        z=ch["ViewLayer.Depth.Z"],
        index=ch["ViewLayer.Object Index.X"],
    )


def linear_to_srgb8(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.round(s * 255).astype(np.uint8)


def correlated_noise(rng, shape, ksize=5):
    n = rng.standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), ksize / 3)
    return n / (n.std() + 1e-9)


def stereo_depth(z: np.ndarray, intr: Intrinsics, rng, sigma_d=0.2, scale_bias=0.0,
                 edge_px=1, hole_frac=0.01, max_range=6.0) -> np.ndarray:
    z = z.astype(np.float32).copy()
    z[~np.isfinite(z) | (z > max_range) | (z < 0.17)] = 0
    valid = z > 0
    f_native = intr.fx * NATIVE_WIDTH / intr.width
    sigma_z = z * z / (f_native * BASELINE_M) * sigma_d
    out = z + sigma_z * correlated_noise(rng, z.shape)

    # depth discontinuities: fatten the foreground, scatter flying pixels
    zf = np.where(valid, z, 1e3)
    zmin = cv2.erode(zf, np.ones((2 * edge_px + 1,) * 2, np.uint8))
    zmax = cv2.dilate(np.where(valid, z, 0), np.ones((3, 3), np.uint8))
    edge = (zmax - zmin) > 0.05
    fatten = edge & (zmin < z - 0.05) & valid
    out[fatten] = zmin[fatten] + sigma_z[fatten] * rng.standard_normal(fatten.sum())
    fly = edge & (rng.random(z.shape) < 0.3)
    out[fly] = np.where(rng.random(fly.sum()) < 0.5, 0, (zmin[fly] + z[fly]) / 2)

    # grazing angles: depth gradient (metres per pixel) vs. depth
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8
    slope = np.hypot(gx, gy) * intr.fx / np.maximum(z, 1e-3)  # ~tan(incidence)
    out[(slope > 5.7) & ~edge] = 0  # > ~80 deg

    # small holes
    holes = (correlated_noise(rng, z.shape, 9) > 2.6) | (rng.random(z.shape) < hole_frac * 0.2)
    out[holes] = 0
    out[~valid] = 0
    out *= 1.0 + scale_bias
    return np.round(out * 1000) / 1000  # mm quantisation


def convert(render_dir: Path, subject_dir: Path, out: Path, seed=0, sigma_d=0.2, scale_bias=0.0) -> Path:
    render_dir, subject_dir, out = Path(render_dir), Path(subject_dir), Path(out)
    info = json.loads((subject_dir / "measurements.json").read_text())
    intr = Intrinsics(**info["intrinsics"])
    subj = np.load(subject_dir / "subject.npz")
    t_all = subj["t"]
    rng = np.random.default_rng(seed)
    files = sorted((render_dir / "exr").glob("*.exr"))
    idx = [int(f.stem) for f in files]
    w = SequenceWriter(out, intr, 1000.0, source="synthetic",
                       synthetic=dict(sigma_d=sigma_d, scale_bias=scale_bias, seed=seed))
    (out / "gt" / "mask").mkdir(parents=True, exist_ok=True)
    # fixed exposure for the whole sequence (like a camera with AE locked):
    # put the 90th percentile of the first frame's luminance at 0.6
    lum = read_exr(files[0])["rgb"].mean(-1)
    exposure = 0.6 / max(float(np.percentile(lum, 90)), 1e-6)
    for f, i in zip(files, idx):
        e = read_exr(f)
        rgb = linear_to_srgb8(e["rgb"] * exposure)
        rgb = np.clip(rgb.astype(np.int16) + rng.normal(0, 2.0, rgb.shape).round().astype(np.int16), 0, 255).astype(np.uint8)
        d = stereo_depth(e["z"], intr, rng, sigma_d=sigma_d, scale_bias=scale_bias)
        k = w.add(rgb, d, t=float(t_all[i]))
        cv2.imwrite(str(out / "gt" / "mask" / f"{k:06d}.png"), ((e["index"] > 0.5) * 255).astype(np.uint8))
    w.close()
    np.save(out / "gt" / "poses.npy", subj["cams"][idx])
    np.save(out / "gt" / "frame_index.npy", np.array(idx))
    shutil.copy(subject_dir / "subject.npz", out / "gt" / "subject.npz")
    shutil.copy(subject_dir / "measurements.json", out / "gt" / "measurements.json")
    return out
