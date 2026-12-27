"""On-disk RGB-D sequence format shared by the Orbbec recorder and the
synthetic renderer.

A sequence is a directory:

    meta.json            intrinsics, depth units, per-frame file names + timestamps
    color/000000.png     8-bit RGB (stored as PNG, BGR on disk via OpenCV)
    depth/000000.png     uint16 depth, ``depth_units_per_m`` units per metre, 0 = invalid
    imu.csv              optional: t,ax,ay,az,gx,gy,gz (camera frame)
    gt/                  synthetic only: ground truth (poses.npy, mask/, subject.npz, ...)

Depth is registered to the colour camera, so one set of intrinsics serves both.
Camera poses everywhere in this package are camera-to-world 4x4 matrices in
the OpenCV convention (x right, y down, z forward).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    def scaled(self, s: float) -> "Intrinsics":
        """Intrinsics for the image resized by factor ``s`` (pixel-centre convention)."""
        return Intrinsics(
            width=int(round(self.width * s)),
            height=int(round(self.height * s)),
            fx=self.fx * s,
            fy=self.fy * s,
            cx=(self.cx + 0.5) * s - 0.5,
            cy=(self.cy + 0.5) * s - 0.5,
        )

    def to_dict(self) -> dict:
        return dict(width=self.width, height=self.height, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy)


@dataclass
class Sequence:
    root: Path
    intrinsics: Intrinsics
    depth_units_per_m: float
    frames: list[dict]
    meta: dict = field(default_factory=dict)

    @staticmethod
    def load(root: str | Path) -> "Sequence":
        root = Path(root)
        meta = json.loads((root / "meta.json").read_text())
        return Sequence(
            root=root,
            intrinsics=Intrinsics(**meta["intrinsics"]),
            depth_units_per_m=float(meta["depth_units_per_m"]),
            frames=meta["frames"],
            meta=meta,
        )

    def __len__(self) -> int:
        return len(self.frames)

    def color(self, i: int) -> np.ndarray:
        """HxWx3 uint8 RGB."""
        img = cv2.imread(str(self.root / self.frames[i]["color"]), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def depth(self, i: int) -> np.ndarray:
        """HxW float32 metres, 0 = invalid."""
        d = cv2.imread(str(self.root / self.frames[i]["depth"]), cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) / self.depth_units_per_m

    def timestamp(self, i: int) -> float:
        return float(self.frames[i].get("t", i / 30.0))

    def gt_path(self, name: str) -> Path:
        return self.root / "gt" / name

    @property
    def has_gt(self) -> bool:
        return (self.root / "gt").is_dir()


class SequenceWriter:
    def __init__(self, root: str | Path, intrinsics: Intrinsics, depth_units_per_m: float = 1000.0, **extra_meta):
        self.root = Path(root)
        (self.root / "color").mkdir(parents=True, exist_ok=True)
        (self.root / "depth").mkdir(parents=True, exist_ok=True)
        self.intrinsics = intrinsics
        self.depth_units_per_m = depth_units_per_m
        self.extra = extra_meta
        self.frames: list[dict] = []

    def add(self, rgb: np.ndarray, depth_m: np.ndarray | None = None, t: float | None = None,
            depth_raw: np.ndarray | None = None) -> int:
        """Add a frame. Give either ``depth_m`` (float metres) or ``depth_raw``
        (uint16 already in ``depth_units_per_m``)."""
        i = len(self.frames)
        name = f"{i:06d}.png"
        cv2.imwrite(str(self.root / "color" / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if depth_raw is None:
            depth_raw = np.clip(np.round(depth_m * self.depth_units_per_m), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(self.root / "depth" / name), depth_raw)
        self.frames.append(dict(color=f"color/{name}", depth=f"depth/{name}", t=float(t if t is not None else i / 30.0)))
        return i

    def close(self) -> None:
        meta = dict(
            intrinsics=self.intrinsics.to_dict(),
            depth_units_per_m=self.depth_units_per_m,
            frames=self.frames,
            **self.extra,
        )
        (self.root / "meta.json").write_text(json.dumps(meta, indent=1))


class ScaledSequence:
    """Read-only view of a sequence resized by ``scale`` (colour area-averaged,
    depth nearest-neighbour so no invalid/mixed depths are invented)."""

    def __init__(self, seq: Sequence, scale: float):
        self.seq, self.scale = seq, scale
        self.intrinsics = seq.intrinsics.scaled(scale) if scale != 1 else seq.intrinsics
        self.root, self.frames, self.meta = seq.root, seq.frames, seq.meta
        self.depth_units_per_m = seq.depth_units_per_m

    def __len__(self) -> int:
        return len(self.seq)

    def _size(self):
        return (self.intrinsics.width, self.intrinsics.height)

    def color(self, i: int) -> np.ndarray:
        c = self.seq.color(i)
        return c if self.scale == 1 else cv2.resize(c, self._size(), interpolation=cv2.INTER_AREA)

    def depth(self, i: int) -> np.ndarray:
        d = self.seq.depth(i)
        return d if self.scale == 1 else cv2.resize(d, self._size(), interpolation=cv2.INTER_NEAREST)

    def timestamp(self, i: int) -> float:
        return self.seq.timestamp(i)

    def gt_path(self, name: str) -> Path:
        return self.seq.gt_path(name)

    @property
    def has_gt(self) -> bool:
        return self.seq.has_gt
