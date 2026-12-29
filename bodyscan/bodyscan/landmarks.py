"""Eyes, nose and ears in close-up colour images (torchvision Keypoint R-CNN, runs
locally; the weights are downloaded once).

Depth alone barely shows where the features of a face are: a smooth face fits it
almost as well with the eyes a centimetre off. The detector also returns confident
positions for features that are hidden, so which ones to believe is decided from
the direction the person was asked to face.
"""

from __future__ import annotations

import numpy as np
import torch

NAMES = ("nose", "eye.L", "eye.R", "ear.L", "ear.R")  # COCO keypoints 0-4


def visible(yaw_deg: float) -> list[str]:
    """Features in view when the person has turned ``yaw_deg`` to their left."""
    a = (yaw_deg + 180) % 360 - 180
    out = ["nose"] if abs(a) < 100 else []
    # the far eye of a half-turned face is at its very edge, and found poorly
    out += ["eye.L"] if -60 < a < 30 else []
    out += ["eye.R"] if -30 < a < 60 else []
    out += ["ear.R"] if 30 < a < 150 else []  # turned left: the right side shows
    out += ["ear.L"] if -150 < a < -30 else []
    return out


def upright_turns(up_cam: np.ndarray) -> int:
    """How many counter-clockwise quarter turns put ``up_cam`` at the image top."""
    x, y = up_cam[:2]
    if abs(x) > abs(y):
        return 1 if x > 0 else 3
    return 0 if y < 0 else 2


def unrotate(p: np.ndarray, turns: int, shape: tuple[int, int]) -> np.ndarray:
    """Pixels of ``np.rot90(img, turns)`` back to pixels of ``img`` (H, W)."""
    H, W = shape
    x, y = p[:, 0], p[:, 1]
    return np.stack([(x, y), (W - 1 - y, x), (W - 1 - x, H - 1 - y), (y, H - 1 - x)][turns], 1)


class FaceMarks:
    def __init__(self, min_score: float = 10.0, size: int = 512):
        from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights as W, keypointrcnn_resnet50_fpn
        self.net = keypointrcnn_resnet50_fpn(weights=W.DEFAULT, min_size=size, max_size=2 * size, box_detections_per_img=3).eval()
        self.min_score = min_score

    def __call__(self, rgb: np.ndarray, cam: np.ndarray, yaw_deg: float) -> dict[str, np.ndarray]:
        """Visible features as {name: (u, v)}. ``cam`` is camera-to-world."""
        want = visible(yaw_deg)
        if not want:
            return {}
        k = upright_turns(cam[2, :3])  # world up in camera axes
        img = np.ascontiguousarray(np.rot90(rgb, k))
        with torch.no_grad():
            o = self.net([torch.from_numpy(img).permute(2, 0, 1).float() / 255])[0]
        if not len(o["scores"]) or o["scores"][0] < 0.8:
            return {}
        p = unrotate(o["keypoints"][0, :5, :2].numpy(), k, rgb.shape[:2])
        s = o["keypoints_scores"][0, :5].numpy()
        return {n: p[i] for i, n in enumerate(NAMES) if n in want and s[i] >= self.min_score}
