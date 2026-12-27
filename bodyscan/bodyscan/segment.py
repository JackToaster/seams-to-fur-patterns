"""Person masks, used only to keep the person out of camera tracking.

The body points that get fitted are selected geometrically later (a cylinder
above the floor, see ``points.py``), so these masks only have to be generous,
not precise. The model is torchvision's DeepLabV3 (weights are downloaded once
from download.pytorch.org; images never leave the machine).
"""

from __future__ import annotations

import numpy as np
import torch

_PERSON = 15  # Pascal VOC class index


class PersonSegmenter:
    def __init__(self):
        from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

        w = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=w).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, threshold: float = 0.3) -> np.ndarray:
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        x = ((x - self.mean) / self.std)[None]
        logits = self.model(x)["out"][0]
        prob = logits.softmax(0)[_PERSON]
        return (prob > threshold).numpy()


def depth_refine(mask: np.ndarray, depth: np.ndarray, tol: float = 0.6) -> np.ndarray:
    """Grow the mask over pixels whose depth is within ``tol`` of the person's
    median depth and that touch the mask (catches limbs the network misses)."""
    import cv2

    if mask.sum() < 50:
        return mask
    zmed = np.median(depth[mask & (depth > 0)]) if (mask & (depth > 0)).any() else 0
    near = (depth > 0) & (np.abs(depth - zmed) < tol)
    grown = mask.copy()
    k = np.ones((5, 5), np.uint8)
    for _ in range(6):
        grown = cv2.dilate(grown.astype(np.uint8), k).astype(bool) & (near | mask)
    return grown | mask
