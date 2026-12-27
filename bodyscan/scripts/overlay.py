"""Front/side point overlays of two Anny-topology meshes (GT green, fit red)."""
import sys
import cv2
import numpy as np
from bodyscan.body import Body
from bodyscan.synth.subject import gt_stance


def draw(views, out, size=500):
    tiles = []
    for name, ax in (("front", (0, 2)), ("side", (1, 2))):
        img = np.full((size, size, 3), 255, np.uint8)
        allp = np.concatenate([v for v, _ in views])
        lo, hi = allp.min(0), allp.max(0)
        s = (size - 20) / max(hi[ax[0]] - lo[ax[0]], hi[ax[1]] - lo[ax[1]])
        for v, col in views:
            u = ((v[:, ax[0]] - lo[ax[0]]) * s + 10).astype(int)
            w = (size - 10 - (v[:, ax[1]] - lo[ax[1]]) * s).astype(int)
            img[np.clip(w, 0, size - 1), np.clip(u, 0, size - 1)] = col
        cv2.putText(img, name, (10, 25), 0, 0.7, (0, 0, 0), 2)
        tiles.append(img)
    cv2.imwrite(out, np.hstack(tiles))


if __name__ == "__main__":
    work, out = sys.argv[1], sys.argv[2]
    b = Body()
    d = np.load(f"{work}/subject.npz")
    r = np.load(f"{work}/fit_ideal.npz")
    gv, _ = gt_stance(b, d)
    fv = r["stance"]
    fv = fv - fv.mean(0) + gv.mean(0)
    draw([(gv, (0, 160, 0)), (fv, (0, 0, 255))], out)
