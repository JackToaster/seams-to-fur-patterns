"""Rigged Blender file of a reconstruction: Anny's own quads, UVs, skeleton and skin
weights on the fitted shape, with the A-pose as rest pose."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .body import Body


def bone_tails(body: Body, heads: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Where to draw each bone's end: at its main child, else through its own flesh."""
    m = body.model
    w, idx, par = m.vertex_bone_weights.numpy(), m.vertex_bone_indices.numpy(), np.array(m.bone_parents)
    # a bone's main child is the one that carries on its name or the limb, i.e. moves the most body
    load = np.bincount(idx.ravel(), w.ravel(), len(heads))
    for j in range(len(heads) - 1, 0, -1):
        load[par[j]] += load[j]
    tails = np.zeros_like(heads)
    for j in range(len(heads)):
        kids = np.nonzero(par == j)[0]
        if len(kids):
            tails[j] = heads[kids[load[kids].argmax()]]
        else:
            v = V[((idx == j) & (w > 0.3)).any(1)]
            tails[j] = heads[j] + 2 * (v.mean(0) - heads[j]) if len(v) else heads[j]
        if np.linalg.norm(tails[j] - heads[j]) < 0.005:
            d = heads[j] - heads[par[j]] if par[j] >= 0 else np.array([0, 0, 1.0])
            tails[j] = heads[j] + 0.02 * d / max(np.linalg.norm(d), 1e-6)
    return tails


def rig_data(out: Path, body: Body) -> dict:
    import anny
    import torch

    fit = np.load(Path(out) / "fit.npz")
    V, heads = fit["canonical"], fit["bone_heads"].astype(float)
    if "stance_motion" not in fit:
        raise RuntimeError(f"{out} is from an older version: run the reconstruction again to rig it")
    fitted = {"A-pose": V, "T-pose": fit["tpose"], "Standing": fit["stance"]}
    poses = {"A-pose": np.tile(np.eye(4), (len(heads), 1, 1)), "T-pose": fit["tpose_motion"].astype(float),
             "Standing": fit["stance_motion"].astype(float)}
    lift = -V[:, 2].min()
    up = np.eye(4)
    up[2, 3] = lift
    verts = {}
    for k, D in poses.items():
        v = fitted[k]
        ground = np.eye(4)
        ground[2, 3] = -v[:, 2].min()  # feet on the floor in every pose
        poses[k] = ground @ D @ np.linalg.inv(up)
        verts[k] = v + ground[:3, 3]
    quads = anny.Anny(topology="anny-quads")
    if not torch.equal(quads.template_vertices.float(), body.model.template_vertices.float()):
        raise RuntimeError("Anny's quad mesh no longer matches its triangle mesh")
    m = body.model
    return dict(verts=V + up[:3, 3], quads=quads.faces.numpy(), uv=quads.texture_coordinates.numpy(),
                uv_index=quads.face_texture_coordinate_indices.numpy(), heads=heads + up[:3, 3],
                tails=bone_tails(body, heads, V) + up[:3, 3], parents=np.array(m.bone_parents), names=np.array(m.bone_labels),
                weights=m.vertex_bone_weights.numpy(), weight_bones=m.vertex_bone_indices.numpy(),
                pose_names=np.array(list(poses)), poses=np.stack(list(poses.values())), pose_verts=np.stack(list(verts.values())))


def export_rig(out: Path, log=print) -> Path:
    """Write ``body_rigged.blend`` into a reconstruction folder. Needs Blender."""
    out = Path(out).resolve()
    target = out / "body_rigged.blend"
    with tempfile.TemporaryDirectory() as d:
        np.savez(Path(d) / "rig.npz", **rig_data(out, Body()))
        r = subprocess.run(["blender", "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                            str(Path(__file__).with_name("rig_blender.py")), "--", str(Path(d) / "rig.npz"), str(target)],
                           capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"Blender could not write the rig:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    for line in r.stdout.splitlines():
        if line.startswith("rig:"):
            log(line)
    log(f"wrote {target}")
    return target
