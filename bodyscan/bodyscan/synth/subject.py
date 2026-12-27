"""Synthetic ground truth: a random person, how they wiggle, and how the
operator walks the camera around them.

The subject is deliberately *not* exactly representable by the fitter: on top
of random Anny phenotype/local-change parameters it gets smooth off-model
bumps along the surface normal, so the per-vertex offset layer has real work
to do. The per-frame pose adds sway, arm drift, head turns and breathing.

Output (``subject.npz``): faces, canonical (rest-pose) vertices, per-frame
world vertices, per-frame camera-to-world poses (OpenCV convention),
intrinsics and timestamps; plus ``measurements.json`` of the canonical mesh.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..body import POSE_BONES, Body
from ..measure import measure


def _smooth_noise(rng, t, n_terms=3, f_lo=0.08, f_hi=0.4):
    """Sum of random sinusoids: a smooth, zero-mean, roughly unit-amplitude signal."""
    out = np.zeros_like(t)
    for _ in range(n_terms):
        f = rng.uniform(f_lo, f_hi)
        out += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return out / np.sqrt(n_terms / 2)


def random_shape(body: Body, rng) -> tuple[torch.Tensor, torch.Tensor]:
    ph = {
        "gender": rng.uniform(0, 1),
        "age": rng.uniform(0.45, 0.75),
        "muscle": rng.uniform(0.3, 0.7),
        "weight": rng.uniform(0.3, 0.75),
        "height": rng.uniform(0.3, 0.8),
        "proportions": rng.uniform(0.3, 0.7),
        "cupsize": rng.uniform(0.3, 0.7),
        "firmness": rng.uniform(0.3, 0.7),
    }
    eth = rng.dirichlet([1, 1, 1])
    ph.update(african=eth[0], asian=eth[1], caucasian=eth[2])
    phen = torch.tensor([ph[k] for k in body.phenotype_labels], dtype=torch.float32)
    local = torch.tensor(np.clip(rng.normal(0, 0.25, len(body.local_labels)), -1, 1), dtype=torch.float32)
    return phen, local


def off_model_bumps(body: Body, rest_v: np.ndarray, normals: np.ndarray, rng, n=8) -> np.ndarray:
    """Smooth Gaussian bumps (±~8 mm) on the torso and thighs."""
    z = rest_v[:, 2]
    region = np.where((z > -0.35) & (z < 0.45) & (np.abs(rest_v[:, 0]) < 0.22))[0]
    disp = np.zeros(len(rest_v))
    for c in rng.choice(region, n, replace=False):
        r = rng.uniform(0.06, 0.12)
        amp = rng.normal(0, 0.008)
        d2 = np.sum((rest_v - rest_v[c]) ** 2, 1)
        disp += amp * np.exp(-d2 / (2 * r * r))
    return rest_v + disp[:, None] * normals


def wiggle_poses(body: Body, t: np.ndarray, rng, scale: float = 1.0):
    """Per-frame root rotvec/translation offsets and bone rotvecs."""
    T = len(t)
    nb = len(POSE_BONES)
    bones = np.zeros((T, nb, 3))
    deg = np.pi / 180

    def add(name, axis, amp_deg):
        bones[:, POSE_BONES.index(name), axis] += scale * amp_deg * deg * _smooth_noise(rng, t)

    for s in "LR":
        for ax in range(3):
            add(f"upperarm01.{s}", ax, 4.0)
            add(f"lowerarm01.{s}", ax, 3.0)
            add(f"wrist.{s}", ax, 6.0)
        add(f"upperleg01.{s}", 0, 1.0)
        add(f"lowerleg01.{s}", 0, 1.0)
    for sp in ("spine04", "spine02"):
        for ax in range(3):
            add(sp, ax, 1.5)
    for ax in range(3):
        add("neck02", ax, 3.0)
        add("head", ax, 5.0)
    root_rot = np.stack([scale * a * deg * _smooth_noise(rng, t) for a in (1.0, 1.0, 2.5)], 1)
    root_t = np.stack([scale * a * _smooth_noise(rng, t) for a in (0.012, 0.012, 0.003)], 1)
    return root_rot, root_t, bones


def look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0, 0, 1.0])) -> np.ndarray:
    """Camera-to-world (OpenCV: z forward, y down)."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, :3] = np.c_[x, y, z]
    M[:3, 3] = eye
    return M


def orbit_trajectory(t: np.ndarray, rng, radius=1.0, laps=((1.45, 1.15), (0.65, 0.5)), jitter=1.0):
    """Two laps around the subject (z axis), the first high looking down, the
    second low looking up, starting in front of the subject (-Y side), with
    hand-held shake. Returns (T,4,4) camera-to-world."""
    T = len(t)
    s = (t - t[0]) / (t[-1] - t[0])  # 0..1
    n = len(laps)
    ang = -np.pi / 2 + 2 * np.pi * n * s
    seg = np.minimum((s * n).astype(int), n - 1)
    # blend heights smoothly between laps over 15% of a lap
    frac = s * n - seg
    hs = np.array([l[0] for l in laps])
    ts = np.array([l[1] for l in laps])
    blend = np.clip((frac - 0.85) / 0.15, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    nxt = np.minimum(seg + 1, n - 1)
    h = hs[seg] * (1 - blend) + hs[nxt] * blend
    tz = ts[seg] * (1 - blend) + ts[nxt] * blend
    shake = np.stack([jitter * 0.01 * _smooth_noise(rng, t, 4, 0.3, 1.5) for _ in range(3)], 1)
    aim = np.stack([jitter * 0.02 * _smooth_noise(rng, t, 4, 0.2, 1.0) for _ in range(3)], 1)
    poses = np.zeros((T, 4, 4))
    for i in range(T):
        eye = np.array([radius * np.cos(ang[i]), radius * np.sin(ang[i]), h[i]]) + shake[i]
        poses[i] = look_at(eye, np.array([0, 0, tz[i]]) + aim[i])
    return poses


def gt_stance(body: Body, subj) -> tuple[np.ndarray, np.ndarray]:
    """The ground-truth body in its zero-wiggle stance (what the generator
    poses before adding motion), with its bone heads. Anny's identity pose is
    not exactly its rest mesh, so this - not ``canon`` - is the reference that
    fitted stance meshes are compared against."""
    phen = torch.tensor(subj["phenotype"], dtype=torch.float32)
    local = torch.tensor(subj["local"], dtype=torch.float32)
    with torch.no_grad():
        rest = body.rest(phen, local)
        z = torch.zeros(1, 3)
        P = body.pose_matrices(z, z, torch.zeros(1, len(POSE_BONES), 3))
        v, bp = body.posed(rest, torch.tensor(subj["canon"], dtype=torch.float32), P)
    return v[0].numpy().astype(np.float64), bp[0, :, :3, 3].numpy()


def make_subject(out: Path, seed: int = 0, duration: float = 40.0, fps: float = 10.0,
                 width=640, height=400, fx=343.0, wiggle: float = 1.0, breathing: float = 1.0,
                 bumps: bool = True) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    body = Body()

    phen, local = random_shape(body, rng)
    rest = body.rest(phen, local)
    rest_v = rest["rest_vertices"][0]
    normals = body.vertex_normals(rest_v).numpy()
    canon = rest_v.numpy().astype(np.float64)
    if bumps:
        canon = off_model_bumps(body, canon, normals, rng)
    heads = rest["rest_bone_heads"][0].numpy()
    gt = measure(canon, body, heads)

    t = np.arange(0, duration, 1.0 / fps)
    T = len(t)
    root_rot, root_t, bones = wiggle_poses(body, t, rng, wiggle)
    # feet on the floor (z=0). Measured on the posed stance: Anny's identity
    # pose puts the root at the origin, so the rest mesh's height is wrong here.
    stance, _ = gt_stance(body, dict(phenotype=phen.numpy(), local=local.numpy(), canon=canon))
    root_t = root_t + np.array([0, 0, -stance[:, 2].min()])

    # breathing: chest-girth local change oscillating at ~0.25 Hz
    bust_i = body.local_labels.index("measure-bust-circ-incr")
    breath = breathing * 0.15 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6.28))

    posed = np.zeros((T, len(canon), 3), np.float32)
    canon_t = torch.tensor(canon, dtype=torch.float32)
    base_rest_v = rest_v.clone()
    with torch.no_grad():
        for i in range(T):
            lc = local.clone()
            lc[bust_i] += float(breath[i])
            r_i = body.rest(phen, lc)
            v_i = canon_t + (r_i["rest_vertices"][0] - base_rest_v)
            P = body.pose_matrices(torch.tensor(root_rot[i:i + 1], dtype=torch.float32),
                                   torch.tensor(root_t[i:i + 1], dtype=torch.float32),
                                   torch.tensor(bones[i:i + 1], dtype=torch.float32))
            v, _ = body.posed(rest, v_i, P)
            posed[i] = v[0].numpy()

    cams = orbit_trajectory(t, rng)
    intr = dict(width=width, height=height, fx=fx, fy=fx, cx=(width - 1) / 2, cy=(height - 1) / 2)
    np.savez_compressed(out / "subject.npz", faces=body.faces_np.astype(np.int32), canon=canon.astype(np.float32),
                        posed=posed, cams=cams, t=t, heads=heads, phenotype=phen.numpy(), local=local.numpy())
    info = dict(seed=seed, intrinsics=intr, fps=fps, duration=duration, wiggle=wiggle, breathing=breathing,
                phenotype=dict(zip(body.phenotype_labels, map(float, phen))), measurements=gt)
    (out / "measurements.json").write_text(json.dumps(info, indent=1))
    return info
