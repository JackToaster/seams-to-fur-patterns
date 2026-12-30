"""Differentiable Anny body with the parameterisation the fitter optimises.

Shape  = phenotype (11, in [0, 1]) + body local changes (in [-1, 1])
         + per-vertex normal offsets (metres) for detail the shape space misses.
Pose   = per-frame root rigid transform + per-bone axis-angle rotations for the
         major bones. Anny's "local-ref" parameterisation rotates each bone about
         world-aligned axes at its head, so the zero vector is the rest A-pose.

Anny's frame: metres, Z up, subject faces -Y, origin at the pelvis.
"""

from __future__ import annotations

import functools

import numpy as np
import roma
import torch

# Local changes that affect garment-relevant body shape. Face, ear, eye, nose,
# mouth and finger details are left at their defaults.
_SHAPE_PREFIXES = (
    "l-lowerarm", "r-lowerarm", "l-upperarm", "r-upperarm", "measure-",
    "breast-", "buttocks-", "hip-", "l-upperleg", "r-upperleg", "l-lowerleg",
    "r-lowerleg", "upperlegs-", "lowerlegs-", "l-leg-", "r-leg-", "neck-",
    "stomach-", "torso-", "pelvis-", "head-scale", "head-fat", "head-back",
    "l-foot-scale", "r-foot-scale", "l-hand-scale", "r-hand-scale",
)

# Face shape, fitted only when there are close-ups of the head. Sideways shifts of
# single features, expressions and skin details are left out.
_FACE_PREFIXES = ("l-cheek", "r-cheek", "chin-", "l-ear", "r-ear", "eyebrows-", "l-eye-trans", "r-eye-trans",
                  "l-eye-scale", "r-eye-scale", "l-eye-push", "r-eye-push", "forehead-", "head-angle", "head-trans-forward",
                  "head-trans-up", "mouth-scale", "mouth-trans", "nose-")
_FACE_EXCLUDE = ("mouth-trans-out", "nose-trans-out", "nose-septumangle-incr", "nose-nostrils-angle-up", "chin-cleft-incr",
                 "l-ear-shape-triangle", "r-ear-shape-triangle", "nose-compression-uncompress")

# Bones whose rotation the fitter estimates (fingers and toes stay at rest).
POSE_BONES = (
    "pelvis.L", "upperleg01.L", "upperleg02.L", "lowerleg01.L", "lowerleg02.L", "foot.L",
    "pelvis.R", "upperleg01.R", "upperleg02.R", "lowerleg01.R", "lowerleg02.R", "foot.R",
    "spine05", "spine04", "spine03", "spine02", "spine01",
    "clavicle.L", "shoulder01.L", "upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L",
    "clavicle.R", "shoulder01.R", "upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R",
    "neck01", "neck02", "neck03", "head",
)


@functools.cache
def load_anny():
    import anny

    model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class Body:
    def __init__(self):
        self.model = load_anny()
        m = self.model
        self.faces = m.faces.long()
        self.faces_np = self.faces.numpy()
        self.n_verts = m.template_vertices.shape[0]
        self.phenotype_labels = list(m.phenotype_labels)
        self.local_labels = [l for l in m.local_change_labels if l.startswith(_SHAPE_PREFIXES)]
        self._local_index = torch.tensor([m.local_change_labels.index(l) for l in self.local_labels])
        self.face_labels = [l for l in m.local_change_labels if l.startswith(_FACE_PREFIXES) and l not in _FACE_EXCLUDE]
        self._face_index = torch.tensor([m.local_change_labels.index(l) for l in self.face_labels])
        # (left, right) positions within face_labels, to keep faces near symmetric
        self.face_pairs = torch.tensor([(i, self.face_labels.index("r" + l[1:])) for i, l in enumerate(self.face_labels)
                                        if l.startswith("l-")])
        self._mark_verts = None
        self._foot_verts = None
        self.n_local_all = len(m.local_change_labels)
        self.bone_labels = list(m.bone_labels)
        self.pose_bone_index = torch.tensor([self.bone_labels.index(b) for b in POSE_BONES])
        self._edges = None

    # ---- shape -------------------------------------------------------------
    def mark_verts(self) -> dict:
        """Vertices whose mean is each facial landmark (see landmarks.py)."""
        if self._mark_verts is None:
            m = self.model
            zero = torch.zeros(len(self.local_labels))
            ph = torch.full((len(self.phenotype_labels),), 0.5)
            with torch.no_grad():
                base = self.rest(ph, zero)["rest_vertices"][0]
                dom = m.vertex_bone_indices[torch.arange(self.n_verts), m.vertex_bone_weights.argmax(1)]
                name = [self.bone_labels[i] for i in dom.tolist()]
                fwd = -base[:, 1]  # the rest model faces -y
                out = {}
                for s in "LR":
                    e = torch.tensor([n == f"eye.{s}" for n in name])
                    out[f"eye.{s}"] = torch.nonzero(e & (fwd > fwd[e].max() - 0.003))[:, 0]
                    face = torch.zeros(len(self.face_labels))
                    face[self.face_labels.index(f"{s.lower()}-ear-scale-incr")] = 1
                    d = (self.rest(ph, zero, face)["rest_vertices"][0] - base).norm(dim=1)
                    out[f"ear.{s}"] = torch.nonzero(d > 0.2 * d.max())[:, 0]
                head = torch.tensor([n == "head" for n in name])
                out["nose"] = torch.nonzero(head & (fwd > fwd[head].max() - 0.002))[:, 0]
            self._mark_verts = out
        return self._mark_verts

    def foot_verts(self) -> list[torch.Tensor]:
        """Vertices of the left and the right foot, toes included."""
        if self._foot_verts is None:
            m = self.model
            dom = m.vertex_bone_indices[torch.arange(self.n_verts), m.vertex_bone_weights.argmax(1)].tolist()
            name = [self.bone_labels[i] for i in dom]
            self._foot_verts = [torch.tensor([i for i, l in enumerate(name) if l.endswith("." + s) and l.startswith(("foot", "toe"))])
                                for s in "LR"]
        return self._foot_verts

    def foot_lengths(self, verts: torch.Tensor) -> torch.Tensor:
        """Heel to longest toe of the left and right foot, in the unit of verts (V,3)."""
        a = torch.arange(0, np.pi, np.radians(1), dtype=verts.dtype)
        p = [verts[f, :2] @ torch.stack([a.cos(), a.sin()]) for f in self.foot_verts()]
        return torch.stack([(q.amax(0) - q.amin(0)).max() for q in p])

    def stretch_feet(self, rest_out: dict, verts: torch.Tensor, amount: torch.Tensor) -> tuple[dict, torch.Tensor]:
        """Lengthen the left and right foot in front of the ankle by about ``amount``
        (0.1 = 10%), toes and their bones included. Anny's own foot sizes also move the
        heel back and thicken the ankle."""
        m = self.model
        heads = rest_out["rest_bone_heads"][0]
        shift_v, shift_b = torch.zeros_like(verts), torch.zeros_like(heads)
        for s, t in zip("LR", amount):
            part = torch.tensor([float(l.endswith("." + s) and l.startswith(("foot", "toe"))) for l in self.bone_labels])
            toe = torch.tensor([l.startswith("toe") and l.endswith("-1." + s) for l in self.bone_labels])
            ankle = heads[self.bone_labels.index(f"foot.{s}")].detach()
            axis = (heads[toe].mean(0).detach() - ankle) * torch.tensor([1.0, 1.0, 0.0])
            axis = axis / axis.norm()

            def shift(x, w):
                a = torch.relu((x - ankle) @ axis)
                return (t * w * a * a / (a + 0.02))[:, None] * axis  # starts smoothly

            shift_v = shift_v + shift(verts, (m.vertex_bone_weights * part[m.vertex_bone_indices]).sum(1))
            shift_b = shift_b + shift(heads, part)
        poses = rest_out["rest_bone_poses"].clone()
        poses[0, :, :3, 3] = poses[0, :, :3, 3] + shift_b
        return {**rest_out, "rest_bone_heads": (heads + shift_b)[None], "rest_bone_poses": poses}, verts + shift_v

    def rest(self, phenotype: torch.Tensor, local: torch.Tensor, face: torch.Tensor | None = None) -> dict:
        """Rest-pose model (no offsets). phenotype: (11,) local: (n_local,) face: (n_face,)."""
        m = self.model
        local_all = torch.zeros(1, self.n_local_all, dtype=phenotype.dtype)
        local_all = local_all.index_put((torch.zeros_like(self._local_index), self._local_index), local)
        if face is not None:
            local_all = local_all.index_put((torch.zeros_like(self._face_index), self._face_index), face)
        facial = torch.zeros(1, len(m.facial_action_labels))
        coeffs = m._get_phenotype_blendshape_coefficients(phenotype[None], local_all, facial)
        return m.get_rest_model(coeffs)

    def vertex_normals(self, verts: torch.Tensor) -> torch.Tensor:
        """Area-weighted vertex normals. verts: (..., V, 3)."""
        f = self.faces
        v0, v1, v2 = verts[..., f[:, 0], :], verts[..., f[:, 1], :], verts[..., f[:, 2], :]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        vn = torch.zeros_like(verts)
        for k in range(3):
            vn = vn.index_add(-2, f[:, k], fn)
        return torch.nn.functional.normalize(vn, dim=-1)

    # ---- pose --------------------------------------------------------------
    def pose_matrices(self, root_rotvec: torch.Tensor, root_t: torch.Tensor, bone_rotvec: torch.Tensor) -> torch.Tensor:
        """(B,3), (B,3), (B,len(POSE_BONES),3) -> (B, bone_count, 4, 4)."""
        B = root_rotvec.shape[0]
        P = torch.eye(4, dtype=root_rotvec.dtype).repeat(B, self.model.bone_count, 1, 1)
        P[:, 0, :3, :3] = roma.rotvec_to_rotmat(root_rotvec)
        P[:, 0, :3, 3] = root_t
        P[:, self.pose_bone_index, :3, :3] = roma.rotvec_to_rotmat(bone_rotvec)
        return P

    def posed(self, rest_out: dict, rest_vertices: torch.Tensor, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Skin ``rest_vertices`` (V,3) with pose matrices (B,J,4,4).
        Returns vertices (B,V,3) and bone poses (B,J,4,4)."""
        m = self.model
        transforms, bone_poses = m.get_bone_transforms(pose, rest_out["rest_bone_poses"])
        verts = m.get_skinned_vertices(rest_vertices[None].expand(pose.shape[0], -1, -1), transforms)
        return verts, bone_poses

    def t_pose(self, rest_out: dict, rest_vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The shape with both arms straight out sideways, palms down; the rest stays in
        the A-pose. Returns vertices (V,3) and bone poses (J,4,4)."""
        zero = torch.zeros(1, 3)
        with torch.no_grad():
            v, bp = self.posed(rest_out, rest_vertices, self.pose_matrices(zero, zero, self.t_pose_bones(rest_out)[None]))
        return v[0], bp[0]

    def t_pose_bones(self, rest_out: dict) -> torch.Tensor:
        """Rotation vectors (len(POSE_BONES), 3) of the T-pose."""
        # the joints share the lift, mostly the upper arm: raising that alone creases the shoulder
        stiff = dict(clavicle=1.0, shoulder01=0.3, upperarm01=0.05, lowerarm01=0.05, wrist=0.05)
        bones = [f"{b}.{s}" for s in "LR" for b in stiff]
        at = [POSE_BONES.index(b) for b in bones]
        cost = torch.tensor([stiff[b[:-2]] for b in bones])[:, None]
        head = lambda bp, n: bp[0, self.bone_labels.index(n), :3, 3]
        rot = torch.zeros(len(bones), 3, requires_grad=True)
        zero = torch.zeros(1, 3)

        full = lambda: torch.zeros(len(POSE_BONES), 3).index_put((torch.tensor(at),), rot)

        opt = torch.optim.LBFGS([rot], max_iter=200, line_search_fn="strong_wolfe", tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            _, bp = self.model.get_bone_transforms(self.pose_matrices(zero, zero, full()[None]), rest_out["rest_bone_poses"])
            loss = 1e-4 * (cost * rot ** 2).sum()
            for s, x in (("L", 1.0), ("R", -1.0)):
                chain = [head(bp, f"{b}.{s}") for b in ("upperarm01", "lowerarm01", "wrist", "finger3-1")]
                for a, b in zip(chain[:-1], chain[1:]):
                    d = torch.nn.functional.normalize(b - a, dim=0)
                    loss = loss + ((d - torch.tensor([x, 0.0, 0.0])) ** 2).sum()
                across = torch.nn.functional.normalize(head(bp, f"finger5-1.{s}") - head(bp, f"finger2-1.{s}"), dim=0)
                loss = loss + 0.3 * (across[2] ** 2 + torch.relu(-across[1]) ** 2)  # index finger in front
            loss.backward()
            return loss

        opt.step(closure)
        return full().detach()

    # ---- mesh helpers ------------------------------------------------------
    @property
    def edges(self) -> torch.Tensor:
        if self._edges is None:
            f = self.faces_np
            e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            e = np.unique(np.sort(e, axis=1), axis=0)
            self._edges = torch.from_numpy(e).long()
        return self._edges

    def laplacian(self, x: torch.Tensor) -> torch.Tensor:
        """Uniform graph Laplacian of a per-vertex field x: (V, C) -> (V, C)."""
        e = self.edges
        V = x.shape[0]
        deg = torch.zeros(V, dtype=x.dtype).index_add(0, e[:, 0], torch.ones(len(e))).index_add(0, e[:, 1], torch.ones(len(e)))
        acc = torch.zeros_like(x).index_add(0, e[:, 0], x[e[:, 1]]).index_add(0, e[:, 1], x[e[:, 0]])
        return x - acc / deg.clamp(min=1)[:, None]
