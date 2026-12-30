"""Fit Anny to multi-frame body point clouds of a subject who doesn't hold still.

Unknowns:
  shared   phenotype, body local changes, per-vertex normal offsets,
           a base pose (root + major bones)
  per frame  small root and bone rotation deltas (the wiggle)

Loss (robust, Geman-McClure):
  data->model  point-to-plane from each observed point to its closest point
               on that frame's posed mesh (ICP-style correspondences,
               refreshed every few iterations)
  model->data  visible model vertices to the nearest observed point, so the
               surface can't balloon where data is sparse
  priors     Laplacian smoothness of offsets, small local changes, small and
             temporally smooth per-frame deltas

Stages go from coarse (rigid + phenotype) to fine (offsets), shrinking the
robust scale as the fit tightens.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
import open3d as o3d
import open3d.core as o3c
import roma
import torch
from scipy.spatial import cKDTree

from .body import POSE_BONES, Body
from .points import FramePoints

_NO_OFFSET_PREFIXES = ("finger", "thumb", "index", "middle", "ring", "pinky", "metacarpal", "wrist",
                       "toe", "eye", "jaw", "tongue")


def _gm(r: torch.Tensor, s: float) -> torch.Tensor:
    r2 = r * r
    return s * s * r2 / (r2 + s * s)


@dataclass
class FitConfig:
    keyframes: int = 60
    yaw_hypotheses: int = 8
    iters: tuple[int, int, int, int] = (120, 200, 250, 300)
    corr_every: int = 10
    sigma: tuple[float, float, float, float] = (0.03, 0.02, 0.012, 0.006)
    max_corr: tuple[float, float, float, float] = (0.15, 0.10, 0.05, 0.025)
    w_m2d: float = 0.5
    w_lap: float = 200.0
    w_off: float = 1.0
    w_local: float = 1e-6
    w_marks: float = 0.3  # eyes, nose and ears found in close-up images
    w_face: float = 5e-7
    w_face_sym: float = 5e-6
    w_dpose: float = 1e-5
    w_dpose_smooth: float = 1e-5
    w_base_pose: float = 1e-7
    w_dmean: float = 1e-3
    w_view_depth: float = 0.0  # >0 suppresses per-frame motion along the ray (helps statues, hurts real sway)
    w_floor: float = 1.0  # soles flat on the floor plane z=0 (world frame from gravity_align)
    foot_length: tuple[float, float] | None = None  # metres, left and right, heel to longest toe
    w_foot: float = 1.0
    w_outline: float = 0.5  # body outline in the image, for frames that have one
    max_points_per_frame: int = 2500
    per_frame_pose: bool = True
    per_frame_root: bool = True
    root_lateral_only: bool = True  # per-frame root shift only across the image, never along the ray
    per_frame_torso: bool = False  # spine/pelvis/clavicle per-frame rotations


class Fitter:
    def __init__(self, body: Body, frames: list[FramePoints], cfg: FitConfig | None = None, log=print, seed=0,
                 stop_yaw=None):
        """``stop_yaw`` (radians, one per frame) switches to "stops" mode: a fixed
        camera and a subject who turned on their own feet between frames. Each
        frame then has its own free yaw (starting there) and floor position, and
        bones are posed per frame from stage B on, without temporal smoothing."""
        self.body, self.cfg, self.log = body, cfg or FitConfig(), log
        rng = np.random.default_rng(seed)
        self.frames = []
        for f in frames:
            if len(f.pts) > self.cfg.max_points_per_frame:
                sel = rng.choice(len(f.pts), self.cfg.max_points_per_frame, replace=False)
                f = replace(f, pts=f.pts[sel], nrm=f.nrm[sel])
            self.frames.append(f)
        K = len(self.frames)
        nb = len(POSE_BONES)
        z = lambda *s: torch.zeros(*s, requires_grad=True)
        self.phen_logit = z(len(body.phenotype_labels))
        self.local_raw = z(len(body.local_labels))
        self.face_raw = z(len(body.face_labels))  # stays zero without close-ups
        self.offsets = z(body.n_verts)
        self.foot_stretch = z(2)  # left, right: see Body.stretch_feet
        self._unstretched = None
        self.root_rot = z(3)
        self.root_t = z(3)
        self.bones = z(nb, 3)
        self.d_root_rot = z(K, 3)
        self.d_root_t = z(K, 3)
        self.d_bones = z(K, nb, 3)
        self.stops = stop_yaw is not None
        self.stop_yaw0 = torch.tensor(np.zeros(K) if stop_yaw is None else np.asarray(stop_yaw), dtype=torch.float32)
        self.d_stop_yaw = z(K)
        self.stop_t = z(K, 3)
        self.P = [torch.from_numpy(f.pts) for f in self.frames]
        self.N = [torch.from_numpy(f.nrm) for f in self.frames]
        self.cam_c = [f.cam[:3, 3] for f in self.frames]
        self.view_dir = torch.tensor(np.stack([f.cam[:3, 2] for f in self.frames]), dtype=torch.float32)
        idx = body.model.vertex_bone_indices.numpy()
        w = body.model.vertex_bone_weights.numpy()
        dom = np.array(body.bone_labels)[idx[np.arange(len(idx)), w.argmax(1)]]
        self.offset_mask = torch.tensor([not l.startswith(_NO_OFFSET_PREFIXES) for l in dom], dtype=torch.float32)
        self.head_mask = torch.tensor([l.startswith(("neck", "head", "jaw", "eye", "tongue")) for l in dom])
        self.lap_weight = torch.ones(body.n_verts)
        self.mark_sigma = 0.01
        self.floor_frames = torch.ones(K, dtype=torch.bool)
        self.fit_feet = False  # flat soles and a measured length, once the feet point the right way
        self.faces = body.faces
        self.corr = None
        # the two faces on each side of every edge, for finding the outline
        fa = body.faces_np
        he = np.sort(np.concatenate([fa[:, [0, 1]], fa[:, [1, 2]], fa[:, [2, 0]]]), 1)
        order = np.lexsort((he[:, 1], he[:, 0]))
        he, hf = he[order], np.tile(np.arange(len(fa)), 3)[order]
        same = np.nonzero((he[1:] == he[:-1]).all(1))[0]
        self._edge_v, self._edge_f = he[same], np.stack([hf[same], hf[same + 1]], 1)
        self._outline_tree = [None if f.outline is None or len(f.outline) < 50 else cKDTree(f.outline) for f in self.frames]
        # sole vertices: foot/toe vertices within 1.5 cm of each foot's lowest point
        tv = body.model.template_vertices.numpy()
        self.soles = []
        for foot in body.foot_verts():
            z_ = tv[foot, 2]
            self.soles.append(foot[z_ < z_.min() + 0.015])
        torso = ("spine", "pelvis", "clavicle", "shoulder")
        self.d_mask = torch.tensor([[0.0 if (not self.cfg.per_frame_torso and b.startswith(torso)) else 1.0]
                                    for b in POSE_BONES])

    # ------------------------------------------------------------- model
    def shape(self):
        phen = torch.sigmoid(self.phen_logit)
        local = torch.tanh(self.local_raw)
        rest = self.body.rest(phen, local, torch.tanh(self.face_raw))
        rv = rest["rest_vertices"][0]
        n = self.body.vertex_normals(rv).detach()
        rv = rv + (self.offsets * self.offset_mask)[:, None] * n
        self._unstretched = ({k: rest[k].detach() for k in ("rest_bone_heads", "rest_bone_poses")}, rv.detach())
        return self.body.stretch_feet(rest, rv, self.foot_stretch)

    def foot_lengths(self) -> torch.Tensor:
        """Heel to longest toe (metres), left and right. Differentiable in the foot
        stretch only: a measured foot must not change anything else about the body."""
        if self._unstretched is None:
            self.shape()
        return self.body.foot_lengths(self.body.stretch_feet(*self._unstretched, self.foot_stretch)[1])

    def _start_foot_length(self):
        """Give the feet their measured length at once, so that toes can be matched."""
        for _ in range(8):
            with torch.no_grad():
                self.shape()
            n = self.foot_lengths()
            g = torch.autograd.grad(n.sum(), self.foot_stretch)[0]
            with torch.no_grad():
                self.foot_stretch += (torch.tensor(self.cfg.foot_length) - n) / g.clamp(min=0.05)

    def posed(self, frames=None, return_bones=False, with_root=True, shape=None):
        rest, rv = shape if shape is not None else self.shape()
        sel = slice(None) if frames is None else frames
        dR = roma.rotvec_to_rotmat(self.d_root_rot[sel])
        R = dR @ roma.rotvec_to_rotmat(self.root_rot)[None]
        if self.stops:
            yaw = (self.stop_yaw0 + self.d_stop_yaw)[sel]
            R = roma.rotvec_to_rotmat(torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), yaw], -1)) @ R
        if with_root:
            dt = self.stop_t[sel] if self.stops else self.d_root_t[sel]
            if self.cfg.root_lateral_only and not self.stops:
                v = self.view_dir[sel]
                dt = dt - (dt * v).sum(-1, keepdim=True) * v
            rr, rt = roma.rotmat_to_rotvec(R), self.root_t[None] + dt
        else:
            rr = rt = torch.zeros(self.d_bones[sel].shape[0], 3)
        P = self.body.pose_matrices(rr, rt, self.bones[None] + self.d_bones[sel] * self.d_mask)
        v, bp = self.body.posed(rest, rv, P)
        return (v, bp) if return_bones else v

    # ------------------------------------------------------------- correspondences
    def update_correspondences(self, max_d: float, frames=None):
        with torch.no_grad():
            ids = list(range(len(self.frames))) if frames is None else frames
            V = self.posed(ids).numpy()
        F = self.body.faces_np.astype(np.uint32)
        corr = {}
        for j, k in enumerate(ids):
            v = V[j].astype(np.float32)
            mesh = o3d.t.geometry.TriangleMesh()
            mesh.vertex.positions = o3c.Tensor(v)
            mesh.triangle.indices = o3c.Tensor(F)
            sc = o3d.t.geometry.RaycastingScene()
            sc.add_triangles(mesh)
            p = self.frames[k].pts
            ans = sc.compute_closest_points(o3c.Tensor(p))
            tri = ans["primitive_ids"].numpy().astype(np.int64)
            uv = ans["primitive_uvs"].numpy()
            cp = ans["points"].numpy()
            fv = v[F[tri]]
            fn = np.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            dist = np.linalg.norm(cp - p, axis=1)
            ok = (dist < max_d) & (np.sum(fn * self.frames[k].nrm, 1) > 0.3)
            bary = np.c_[1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]]
            # model -> data: vertices visible from this frame's camera
            c = self.cam_c[k].astype(np.float32)
            d = v - c
            rng_ = np.linalg.norm(d, axis=1)
            rays = np.c_[np.repeat(c[None], len(v), 0), d / rng_[:, None]].astype(np.float32)
            hit = sc.cast_rays(o3c.Tensor(rays))["t_hit"].numpy()
            vn = self.body.vertex_normals(torch.from_numpy(v)).numpy()
            vis = (hit > rng_ - 0.004) & (np.sum(vn * -d, 1) > 0.25 * rng_)
            vis_ids = np.nonzero(vis)[0]
            tree = cKDTree(p)
            dd, nn = tree.query(v[vis_ids], distance_upper_bound=max_d)
            okm = np.isfinite(dd)
            corr[k] = dict(tri=torch.from_numpy(tri[ok]), bary=torch.from_numpy(bary[ok]).float(),
                           pidx=torch.from_numpy(np.nonzero(ok)[0]),
                           mv=torch.from_numpy(vis_ids[okm]), mp=torch.from_numpy(nn[okm]))
            if self._outline_tree[k] is not None and self.cfg.w_outline:
                corr[k].update(self._outline_corr(k, v, sc, max_d))
        self.corr = corr

    def _outline_corr(self, k: int, v: np.ndarray, sc, max_d: float) -> dict:
        """Match the model's outline to the observed one. Outline points are the
        middles of edges between a face turned to the camera and one turned away,
        kept where a ray passing just outside them misses the whole body."""
        fr, F = self.frames[k], self.body.faces_np
        c, R, K = fr.cam[:3, 3], fr.cam[:3, :3], fr.intr
        fv = v[F].astype(np.float64)
        fn = np.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0])
        front = np.sum(fn * (c - fv[:, 0]), 1) > 0
        e = self._edge_v[front[self._edge_f[:, 0]] != front[self._edge_f[:, 1]]]
        x = v[e].mean(1).astype(np.float64)
        n = self.body.vertex_normals(torch.from_numpy(v)).numpy()[e].sum(1)
        d = x - c
        n = n - np.sum(n * d, 1, keepdims=True) / np.sum(d * d, 1, keepdims=True) * d
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        ray = np.c_[np.repeat(c[None], len(x), 0), x + 0.004 * n - c].astype(np.float32)
        out = ~np.isfinite(sc.cast_rays(o3c.Tensor(ray))["t_hit"].numpy())
        if not fr.head:  # (a close-up's heights are relative to the camera)
            out &= x[:, 2] > 0.10  # feet: shadows, floor
        e, x, n = e[out], x[out], n[out]
        p = (x - c) @ R
        uv = p[:, :2] / p[:, 2:] * [K.fx, K.fy] + [K.cx, K.cy]
        n2 = (n @ R)[:, :2]
        n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12
        px = min(max_d, 0.06) * K.fx / np.maximum(p[:, 2], 0.3)
        dist, j = self._outline_tree[k].query(uv, distance_upper_bound=float(px.max()) if len(px) else 1.0)
        ok = np.isfinite(dist)
        ok[ok] &= np.sum(fr.outline_n[j[ok]] * n2[ok], 1) > 0.8
        T = lambda a, t=torch.float32: torch.as_tensor(np.asarray(a), dtype=t)
        return dict(oe=T(e[ok], torch.long), oq=T(fr.outline[j[ok]]), on=T(fr.outline_n[j[ok]]))

    def _outline_residual(self, k: int, V: torch.Tensor) -> torch.Tensor:
        """Metres from the model outline to the observed one, across the edge."""
        c, fr = self.corr[k], self.frames[k]
        K, cam = fr.intr, torch.as_tensor(fr.cam, dtype=torch.float32)
        p = (V[c["oe"]].mean(1) - cam[:3, 3]) @ cam[:3, :3]
        uv = p[:, :2] / p[:, 2:] * torch.tensor([K.fx, K.fy]) + torch.tensor([K.cx, K.cy])
        return ((uv - c["oq"]) * c["on"]).sum(1) * p[:, 2].detach() / K.fx

    def _mark_residual(self, v: torch.Tensor, fr: FramePoints) -> torch.Tensor:
        """Sideways distance in metres of eyes, nose and ears from where the image has them."""
        K, cam, mv = fr.intr, torch.as_tensor(fr.cam, dtype=torch.float32), self.body.mark_verts()
        p = (torch.stack([v[mv[n]].mean(0) for n in fr.marks]) - cam[:3, 3]) @ cam[:3, :3]
        uv = p[:, :2] / p[:, 2:] * torch.tensor([K.fx, K.fy]) + torch.tensor([K.cx, K.cy])
        q = torch.as_tensor(np.stack(list(fr.marks.values())), dtype=torch.float32)
        return (uv - q).norm(dim=1) * p[:, 2].detach() / K.fx

    # ------------------------------------------------------------- loss
    def loss(self, sigma: float, frames=None, use_m2d=True):
        cfg = self.cfg
        ids = list(range(len(self.frames))) if frames is None else frames
        shp = self.shape()
        V, bp = self.posed(ids, return_bones=True, shape=shp)
        Fc = self.faces
        d2m, m2d, n_d, n_m = 0.0, 0.0, 0, 0
        rim, n_r = 0.0, 0
        for j, k in enumerate(ids):
            c = self.corr[k]
            if len(c["tri"]):
                f = Fc[c["tri"]]
                fv = V[j][f]  # (n,3,3)
                x = (c["bary"][:, :, None] * fv).sum(1)
                fn = torch.nn.functional.normalize(torch.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0], dim=1), dim=1)
                p = self.P[k][c["pidx"]]
                r_pl = ((p - x) * fn).sum(1)
                r_pt = (p - x).norm(dim=1)
                d2m = d2m + _gm(r_pl, sigma).sum() + 0.05 * _gm(r_pt, sigma).sum()
                n_d += len(p)
            if use_m2d and len(c["mv"]):
                q = self.P[k][c["mp"]]
                nq = self.N[k][c["mp"]]
                r = ((V[j][c["mv"]] - q) * nq).sum(1)
                m2d = m2d + _gm(r, sigma).sum()
                n_m += len(q)
            if use_m2d and len(c.get("oe", ())):
                rim = rim + _gm(self._outline_residual(k, V[j]), sigma).sum()
                n_r += len(c["oe"])
        loss = d2m / max(n_d, 1) + cfg.w_m2d * m2d / max(n_m, 1) + cfg.w_outline * rim / max(n_r, 1)
        marks = [(V[j], self.frames[k]) for j, k in enumerate(ids) if self.frames[k].marks]
        if marks and cfg.w_marks:
            r = torch.cat([self._mark_residual(v, f) for v, f in marks])
            loss = loss + cfg.w_marks * _gm(r, self.mark_sigma).mean()
        off = self.offsets * self.offset_mask
        lap = self.body.laplacian(off[:, None]) * self.lap_weight[:, None]
        face = torch.tanh(self.face_raw)
        reg = (cfg.w_lap * (lap ** 2).mean() + cfg.w_off * 1e-3 * (off ** 2).mean()
               + cfg.w_local * (torch.tanh(self.local_raw) ** 2).sum()
               + cfg.w_face * (face ** 2).sum()
               + cfg.w_face_sym * ((face[self.body.face_pairs[:, 0]] - face[self.body.face_pairs[:, 1]]) ** 2).sum()
               + cfg.w_base_pose * (self.bones ** 2).sum() + 1e-5 * (self.foot_stretch ** 2).sum())
        if cfg.w_view_depth and self.cfg.per_frame_pose:
            # Per-frame motion along the camera ray trades off against body size
            # (shrink + move toward the camera fits a one-sided view equally
            # well), so penalise each bone's per-frame displacement along that
            # frame's viewing direction; sideways motion is pinned by the data.
            R0 = roma.rotvec_to_rotmat(self.root_rot)[None]
            Pb = self.body.pose_matrices(roma.rotmat_to_rotvec(R0), self.root_t[None], self.bones[None])
            _, bp0 = self.body.posed(shp[0], shp[1], Pb)
            bi = torch.cat([torch.zeros(1, dtype=torch.long), self.body.pose_bone_index])
            disp = bp[:, bi, :3, 3] - bp0[:, bi, :3, 3]
            along = (disp * self.view_dir[ids][:, None, :]).sum(-1)
            reg = reg + cfg.w_view_depth * (along ** 2).mean()
        if cfg.w_floor and self.floor_frames[ids].any():
            for sole in self.soles:
                z = V[self.floor_frames[ids]][:, sole, 2]
                touch = z.min(1).values
                if self.fit_feet:
                    # The whole sole, not just its lowest point: depth can't tell a sole from
                    # the floor, so nothing else keeps toes or heels from floating.
                    h = shp[1][sole, 2].detach()
                    touch = z - (h - h.min())
                reg = reg + cfg.w_floor * ((touch ** 2).mean() + (torch.relu(-z) ** 2).mean())
        if cfg.foot_length and self.fit_feet:
            reg = reg + cfg.w_foot * ((self.foot_lengths() - torch.tensor(cfg.foot_length)) ** 2).sum()
        db = self.d_bones[ids]
        dr = torch.cat([self.d_root_rot[ids], self.d_root_t[ids] * 5], 1)
        reg = reg + cfg.w_dpose * ((db ** 2).sum() + (dr ** 2).sum()) / len(ids)
        if len(ids) > 1 and frames is None:
            # the base pose is the mean stance: per-frame deltas average to zero
            reg = reg + cfg.w_dmean * ((db.mean(0) ** 2).sum() + (dr.mean(0) ** 2).sum())
            if self.stops:
                return loss, reg
            reg = reg + cfg.w_dpose_smooth * (((db[1:] - db[:-1]) ** 2).sum() + ((dr[1:] - dr[:-1]) ** 2).sum()) / len(ids)
        return loss, reg

    # ------------------------------------------------------------- stages
    def _run(self, params, iters, sigma, max_d, frames=None, use_m2d=True, label=""):
        opt = torch.optim.Adam(params)
        # decay to 5% so the final iterations settle instead of jittering by ~lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0)
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]
        t0 = time.time()
        for it in range(iters):
            if it % self.cfg.corr_every == 0:
                self.update_correspondences(max_d, frames)
            opt.zero_grad()
            data, reg = self.loss(sigma, frames, use_m2d)
            (data + reg).backward()
            data, reg = data.detach(), reg.detach()
            opt.step()
            sched.step()
            if it % 50 == 0 or it == iters - 1:
                rms = math.sqrt(max(float(data), 0)) * 1000
                self.log(f"  {label} it {it:4d}  data {rms:6.2f} mm-ish  reg {float(reg):.3e}  ({time.time() - t0:.0f}s)")
        return float(data)

    def _per_frame_groups(self, lr_rot, lr_t):
        if not self.cfg.per_frame_pose:
            return []
        groups = [dict(params=[self.d_bones], lr=lr_rot)]
        if self.stops:
            return groups + [dict(params=[self.d_root_rot], lr=lr_rot)]
        if self.cfg.per_frame_root:
            groups += [dict(params=[self.d_root_rot], lr=lr_rot), dict(params=[self.d_root_t], lr=lr_t)]
        return groups

    def _stop_groups(self, lr_yaw, lr_t):
        return [dict(params=[self.d_stop_yaw], lr=lr_yaw), dict(params=[self.stop_t], lr=lr_t)] if self.stops else []

    def init_rigid(self, center_xy=(0.0, 0.0)):
        """Try several facing directions with a quick rigid+phenotype fit on a
        few frames; keep the best."""
        cfg = self.cfg
        sub = list(np.linspace(0, len(self.frames) - 1, min(8, len(self.frames))).astype(int))
        if self.stops:
            sub = None  # every stop needs its own yaw and position initialised
        with torch.no_grad():
            # height of the posed stance (Anny's identity pose moves the root, so
            # the rest mesh's lowest point is not where the feet end up)
            v0, _ = self.stance()
            z0 = -float(v0[:, 2].min())
        best = None
        yaws = [2 * math.pi * h / cfg.yaw_hypotheses for h in range(cfg.yaw_hypotheses)]
        if self.stops:
            # A guided scan starts facing the camera. Don't search the other way: from
            # this rough fit, front and back look nearly alike (17.8 against 18.0 mm).
            yaws = [y for y in yaws if math.cos(y) > 0.5]
        for yaw in yaws:
            with torch.no_grad():
                self.root_rot.copy_(torch.tensor([0, 0, yaw]))
                self.root_t.copy_(torch.tensor([center_xy[0], center_xy[1], z0]))
                self.phen_logit.zero_()
                self.d_stop_yaw.zero_()
                self.stop_t.zero_()
            loss = self._run([dict(params=[self.root_rot], lr=0.02), dict(params=[self.root_t], lr=0.01),
                              dict(params=[self.phen_logit], lr=0.05), *self._stop_groups(0.02, 0.01)],
                             40, cfg.sigma[0], cfg.max_corr[0], frames=sub, use_m2d=False, label=f"yaw {math.degrees(yaw):5.0f}")
            if best is None or loss < best[0]:
                best = (loss, self.root_rot.detach().clone(), self.root_t.detach().clone(), self.phen_logit.detach().clone(),
                        self.d_stop_yaw.detach().clone(), self.stop_t.detach().clone())
        _, r, t, p, sy, st = best
        with torch.no_grad():
            self.root_rot.copy_(r)
            self.root_t.copy_(t)
            self.phen_logit.copy_(p)
            self.d_stop_yaw.copy_(sy)
            self.stop_t.copy_(st)
        self.log(f"  facing chosen: yaw {math.degrees(float(r[2])):.0f} deg")

    def _stop_scene(self, v: np.ndarray):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3c.Tensor(v.astype(np.float32)), o3c.Tensor(self.body.faces_np.astype(np.uint32)))
        return sc

    def stop_residuals(self) -> list[float]:
        """Median scan-to-body distance (metres) of each frame."""
        with torch.no_grad():
            V = self.posed().numpy()
        return [float(np.median(self._stop_scene(v).compute_distance(o3c.Tensor(f.pts)).numpy()))
                for v, f in zip(V, self.frames)]

    def foot_residual(self, top: float = 0.10) -> float:
        """Median distance (metres) from scan points near the floor to the body."""
        with torch.no_grad():
            V = self.posed().numpy()
        d = [self._stop_scene(v).compute_distance(o3c.Tensor(f.pts[f.pts[:, 2] < top])).numpy()
             for v, f in zip(V, self.frames) if not f.head and (f.pts[:, 2] < top).any()]
        return float(np.median(np.concatenate(d))) if d else float("nan")

    def relocate_stops(self, yaw_offsets_deg=(-60, -40, -20, 0, 20, 40, 60), iters=12, frames=None):
        """Search each stop's yaw and floor position on its own. The joint
        gradient steps only refine: a stop that starts 20 cm or 30 degrees off
        can settle on the wrong side of the body and stay there."""
        ids = list(range(len(self.frames))) if frames is None else frames
        with torch.no_grad():
            V = dict(zip(ids, self.posed(ids).numpy().astype(np.float64)))
        rot = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        F = self.body.faces_np
        for k in ids:
            f = self.frames[k]
            dims = 3 if f.head else 2  # a close-up doesn't know its height either
            region = self.head_mask.numpy() if f.head else np.ones(self.body.n_verts, bool)
            p, n = f.pts[::3].astype(np.float64), f.nrm[::3]
            best = None
            for off in yaw_offsets_deg:
                a, R = np.radians(off), rot(np.radians(off))
                c = V[k][region].mean(0)
                v = (V[k] - c) @ R.T + c
                # line up sideways on the centre of the scan, in depth on its near side
                if f.head:
                    v[:, 2] += p[:, 2].max() - v[:, 2].max()
                    c = v[region].mean(0)
                ref = p[p[:, 2] > p[:, 2].max() - 0.25] if f.head else p
                q = v[region & ((v - c)[:, :2] @ (c - f.cam[:3, 3])[:2] < 0)]
                v[:, :2] += np.median(ref[:, :2], 0) - np.median(q[:, :2], 0)
                for it in range(iters + 1):
                    ans = self._stop_scene(v).compute_closest_points(o3c.Tensor(p.astype(np.float32)))
                    x, tri = ans["points"].numpy().astype(np.float64), ans["primitive_ids"].numpy().astype(np.int64)
                    fv = v[F[tri]]
                    fn = np.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0])
                    good = np.sum(fn * n, 1) > 0
                    d = np.linalg.norm(x - p, axis=1)
                    score = float(np.where(good, np.minimum(d, 0.1), 0.1).mean())
                    if it == iters or good.sum() < 50:
                        break
                    w = good / (1 + (d / 0.04) ** 2) ** 2
                    mx, mp = (w @ x) / w.sum(), (w @ p) / w.sum()
                    A, B = (x - mx)[:, :2], (p - mp)[:, :2]
                    da = np.arctan2(w @ (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]), w @ (A * B).sum(1))
                    v = (v - mx) @ rot(da).T + mx
                    v[:, :dims] += (mp - mx)[:dims]
                    a += da
                if best is None or score < best[0]:
                    best = (score, a, v)
            score, a, v = best
            with torch.no_grad():
                self.d_stop_yaw[k] += float(a)
                now = self.posed([k])[0].numpy()
                self.stop_t[k, :dims] += torch.tensor((v - now).mean(0)[:dims], dtype=torch.float32)
            self.log(f"  stop {k}: turned {np.degrees(a):+.0f} deg, score {1000 * score:.0f} mm")

    def aim_feet(self, offsets_deg=range(-45, 46, 9), top: float = 0.10):
        """Search the direction each foot points in at each stop. A foot that is 20
        degrees off can't get there by gradient steps: its toes match nothing."""
        ids = [k for k, f in enumerate(self.frames) if not f.head]
        heads = [self.body.bone_labels.index(f"foot.{s}") for s in "LR"]
        with torch.no_grad():
            start = self.d_bones.clone()
            V, bp = self.posed(ids, return_bones=True)
            ankles = bp[:, heads, :2, 3].numpy()
            pts = []
            for j, k in enumerate(ids):
                p = self.frames[k].pts[self.frames[k].pts[:, 2] < top]
                d = np.linalg.norm(p[:, None, :2] - ankles[j][None], axis=2)
                pts.append([p[(d.argmin(1) == s) & (d.min(1) < 0.3)] for s in (0, 1)])
            score = np.zeros((len(offsets_deg), len(ids), 2))
            bone = [POSE_BONES.index(f"foot.{s}") for s in "LR"]
            for o, deg in enumerate(offsets_deg):
                self.d_bones.copy_(start)
                self.d_bones[:, bone, 2] += math.radians(deg)
                for j, v in enumerate(self.posed(ids).numpy()):
                    sc = self._stop_scene(v)
                    for s in (0, 1):
                        if len(pts[j][s]) > 50:
                            d = sc.compute_distance(o3c.Tensor(pts[j][s])).numpy()
                            score[o, j, s] = np.minimum(d, 0.05).mean()
            best = np.array(offsets_deg)[score.argmin(0)]
            best[score.max(0) == 0] = 0  # unseen
            self.d_bones.copy_(start)
            self.d_bones[ids, bone[0], 2] += torch.tensor(np.radians(best[:, 0]), dtype=torch.float32)
            self.d_bones[ids, bone[1], 2] += torch.tensor(np.radians(best[:, 1]), dtype=torch.float32)
            mean = self.d_bones[ids][:, bone].mean(0)  # the base pose is the mean stance
            self.bones[bone] += mean
            for b, m in zip(bone, mean):
                self.d_bones[ids, b] -= m
        self.log(f"  feet turned per stop (deg): left {best[:, 0].tolist()}, right {best[:, 1].tolist()}")

    def refine_head(self, frames: list[FramePoints], stop_yaw, iters=(60, 110, 130, 60)):
        """After ``fit``: add close-ups of head and neck, and refine only the head
        and neck shape on them, then the head's pose in the body frames. Torso,
        limbs and where the body stood stay as fitted."""
        n0, n = len(self.frames), len(frames)
        extra = Fitter(self.body, frames, self.cfg, log=self.log, stop_yaw=stop_yaw)
        for a in ("frames", "P", "N", "cam_c", "_outline_tree"):
            setattr(self, a, getattr(self, a) + getattr(extra, a))
        self.view_dir = torch.cat([self.view_dir, extra.view_dir])
        self.stop_yaw0 = torch.cat([self.stop_yaw0, extra.stop_yaw0])
        self.floor_frames = torch.cat([self.floor_frames, torch.tensor([not f.head for f in frames])])
        for a in ("d_root_rot", "d_root_t", "d_bones", "d_stop_yaw", "stop_t"):
            old = getattr(self, a).detach()
            setattr(self, a, torch.cat([old, torch.zeros(n, *old.shape[1:])]).requires_grad_())
        old, new = list(range(n0)), list(range(n0, n0 + n))
        neck = torch.tensor([b.startswith(("neck", "head")) for b in POSE_BONES])

        # Surface offsets fitted from afar are mostly noise on the head: start over
        # there, fading out down the neck.
        m = self.body.model
        is_head = torch.tensor([l.startswith(("head", "eye")) for l in self.body.bone_labels])
        head_w = (m.vertex_bone_weights * is_head[m.vertex_bone_indices]).sum(1).float()
        # The plain graph Laplacian hardly smooths where the mesh is fine, as on the
        # face, so weight it by edge length there.
        local = torch.tensor([float(l.startswith(("head", "neck", "measure-neck"))) for l in self.body.local_labels])
        with torch.no_grad():
            self.offsets *= 1 - head_w
            # So are the head's shape and tilt: seen from afar, the smooth skull lets a
            # head pitch forward and slide down by centimetres. Start neutral.
            self.local_raw *= 1 - local
            self.d_bones[n0:, neck] = -self.bones[neck]
            v = self.shape()[1]
            e = self.body.edges
            ln = (v[e[:, 0]] - v[e[:, 1]]).norm(dim=1)
            one = torch.ones(len(e))
            tot = torch.zeros(len(v)).index_add(0, e[:, 0], ln).index_add(0, e[:, 1], ln)
            cnt = torch.zeros(len(v)).index_add(0, e[:, 0], one).index_add(0, e[:, 1], one)
            self.lap_weight = 1 + head_w * ((0.012 / (tot / cnt.clamp(min=1)).clamp(min=1e-3)) ** 2 - 1).clamp(0, 15)
        self.relocate_stops((-30, 0, 30), iters=8, frames=new)

        def run(groups, masks, it, sigma, max_d, frames, label):
            hooks = [p.register_hook(lambda g, m=m: g * m) for p, m in masks]
            self._run(groups, it, sigma, max_d, frames=frames, label=label)
            for h in hooks:
                h.remove()

        is_new = (torch.arange(n0 + n) >= n0).float()
        # legs and forearms are out of view in a close-up
        seen = torch.tensor([float(not b.startswith(("upperleg", "lowerleg", "foot", "pelvis", "lowerarm", "wrist"))) for b in POSE_BONES])
        masks = [(self.local_raw, local), (self.offsets, self.head_mask.float()),
                 (self.d_bones, (is_new[:, None] * seen[None])[..., None]),
                 (self.d_root_rot, is_new[:, None]), (self.d_stop_yaw, is_new), (self.stop_t, is_new[:, None])]
        pose = lambda lr: [dict(params=[self.d_bones, self.d_root_rot, self.d_stop_yaw], lr=0.005 * lr),
                           dict(params=[self.stop_t], lr=0.002 * lr)]
        # Eyes, nose and ears set the head's pose before any shape may adapt to a wrong
        # one; they may be centimetres off at first, so don't treat that as outliers.
        self.mark_sigma = 0.05
        run(pose(2.0), masks[2:], iters[0], 0.020, 0.06, new, "H pose")
        self.mark_sigma = 0.02
        # face shape first, so that offsets only have to add what it can't express
        run([dict(params=[self.local_raw, self.face_raw], lr=0.03), *pose(1.0)],
            [x for x in masks if x[0] is not self.offsets], iters[1], 0.010, 0.04, new, "H shape")
        self.mark_sigma = 0.01
        run([dict(params=[self.local_raw, self.face_raw], lr=0.01), dict(params=[self.offsets], lr=0.0004), *pose(0.5)],
            masks, iters[2], 0.005, 0.02, new, "H detail")

        # The body frames chose their head pose with the wrong head. Redo it from the
        # close-ups' typical pose, and make the mean stance the median body frame's.
        with torch.no_grad():
            typical = (self.bones[neck] + self.d_bones[n0:, neck]).median(0).values
            self.d_bones[:n0, neck] = typical - self.bones[neck]
        run([dict(params=[self.d_bones], lr=0.006)],
            [(self.d_bones, ((1 - is_new)[:, None] * neck.float()[None])[..., None])], iters[3], 0.010, 0.04, old, "H stance")
        with torch.no_grad():
            total = self.bones[neck] + self.d_bones[:, neck]
            self.bones[neck] = total[:n0].median(0).values
            self.d_bones[:, neck] = total - self.bones[neck]

    def fit(self, center_xy=(0.0, 0.0)):
        cfg = self.cfg
        self.init_rigid(center_xy)
        if self.stops:
            self.relocate_stops()
        self._run([dict(params=[self.root_rot, self.bones], lr=0.01), dict(params=[self.root_t], lr=0.005),
                   dict(params=[self.phen_logit], lr=0.05), *self._stop_groups(0.01, 0.005)],
                  cfg.iters[0], cfg.sigma[0], cfg.max_corr[0], label="A rigid+phenotype")
        if self.stops:
            self.relocate_stops()
        # local shape before any per-frame motion: large shape differences must be
        # fixed while correspondences may still reach far
        self._run([dict(params=[self.root_rot, self.bones], lr=0.005), dict(params=[self.root_t], lr=0.002),
                   dict(params=[self.phen_logit], lr=0.03), dict(params=[self.local_raw], lr=0.03),
                   *self._stop_groups(0.005, 0.003), *(self._per_frame_groups(0.005, 0.0) if self.stops else [])],
                  cfg.iters[1], cfg.sigma[1], cfg.max_corr[1], label="B shape")
        # Any earlier, long flat feet get stuck pointing the wrong way.
        self.fit_feet = True
        if cfg.foot_length:
            self._start_foot_length()
        if self.stops:
            self.aim_feet()
        self._run([dict(params=[self.root_rot, self.bones], lr=0.005), dict(params=[self.root_t], lr=0.002),
                   dict(params=[self.phen_logit], lr=0.02), dict(params=[self.local_raw], lr=0.02),
                   dict(params=[self.foot_stretch], lr=0.005),
                   *self._per_frame_groups(0.005, 0.002), *self._stop_groups(0.005, 0.002)],
                  cfg.iters[2], cfg.sigma[2], cfg.max_corr[2], label="C shape+wiggle")
        if self.stops:
            self.aim_feet(range(-15, 16, 5))
        self._run([dict(params=[self.root_rot, self.bones], lr=0.002), dict(params=[self.root_t], lr=0.001),
                   dict(params=[self.phen_logit], lr=0.01), dict(params=[self.local_raw], lr=0.01),
                   dict(params=[self.foot_stretch], lr=0.002),
                   *self._per_frame_groups(0.003, 0.001), *self._stop_groups(0.002, 0.001), dict(params=[self.offsets], lr=0.0005)],
                  cfg.iters[3], cfg.sigma[3], cfg.max_corr[3], label="D detail")

    # ------------------------------------------------------------- results
    def stance(self) -> torch.Tensor:
        """The fitted shape in the subject's mean stance (base pose, no per-frame
        wiggle) - what a tape measure would see. Facing -y at the origin, but leaning
        as the subject did: the ankles only make the feet flat together with it."""
        rest, rv = self.shape()
        R = roma.rotvec_to_rotmat(self.root_rot)
        yaw = torch.atan2(-R[0, 1], R[1, 1])  # of the facing direction, R @ (0, -1, 0)
        lean = roma.rotvec_to_rotmat(torch.stack([0 * yaw, 0 * yaw, -yaw])) @ R
        P = self.body.pose_matrices(roma.rotmat_to_rotvec(lean)[None], torch.zeros(1, 3), self.bones[None])
        v, bp = self.body.posed(rest, rv, P)
        return v[0], bp[0]

    def result(self) -> dict:
        with torch.no_grad():
            rest, rv = self.shape()
            V = self.posed().numpy()
            Vl, bpl = self.posed(return_bones=True, with_root=False)
            sv, sbp = self.stance()
        tv, tb = self.body.t_pose({k: v.detach() for k, v in rest.items() if torch.is_tensor(v)}, rv)
        motion = lambda bp: (bp.double() @ rest["rest_bone_poses"][0].double().inverse()).numpy()
        return dict(
            stance=sv.numpy().astype(np.float64),
            stance_bone_heads=sbp[:, :3, 3].numpy(),
            tpose=tv.numpy().astype(np.float64),
            # how each bone (J,4,4) moved from the A-pose, for rigging
            tpose_motion=motion(tb), stance_motion=motion(sbp),
            canonical=rv.numpy().astype(np.float64),
            bone_heads=rest["rest_bone_heads"][0].numpy(),
            posed=V,
            posed_local=Vl.numpy(), posed_local_heads=bpl[..., :3, 3].numpy(),
            d_bones=self.d_bones.detach().numpy(),
            phenotype=dict(zip(self.body.phenotype_labels, torch.sigmoid(self.phen_logit).tolist())),
            face=dict(zip(self.body.face_labels, torch.tanh(self.face_raw).tolist())),
            local=dict(zip(self.body.local_labels, torch.tanh(self.local_raw).tolist())),
            offsets=(self.offsets * self.offset_mask).detach().numpy(),
            frame_index=[f.index for f in self.frames],
            root_rot=self.root_rot.detach().numpy(), root_t=self.root_t.detach().numpy(),
            bones=self.bones.detach().numpy(),
            stop_yaw=(self.stop_yaw0 + self.d_stop_yaw).detach().numpy(), stop_t=self.stop_t.detach().numpy(),
        )
