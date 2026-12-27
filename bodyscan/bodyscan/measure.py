"""Garment measurements on an Anny-topology mesh in its canonical rest pose.

Girths are "tape" girths: the convex-hull perimeter of a planar cross-section,
which is what a tape measure pulled snug around the body reads (it bridges
concavities such as the gap between the breasts or the small of the back).
Torso and hip girths are taken on the mesh with the arms removed (by skinning
weight) so hands hanging beside the hips don't get included.

All definitions are applied identically to ground-truth and fitted meshes, so
synthetic comparisons isolate reconstruction error. They approximate, but are
not identical to, ISO 8559 / ISO 7250 landmark definitions; real-person
validation against a tape should note that.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from .body import Body

_ARM_PREFIXES = ("upperarm", "lowerarm", "wrist", "finger", "thumb", "index", "middle", "ring", "pinky", "metacarpal")


def _bone(body: Body, bone_heads: np.ndarray, name: str) -> np.ndarray:
    return bone_heads[body.bone_labels.index(name)]


def _part_masks(body: Body) -> dict[str, np.ndarray]:
    """Per-vertex part labels from the dominant skinning bone."""
    idx = body.model.vertex_bone_indices.numpy()
    w = body.model.vertex_bone_weights.numpy()
    dom = idx[np.arange(len(idx)), w.argmax(1)]
    labels = np.array(body.bone_labels)[dom]
    arm_l = np.array([l.endswith(".L") and l.startswith(_ARM_PREFIXES) for l in labels])
    arm_r = np.array([l.endswith(".R") and l.startswith(_ARM_PREFIXES) for l in labels])
    return dict(arm_l=arm_l, arm_r=arm_r, arms=arm_l | arm_r)


def _submesh(V: np.ndarray, F: np.ndarray, keep_vert: np.ndarray) -> trimesh.Trimesh:
    keep = keep_vert[F].all(1)
    return trimesh.Trimesh(V, F[keep], process=False)


def _plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _point_in_poly(p: np.ndarray, poly: np.ndarray) -> bool:
    x, y = p
    xs, ys = poly[:, 0], poly[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    cross = (ys > y) != (ys2 > y)
    xint = xs + (y - ys) * (xs2 - xs) / np.where(ys2 - ys == 0, 1e-12, ys2 - ys)
    return bool(np.sum(cross & (x < xint)) % 2)


def section(mesh: trimesh.Trimesh, origin, normal, select: np.ndarray | None = None,
            hull_all: bool = False) -> tuple[float, np.ndarray | None]:
    """Tape girth of a planar section.

    ``select``: a point; only the loop whose polygon contains it is used.
    ``hull_all``: use the convex hull of every section point (torso girths).
    Returns (girth_m, hull points in 3D) or (nan, None) if nothing matched.
    """
    origin = np.asarray(origin, float)
    normal = np.asarray(normal, float)
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    if sec is None:
        return float("nan"), None
    u, v = _plane_basis(normal)
    loops = [np.c_[(d - origin) @ u, (d - origin) @ v] for d in sec.discrete if len(d) >= 3]
    if not loops:
        return float("nan"), None
    if hull_all:
        pts = np.concatenate(loops)
    else:
        s = np.array([(select - origin) @ u, (select - origin) @ v])
        hits = [l for l in loops if _point_in_poly(s, l)]
        if not hits:
            return float("nan"), None
        pts = min(hits, key=lambda l: np.ptp(l, 0).prod())  # innermost enclosing loop
    hull = ConvexHull(pts)
    hp = pts[hull.vertices]
    girth = float(np.linalg.norm(hp - np.roll(hp, 1, 0), axis=1).sum())
    return girth, origin + hp[:, :1] * u + hp[:, 1:] * v


def _scan(fn, lo: float, hi: float, n: int, mode: str):
    zs = np.linspace(lo, hi, n)
    vals = np.array([fn(z)[0] for z in zs])
    ok = np.isfinite(vals)
    if not ok.any():
        return float("nan"), float("nan")
    i = np.nanargmax(vals) if mode == "max" else np.nanargmin(vals)
    return float(vals[i]), float(zs[i])


def path_length(g: dict) -> float:
    """Length in metres of a measurement's ``geometry`` entry."""
    p = g["path"]
    q = np.roll(p, -1, 0) - p if g["closed"] else np.diff(p, axis=0)
    return float(np.linalg.norm(q, axis=1).sum())


def measure(V: np.ndarray, body: Body, bone_heads: np.ndarray) -> dict:
    """Measurements (cm) of rest-pose vertices V (Anny topology) with the
    matching rest bone heads. Also returns the section heights used, and per
    measurement the ``geometry`` it was taken along, in V's frame (metres):

      girths   path = the tape loop (convex hull of the section), closed=True,
               origin/normal = the section plane
      lengths  path = the measured polyline, closed=False, no plane

    ``path_length(geometry[k])`` equals the reported value."""
    F = body.faces_np
    parts = _part_masks(body)
    full = trimesh.Trimesh(V, F, process=False)
    noarms = _submesh(V, F, ~parts["arms"])
    b = lambda n: _bone(body, bone_heads, n)
    Z = np.array([0, 0, 1.0])
    out: dict[str, float] = {}
    lv: dict[str, float] = {}
    geo: dict[str, dict] = {}

    def line(name, *pts):
        geo[name] = dict(path=np.array(pts, float), closed=False, origin=None, normal=None)

    def girth(name, res, origin, normal):
        """Store a section result's girth and tape loop."""
        out[name] = res[0]
        if res[1] is not None:
            normal = np.asarray(normal, float)
            geo[name] = dict(path=res[1], closed=True, origin=np.asarray(origin, float),
                             normal=normal / np.linalg.norm(normal))

    def girth_scan(name, fn, plane, lo, hi, n, mode):
        """Best girth over positions lo..hi; plane(x) gives its (origin, normal)."""
        _, x = _scan(fn, lo, hi, n, mode)
        girth(name, fn(x) if np.isfinite(x) else (float("nan"), None), *plane(x))
        return x

    floor = V[:, 2].min()
    top = V[V[:, 2].argmax()]
    out["stature"] = (V[:, 2].max() - floor)
    line("stature", (top[0], top[1], floor), top)

    pelvis = b("spine05")
    torso_pt = lambda z: np.array([0.0, pelvis[1], z])
    horiz = lambda z: section(noarms, torso_pt(z), Z, select=torso_pt(z))

    # crotch: lowest height where a single torso loop still encloses the midline
    lo, hi = floor + 0.3, pelvis[2]
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if np.isfinite(horiz(mid)[0]):
            hi = mid
        else:
            lo = mid
    crotch = hi
    lv["crotch"] = crotch
    out["inseam"] = crotch - floor
    line("inseam", (0, pelvis[1], floor), (0, pelvis[1], crotch))

    shoulder_z = b("shoulder01.L")[2]
    torso_hull = lambda z: section(noarms, torso_pt(z), Z, hull_all=True)
    level = lambda z: (torso_pt(z), Z)
    lv["bust"] = girth_scan("bust", torso_hull, level, shoulder_z - 0.28, shoulder_z - 0.08, 41, "max")
    lv["waist"] = girth_scan("waist", torso_hull, level, crotch + 0.12, lv["bust"] - 0.08, 41, "min")
    lv["hip"] = girth_scan("hip", torso_hull, level, crotch + 0.01, lv["waist"] - 0.05, 41, "max")
    out["waist_height"] = lv["waist"] - floor
    out["nape_to_waist"] = b("neck01")[2] - lv["waist"]
    line("waist_height", (0, pelvis[1], floor), (0, pelvis[1], lv["waist"]))
    nape = b("neck01")
    line("nape_to_waist", (nape[0], nape[1], lv["waist"]), nape)

    # neck: smallest girth perpendicular to the neck axis (just below the larynx)
    n0, n1 = b("neck01"), b("head")
    neck_fn = lambda t: section(noarms, n0 + t * (n1 - n0), n1 - n0, select=n0 + t * (n1 - n0))
    girth_scan("neck", neck_fn, lambda t: (n0 + t * (n1 - n0), n1 - n0), 0.15, 0.75, 13, "min")
    head_c = b("head")
    eye_z = 0.5 * (b("eye.L")[2] + b("eye.R")[2])
    head_fn = lambda z: section(full, np.array([head_c[0], head_c[1], z]), Z, select=np.array([head_c[0], head_c[1] - 0.02, z]))
    # just above the eyebrows, where a tape goes. (The largest girth is no use:
    # on a tilted head it keeps growing up the forehead.)
    lv["head"] = eye_z + 0.035
    girth("head", head_fn(lv["head"]), np.array([head_c[0], head_c[1], lv["head"]]), Z)

    for s, side in (("L", "left"), ("R", "right")):
        hipj, knee, ankle, foot = b(f"upperleg02.{s}"), b(f"lowerleg01.{s}"), b(f"lowerleg02.{s}"), b(f"foot.{s}")
        def leg_at(z, a=hipj, k=knee, an=ankle, ft=foot):
            # leg axis point at height z, interpolated between joints
            pts = np.array([a, k, an, ft])
            order = np.argsort(pts[:, 2])
            x = np.interp(z, pts[order, 2], pts[order, 0])
            y = np.interp(z, pts[order, 2], pts[order, 1])
            return np.array([x, y, z])
        leg = lambda z: section(noarms, leg_at(z), Z, select=leg_at(z))
        leg_plane = lambda z, at=leg_at: (at(z), Z)
        girth_scan(f"thigh_{side}", leg, leg_plane, crotch - 0.08, crotch - 0.015, 8, "max")
        girth(f"knee_{side}", leg(knee[2]), *leg_plane(knee[2]))
        # "ankle" (lowerleg02) is a mid-shin joint, so place the search between the
        # real ankle (foot) and the knee instead
        calf_range = [foot[2] + f * (knee[2] - foot[2]) for f in (0.4, 0.88)]
        girth_scan(f"calf_{side}", leg, leg_plane, *calf_range, 25, "max")
        girth_scan(f"ankle_{side}", leg, leg_plane, foot[2] + 0.04, foot[2] + 0.14, 15, "min")

        arm = _submesh(V, F, parts[f"arm_{s.lower()}"] | ~parts["arms"])
        sh, el, wr = b(f"upperarm01.{s}"), b(f"lowerarm01.{s}"), b(f"wrist.{s}")
        def arm_at(t, a=sh, e=el, w=wr):
            if t <= 1:
                return a + t * (e - a), e - a
            return e + (t - 1) * (w - e), w - e
        armg = lambda t: section(arm, arm_at(t)[0], arm_at(t)[1], select=arm_at(t)[0])
        girth_scan(f"bicep_{side}", armg, arm_at, 0.35, 0.75, 9, "max")
        girth(f"elbow_{side}", armg(1.0), *arm_at(1.0))
        girth_scan(f"wrist_{side}", armg, arm_at, 1.8, 1.97, 6, "min")
        out[f"arm_length_{side}"] = np.linalg.norm(el - sh) + np.linalg.norm(wr - el)
        line(f"arm_length_{side}", sh, el, wr)

    out["shoulder_breadth"] = np.linalg.norm(b("upperarm01.L") - b("upperarm01.R"))
    line("shoulder_breadth", b("upperarm01.L"), b("upperarm01.R"))
    return dict(cm={k: round(float(v) * 100, 2) for k, v in out.items()},
                levels_m={k: round(float(v), 4) for k, v in lv.items()},
                geometry=geo)


_PART_GROUPS = {
    "torso": ("spine", "pelvis", "clavicle", "shoulder", "root", "breast"),
    "upperarm": ("upperarm",), "forearm": ("lowerarm", "wrist"), "thigh": ("upperleg",),
    "shank": ("lowerleg",), "neck": ("neck",), "head": ("head", "jaw", "eye"),
}


def surface_error(V: np.ndarray, V_ref: np.ndarray, body: Body) -> dict[str, float]:
    """Per body part median signed distance (mm, + = outside) of mesh V's
    vertices from the surface of V_ref, after removing the mean offset."""
    import open3d as o3d
    import open3d.core as o3c

    V = V - (V - V_ref).mean(0)
    sc = o3d.t.geometry.RaycastingScene()
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3c.Tensor(V_ref.astype(np.float32))
    m.triangle.indices = o3c.Tensor(body.faces_np.astype(np.uint32))
    sc.add_triangles(m)
    sd = sc.compute_signed_distance(o3c.Tensor(V.astype(np.float32))).numpy()
    idx = body.model.vertex_bone_indices.numpy()
    w = body.model.vertex_bone_weights.numpy()
    dom = np.array(body.bone_labels)[idx[np.arange(len(idx)), w.argmax(1)]]
    out = {}
    for part, prefixes in _PART_GROUPS.items():
        sel = np.array([l.startswith(prefixes) for l in dom])
        if sel.any():
            out[part] = round(float(np.median(sd[sel])) * 1000, 2)
    return out
