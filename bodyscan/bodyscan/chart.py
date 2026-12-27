"""Printable measurement chart of a fitted body, for checking against a tape.

Draws the stance mesh (the pose the measurements are taken in) from the front,
side and back with each measurement's own geometry from ``measure`` on top, and
a table saying where the tape goes. The chart is a self-contained HTML file;
an installed Chromium/Chrome turns it into the PDF and PNG, all offline.
"""

from __future__ import annotations

import base64
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .body import Body
from .measure import measure

INK, INK2, HAIR = "#191919", "#666666", "#d0d0d0"
COLOR = {"girth": "#257de0", "tilted": "#f47230", "length": "#00b894"}  # palette slots 1-3
KIND = {"girth": "Tape level with the floor", "tilted": "Tape tilted with the limb or neck",
        "length": "Length or height"}

# key, name, kind, paired left/right
ITEMS = [
    ("head", "Head", "girth", False), ("neck", "Neck", "tilted", False),
    ("bust", "Bust / chest", "girth", False), ("waist", "Waist", "girth", False), ("hip", "Hip", "girth", False),
    ("bicep", "Upper arm", "tilted", True), ("elbow", "Elbow", "tilted", True), ("wrist", "Wrist", "tilted", True),
    ("thigh", "Thigh", "girth", True), ("knee", "Knee", "girth", True), ("calf", "Calf", "girth", True),
    ("ankle", "Ankle", "girth", True),
    ("stature", "Height", "length", False), ("waist_height", "Waist height", "length", False),
    ("inseam", "Inseam", "length", False), ("nape_to_waist", "Nape to waist", "length", False),
    ("arm_length", "Arm length", "length", True), ("shoulder_breadth", "Shoulder breadth", "length", False),
]
NUM = {k: i + 1 for i, (k, *_) in enumerate(ITEMS)}

# viewing direction and image-right axis, subject facing -y
VIEWS = {"front": ((0, 1, 0), (1, 0, 0)), "back": ((0, -1, 0), (-1, 0, 0)), "side": ((-1, 0, 0), (0, 1, 0))}


def _keys(item):
    k, _, _, paired = item
    return [(f"{k}_left", "L"), (f"{k}_right", "R")] if paired else [(k, "")]


class View:
    """Orthographic view of the mesh; page coordinates in mm."""

    def __init__(self, V, F, body: Body, name: str, mm_per_m: float, x0: float, y0: float):
        import open3d as o3d
        import open3d.core as o3c
        import torch

        self.o3c, self.name, self.s = o3c, name, mm_per_m
        self.d, self.r = (np.array(a, float) for a in VIEWS[name])
        h = V @ self.r
        self.h0, self.top = h.min(), V[:, 2].max()
        self.x0, self.y0 = x0, y0
        self.w, self.h = (h.max() - self.h0) * mm_per_m, (self.top - V[:, 2].min()) * mm_per_m
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3c.Tensor(V.astype(np.float32)), o3c.Tensor(F.astype(np.uint32)))
        self.F = F
        self.N = body.vertex_normals(torch.from_numpy(V.astype(np.float32))).numpy()

    def xy(self, P):
        P = np.atleast_2d(P)
        return np.c_[self.x0 + (P @ self.r - self.h0) * self.s, self.y0 + (self.top - P[:, 2]) * self.s]

    def image(self, px_per_mm=8, ss=2) -> str:
        """Shaded body as an SVG <image>, transparent where there is no body."""
        W, H = int(np.ceil(self.w * px_per_mm)), int(np.ceil(self.h * px_per_mm))
        k = px_per_mm * ss * self.s  # supersampled, for smooth outlines
        u, v = np.meshgrid((np.arange(W * ss) + 0.5) / k, (np.arange(H * ss) + 0.5) / k)
        o = (self.h0 + u)[..., None] * self.r + (self.top - v)[..., None] * np.array([0, 0, 1.0]) - 5 * self.d
        rays = np.concatenate([o, np.broadcast_to(self.d, o.shape)], -1).astype(np.float32)
        a = self.scene.cast_rays(self.o3c.Tensor(rays))
        hit = np.isfinite(a["t_hit"].numpy())
        tri, uv = a["primitive_ids"].numpy()[hit], a["primitive_uvs"].numpy()[hit]
        n = self.N[self.F[tri]]
        n = n[:, 0] * (1 - uv.sum(1))[:, None] + n[:, 1] * uv[:, :1] + n[:, 2] * uv[:, 1:]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        light = -self.d + 0.5 * np.array([0, 0, 1.0]) - 0.4 * self.r
        lum = 0.62 + 0.33 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
        img = np.zeros((H * ss, W * ss, 4), np.uint8)
        img[..., :3] = 170
        img[hit] = np.c_[np.repeat((lum * 255)[:, None], 3, 1), np.full(len(lum), 255)].astype(np.uint8)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        data = base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()
        return (f'<image x="{self.x0:.2f}" y="{self.y0:.2f}" width="{W / px_per_mm:.2f}" height="{H / px_per_mm:.2f}" '
                f'href="data:image/png;base64,{data}"/>')

    def runs(self, path, step=0.003):
        """Split a closed 3D loop into (hidden, points) runs as seen from here."""
        nxt = np.roll(path, -1, 0)
        P = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1))[:-1, None]
                            for a, b in zip(path, nxt)])
        rays = np.c_[P - 0.004 * self.d, np.repeat(-self.d[None], len(P), 0)].astype(np.float32)
        hid = np.isfinite(self.scene.cast_rays(self.o3c.Tensor(rays))["t_hit"].numpy())
        hid = np.convolve(np.r_[hid[-3:], hid, hid[:3]].astype(int), np.ones(7), "valid") > 3  # ignore flicker
        cuts = np.nonzero(hid != np.roll(hid, 1))[0]
        if not len(cuts):
            return [(bool(hid[0]), np.r_[P, P[:1]])]
        P, hid = np.roll(P, -cuts[0], 0), np.roll(hid, -cuts[0])
        cuts = np.r_[np.nonzero(hid != np.roll(hid, 1))[0], len(P)]
        return [(bool(hid[a]), np.r_[P[a:b], P[b % len(P)][None]]) for a, b in zip(cuts[:-1], cuts[1:])]


def _poly(xy, color, width=0.55, dash=False, halo=True):
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in xy)
    base = f'<polyline points="{pts}" fill="none" stroke-linejoin="round" '
    out = ""
    if halo and not dash:
        out = base + f'stroke-linecap="round" stroke="#fff" stroke-width="{width + 0.6}"/>'
    extra = 'stroke-dasharray="1.1 1.1" stroke-opacity="0.85"' if dash else 'stroke-linecap="round"'
    return out + base + f'stroke="{color}" stroke-width="{width * (0.75 if dash else 1):.2f}" {extra}/>'


class Pill:
    """A number-and-name tag tied to an anchor point on the measurement line."""

    H = 4.4

    def __init__(self, num: str, text: str, color: str, anchor, cx: float, cy: float, move: str = "y"):
        self.num, self.text, self.color, self.anchor, self.cx, self.cy = num, text, color, anchor, cx, cy
        self.nw = 2.2 + 1.9 * len(num)
        self.w = self.nw + (1.6 * len(text) + 1.8 if text else 0)

    def rect(self):
        return self.cx - self.w / 2, self.cy - self.H / 2, self.cx + self.w / 2, self.cy + self.H / 2

    def leader(self):
        ax, ay = self.anchor
        x0, y0, x1, y1 = self.rect()
        ex, ey = np.clip(ax, x0, x1), np.clip(ay, y0, y1)
        if np.hypot(ex - ax, ey - ay) < 0.3:
            return ""
        return (f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{ex:.2f}" y2="{ey:.2f}" stroke="{INK}" stroke-width="0.25"/>'
                f'<circle cx="{ax:.2f}" cy="{ay:.2f}" r="0.6" fill="{INK}"/>')

    def svg(self):
        x0, y0, _, _ = self.rect()
        s = (f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{self.w:.2f}" height="{self.H}" rx="1.2" fill="#fff" '
             f'stroke="{self.color}" stroke-width="0.45"/>'
             f'<text x="{x0 + self.nw / 2 + (0.2 if self.text else 0):.2f}" y="{self.cy + 1.15:.2f}" text-anchor="middle" font-weight="700">{self.num}</text>')
        if self.text:
            s += f'<text x="{x0 + self.nw + 0.5:.2f}" y="{self.cy + 1.15:.2f}">{html.escape(self.text)}</text>'
        return s


def overlaps(pills, gap=0.0):
    R = [p.rect() for p in pills]
    return [(i, j) for i in range(len(R)) for j in range(i + 1, len(R))
            if R[i][0] < R[j][2] + gap and R[j][0] < R[i][2] + gap and R[i][1] < R[j][3] + gap and R[j][1] < R[i][3] + gap]


def spread(pills, gap=0.8, iters=500):
    """Push overlapping pills apart vertically; leaders keep them attached."""
    for _ in range(iters):
        hit = overlaps(pills, gap)
        if not hit:
            break
        for i, j in hit:
            a, b = (pills[i], pills[j]) if pills[i].cy <= pills[j].cy else (pills[j], pills[i])
            push = (Pill.H + gap - (b.cy - a.cy)) / 2 + 0.01
            a.cy -= push
            b.cy += push
    return pills


def _girth_marks(view: View, geo, names: bool, skip=()):
    """SVG lines and pills for every girth in one view."""
    back, front, pills = "", "", []
    mid = view.x0 + (0 - view.h0) * view.s if view.name != "side" else None
    for item in ITEMS:
        k, name, kind, paired = item
        if kind == "length" or k in skip:
            continue
        for key, lr in _keys(item):
            if key not in geo or (view.name == "side" and lr == "R"):
                continue
            g, c = geo[key], COLOR[kind]
            for hidden, P in view.runs(g["path"]):
                s = _poly(view.xy(P), c, dash=hidden)
                back, front = (back + s, front) if hidden else (back, front + s)
            xy = view.xy(g["path"])
            tag, text = f"{NUM[k]}{lr}", name if names else ""
            p = Pill(tag, text, c, (0, 0), 0, 0)
            lo, hi = xy[xy[:, 0].argmin()], xy[xy[:, 0].argmax()]
            if view.name == "side":
                # torso girths in front of the body (image left), legs behind it
                a, sgn = (hi, 1) if paired else (lo, -1)
                edge = view.x0 + view.w + 3 if paired else view.x0 - 3
                p.anchor, p.cx, p.cy = a, edge + sgn * p.w / 2, a[1]
            elif not paired:
                if k == "head":  # beside the head, so the face line stays clear
                    p.anchor, p.cx, p.cy = hi, hi[0] + 4 + p.w / 2, hi[1] - 2
                elif k == "neck":
                    p.anchor, p.cx, p.cy = lo, lo[0] - 6 - p.w / 2, lo[1] - 3
                else:
                    y = np.interp(mid, *_front_curve(view, g["path"]))
                    p.anchor, p.cx = (mid, y), mid if view.name == "front" else mid + 0.055 * view.s
                    p.cy = y - Pill.H / 2 - 0.6
                    p.anchor = (p.cx, y)
            else:
                # outer side of the limb
                a = hi if hi[0] + lo[0] > 2 * mid else lo
                sgn = 1 if a is hi else -1
                p.anchor, p.cx, p.cy = a, a[0] + sgn * (4 + p.w / 2), a[1] - (2.5 if k in ("bicep", "elbow", "wrist") else 0)
            pills.append(p)
    return back, front, pills


def _front_curve(view, path):
    """x-sorted image curve of the half of a loop that faces the viewer."""
    nearer = path @ view.d < np.mean(path @ view.d)
    xy = view.xy(path[nearer])
    xy = xy[np.argsort(xy[:, 0])]
    return xy[:, 0], xy[:, 1]


def _length_marks(view: View, geo):
    c, s, pills = COLOR["length"], "", []
    lo, hi = view.x0 - 7, view.x0 + view.w + 7
    mid = view.x0 + (0 - view.h0) * view.s

    def dim(key, x):
        """Vertical dimension at page x with hairlines out to the body."""
        nonlocal s
        (_, y0), (_, y1) = view.xy(geo[key]["path"])
        if abs(x - mid) > 1:
            for y in (y0, y1):
                s += f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{mid:.2f}" y2="{y:.2f}" stroke="{INK2}" stroke-width="0.2"/>'
        s += _poly(np.array([[x, y0], [x, y1]]), c)
        for y in (y0, y1):
            s += _poly(np.array([[x - 1.3, y], [x + 1.3, y]]), c)
        return (y0 + y1) / 2

    for key, x, dx in (("stature", lo, 0), ("waist_height", hi, 0), ("inseam", mid, 0), ("nape_to_waist", mid, 0)):
        y = dim(key, x)
        if key == "stature":
            y += 0.2 * view.h  # below the hands
        if key == "nape_to_waist":
            y += 8  # below the shoulder-breadth line and clear of the bust line
        p = Pill(str(NUM[key]), dict((i[0], i[1]) for i in ITEMS)[key], c, (x, y), x, y)
        if key == "nape_to_waist":
            p.cx = x - p.w / 2 - 4
        pills.append(p)
    for key, lr in (("arm_length_left", "L"), ("arm_length_right", "R"), ("shoulder_breadth", "")):
        xy = view.xy(geo[key]["path"])
        s += _poly(xy, c) + "".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1" fill="{c}" stroke="#fff" stroke-width="0.35"/>' for x, y in xy)
        k = key.rsplit("_", 1)[0] if lr else key
        name = dict((i[0], i[1]) for i in ITEMS)[k]
        if lr:
            a = xy[1]
            sgn = 1 if a[0] > mid else -1
            p = Pill(f"{NUM[k]}{lr}", name, c, a, 0, a[1] - 9)
            p.cx = a[0] + sgn * (2 + p.w / 2)
        else:
            a = xy[0] * 0.75 + xy[1] * 0.25
            p = Pill(str(NUM[k]), name, c, a, 0, a[1] - 13)
            p.cx = a[0] + (1 if a[0] > mid else -1) * (0.16 * view.s + p.w / 2)
        pills.append(p)
    return s, pills


# ------------------------------------------------------------------ table text
def _describe(k: str, geo, joints, floor: float) -> tuple[str, list[str], str]:
    """(where to put the tape, position per side, caution) for one item."""
    keys = [k] if k in geo else [f"{k}_left", f"{k}_right"]
    G = [geo.get(x) for x in keys]
    cm = lambda x: f"{100 * x:.1f}"
    z = [cm(g["origin"][2] - floor) if g and g["origin"] is not None else "?" for g in G]
    level = [f"{h} cm above floor" for h in z]

    def tilt(g):
        return np.degrees(np.arccos(min(1.0, abs(g["normal"][2])))) if g else float("nan")

    def along(joint):
        return [f"{cm(np.linalg.norm(g['origin'] - joints[f'{joint}.{s}']))} cm up from the {'elbow' if joint == 'lowerarm01' else 'wrist'} joint"
                if g else "?" for g, s in zip(G, "LR")]

    crotch = geo["inseam"]["path"][1][2]
    if k == "head":
        return "Level round the head, just above the eyebrows and ears.", level, "Taken level. A hat size is usually taken tilted, higher at the back."
    if k == "neck":
        p = G[0]["path"]
        f, b = p[p[:, 1].argmin(), 2] - floor, p[p[:, 1].argmax(), 2] - floor
        return ("Narrowest part of the neck, square to the neck, not level.",
                [f"front {cm(f)} cm, back {cm(b)} cm above floor (tilt {tilt(G[0]):.0f}°)"], "")
    if k == "bust":
        return "Fullest part of the chest, level all round, under the arms.", level, ""
    if k == "waist":
        return ("Narrowest level girth between the hips and chest.", level,
                "The narrowest point, not the navel or trouser waist. Use the height given.")
    if k == "hip":
        return ("Fullest level girth of the seat, both legs together.", level,
                "The tape bridges straight across any gap between the thighs.")
    if k == "bicep":
        return "Arm relaxed. Square to the upper arm, at the distance given (not the fullest part).", along("lowerarm01"), ""
    if k == "elbow":
        return "Round the elbow joint, square to the upper arm, arm held as in the picture.", ["at the elbow joint"] * 2, ""
    if k == "wrist":
        return "Square to the forearm, narrowest part just above the hand.", along("wrist"), ""
    if k == "thigh":
        return ("Level round the thigh, high up.",
                [f"{h}, {cm(crotch - g['origin'][2])} cm below crotch" if g else "?" for h, g in zip(level, G)], "")
    if k == "knee":
        return "Level through the knee joint, leg straight.", level, ""
    if k == "calf":
        return "Level round the fullest part of the calf.", level, ""
    if k == "ankle":
        return "Level round the narrowest part above the ankle bones.", level, ""
    if k == "stature":
        return "Floor to the top of the head.", ["from floor"], "Standing with feet apart, so it reads lower than normal height."
    if k == "waist_height":
        return "Floor straight up to waist line 4.", ["from floor"], ""
    if k == "inseam":
        return "Floor straight up to the crotch.", ["from floor"], "Vertical, not along the leg."
    if k == "nape_to_waist":
        return ("Height difference between the base of the neck and waist line 4.", [f"top {cm(G[0]['path'][1][2] - floor)} cm above floor"],
                "A vertical distance from an estimated neck joint. A tape along the back reads longer.")
    if k == "arm_length":
        return "Shoulder joint to elbow joint to wrist joint, inside the arm.", ["joint to joint"] * 2, "NOT TAPEABLE"
    return "Straight line between the shoulder joints, inside the body.", ["joint to joint"], "NOT TAPEABLE"


def _table(cm, geo, joints, floor) -> str:
    rows = ""
    for item in ITEMS:
        k, name, kind, paired = item
        where, pos, warn = _describe(k, geo, joints, floor)
        ks = _keys(item)
        no_tape = warn == "NOT TAPEABLE"
        tag = f'<span class="tag" style="border-color:{COLOR["tilted"]}">tilted</span>' if kind == "tilted" else ""
        note = ('<div class="warn">Cannot be taped directly: the joints are inside the body. For reference only.</div>' if no_tape
                else f'<div class="warn">{html.escape(warn)}</div>' if warn else "")
        for i, (key, lr) in enumerate(ks):
            v = cm.get(key, float("nan"))
            val = f"{v:.1f}</td><td class=n>{v / 2.54:.1f}" if np.isfinite(v) else "n/a</td><td class=n>n/a"
            rows += f'<tr class="{"first" if i == 0 else ""}">'
            if i == 0:
                span = f' rowspan="{len(ks)}"'
                rows += (f'<td{span} class=num><b style="border-color:{COLOR[kind]}">{NUM[k]}</b></td>'
                         f'<td{span}><b>{html.escape(name)}</b> {tag}</td>')
            rows += f'<td class=lr>{lr}</td><td class="n v">{val}</td>'
            if i == 0:
                rows += f'<td{span}>{html.escape(where)}{note}</td>'
            rows += f'<td>{html.escape(pos[i])}</td><td class="{"na" if no_tape else "blank"}">{"–" if no_tape else ""}</td></tr>'
        if k == "ankle":
            rows += "<!--split-->"
    return rows


CSS = f"""
@page {{ size: letter; margin: 0 }}
* {{ box-sizing: border-box }}
body {{ margin: 0; background: #fff; color: {INK}; font: 9pt/1.3 Arial, "Liberation Sans", Helvetica, sans-serif }}
.page {{ width: 215.9mm; height: 279.4mm; padding: 11mm 12mm; position: relative; overflow: hidden; break-after: page }}
.page:last-child {{ break-after: auto }}
h1 {{ font-size: 16pt; margin: 0 0 1mm }} h2 {{ font-size: 12pt; margin: 0 0 1mm }}
p {{ margin: 0 0 1mm; color: {INK2} }} p b {{ color: {INK} }}
svg text {{ font: 2.9px Arial, "Liberation Sans", Helvetica, sans-serif; fill: {INK} }}
svg text.cap {{ font-size: 3.6px; font-weight: 700 }} svg text.sub {{ fill: {INK2} }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.5pt }}
th {{ text-align: left; font-size: 7.5pt; color: {INK2}; border-bottom: 1px solid {INK}; padding: 1mm; vertical-align: bottom }}
td {{ padding: 1.3mm 1mm; vertical-align: top }} tr.first td {{ border-top: 1px solid {HAIR} }}
td.n, th.n {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap }} td.v {{ font-weight: 700 }}
td.num b {{ display: inline-block; min-width: 6mm; text-align: center; border: 1.5px solid; border-radius: 1mm; padding: 0 .8mm }}
td.lr {{ font-weight: 700; color: {INK2} }}
td.blank {{ border: 1px solid {INK2} !important; min-width: 22mm; height: 7.4mm }} td.na {{ text-align: center; color: {INK2} }}
.tag {{ font-size: 7pt; border: 1px solid; border-radius: 1mm; padding: 0 .8mm; white-space: nowrap }}
.warn {{ color: {INK2}; font-size: 7.5pt; margin-top: .4mm }}
"""
HEAD = ("<table><thead><tr><th>#<th>Measurement<th><th class=n>cm<th class=n>in<th>Where the tape goes"
        "<th>Position<th>Your tape reading</tr></thead><tbody>")


def _legend(x, y, kinds):
    s = ""
    for kind in kinds:
        text = KIND[kind]
        s += _poly(np.array([[x, y], [x + 7, y]]), COLOR[kind], 0.7) + f'<text x="{x + 9}" y="{y + 1}">{text}</text>'
        x += 13 + 1.38 * len(text)
    s += _poly(np.array([[x, y], [x + 7, y]]), INK2, 0.7, dash=True) + f'<text x="{x + 9}" y="{y + 1}">Behind the body</text>'
    return s


def _svg(h, content):
    return f'<svg viewBox="0 0 192 {h}" width="192mm" height="{h}mm" xmlns="http://www.w3.org/2000/svg">{content}</svg>'


def build_html(V, heads, body: Body, title: str) -> tuple[str, list[list[Pill]]]:
    """The chart document and the label pills of each figure page."""
    V = np.asarray(V, float)
    m = measure(V, body, heads)
    cm, geo = m["cm"], m["geometry"]
    F, floor = body.faces_np, V[:, 2].min()
    J = {n: heads[body.bone_labels.index(n)] for n in
         [f"{b}.{s}" for b in ("lowerarm01", "wrist", "upperarm01", "foot") for s in "LR"]}
    feet = 100 * np.linalg.norm((J["foot.L"] - J["foot.R"])[:2])
    arm = [np.degrees(np.arccos(np.clip(np.dot(a, [0, 0, -1]) / np.linalg.norm(a), -1, 1)))
           for a in (J[f"wrist.{s}"] - J[f"upperarm01.{s}"] for s in "LR")]
    ext = np.ptp(V, 0)

    s = min((192 - 56) / ext[0], 212 / ext[2])

    def figure(name, names, skip=(), lengths=False):
        w = ext[1] if name == "side" else ext[0]
        v = View(V, F, body, name, s, (192 - w * s) / 2, 4)
        hidden, visible, pills = _girth_marks(v, geo, names, skip)
        marks, kinds = hidden + visible, ["girth", "tilted"]
        if lengths:
            extra, p = _length_marks(v, geo)
            marks, pills, kinds = marks + extra, p + pills, kinds + ["length"]
        spread(pills)
        h = round(v.h + 12)
        return _svg(h, v.image() + marks + "".join(p.leader() for p in pills) + "".join(p.svg() for p in pills)
                    + _legend(4, h - 2, kinds)), pills

    fig1, pills1 = figure("front", True)
    fig2, pills2 = figure("side", True, skip=("bicep", "elbow", "wrist"))
    fig3, pills3 = figure("back", False, lengths=True)

    a, b = _table(cm, geo, J, floor).split("<!--split-->")
    stance = (f"Values are for the <b>standing pose shown</b>, not a neutral pose: ankles {feet:.0f} cm apart, "
              f"arms {np.mean(arm):.0f}° out from the sides. Stand the same way, or the heights will not match.")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Measurement chart</title><style>{CSS}</style></head><body>
<div class="page"><h1>Measurement chart</h1><p>{html.escape(title)}. L and R are the wearer's own left and right.</p><p>{stance}</p>
<h2>Front</h2>{fig1}</div>
<div class="page"><h2>Side</h2><p>From the wearer's left. Dashed parts are behind the arm. The arm lines and the right leg are left out.</p>{fig2}</div>
<div class="page"><h2>Back, with lengths and heights</h2><p>Bare numbers are the girths named on the front view.</p>{fig3}</div>
<div class="page"><h2>Girths</h2><p>{stance}</p>
<p>Pull the tape snug but not tight, and let it bridge hollows. Breathe normally. Find the position first, then read the tape.</p>{HEAD}{a}</tbody></table></div>
<div class="page"><h2>Lengths and heights</h2><p>Heights are straight up from the floor, barefoot, in the pose shown.</p>{HEAD}{b}</tbody></table>
<p style="margin-top:6mm">Lines are the exact paths these numbers were computed from. Joint positions (elbow, wrist, neck base) are estimated by the body model,
so distances from them can be off by a centimetre or two.</p></div></body></html>"""
    return doc, [pills1, pills2, pills3]


def _browser() -> str | None:
    return next((p for p in map(shutil.which, ("chromium", "chromium-browser", "google-chrome-stable", "google-chrome", "chrome")) if p), None)


def make_chart(out: Path, log=print) -> list[Path]:
    out = Path(out).resolve()
    fit = np.load(out / "fit.npz")
    doc, pages = build_html(fit["stance"], fit["stance_bone_heads"], Body(), f"Fitted body: {out.name}")
    for i, p in enumerate(pages):
        if overlaps(p):
            log(f"warning: {len(overlaps(p))} overlapping labels in figure {i + 1}")
    page = out / "measurement_chart.html"
    page.write_text(doc)
    files = [page]
    exe = _browser()
    if exe is None:
        log(f"no Chromium/Chrome found: open {page} in a browser and print it to PDF")
        return files
    pdf, png = page.with_suffix(".pdf"), page.with_suffix(".png")
    n = doc.count('<div class="page">')
    with tempfile.TemporaryDirectory() as tmp:
        base = [exe, "--headless", "--disable-gpu", "--no-first-run", "--disable-background-networking", "--hide-scrollbars",
                f"--user-data-dir={tmp}"]
        for f, args in ((pdf, ["--no-pdf-header-footer", f"--print-to-pdf={pdf}"]),
                        (png, [f"--screenshot={png}", f"--window-size=816,{1056 * n}", "--force-device-scale-factor=2"])):
            f.unlink(missing_ok=True)
            r = subprocess.run([*base, *args, page.as_uri()], capture_output=True, text=True, timeout=90)
            if not f.exists():
                raise RuntimeError(f"{Path(exe).name} did not write {f.name}: {r.stderr[-500:]}")
            files.append(f)
    for f in files:
        log(f"wrote {f}")
    return files
