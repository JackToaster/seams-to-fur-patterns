"""What a fixed-camera scan session does, without a camera or a window.

``Session`` walks through framing -> empty room -> scan -> review. The capture
thread feeds it every frame (``on_frame``), so nothing the screen does can cost
frames; the window sends it keys (``key``) and draws ``Session.status()``.
Live setup checks and the per-stop quality check are plain functions of depth
images.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cues import beep
from .seq import Intrinsics, SequenceWriter

# camera-frame direction of gravity for each display rotation (np.rot90 k)
DOWN = {0: (0, 1, 0), 1: (-1, 0, 0), 2: (0, -1, 0), 3: (1, 0, 0)}


@dataclass
class Frame:
    rgb: np.ndarray
    depth_mm: np.ndarray  # registered to colour, 0 = invalid
    t: float


# ------------------------------------------------------------------ recording


class Schedule:
    """Which stop (if any) is being recorded at a time since the start:
    ``lead`` seconds to get into place, then ``stops`` holds with turns between."""

    def __init__(self, stops: int, lead: float, hold: float, turn: float):
        self.stops, self.lead, self.hold, self.turn = stops, lead, hold, turn

    def at(self, t: float) -> tuple[str, int, float]:
        """(phase, stop index, seconds left in the phase); phase is lead, hold, turn or done."""
        if t < self.lead:
            return "lead", 0, self.lead - t
        k, u = divmod(t - self.lead, self.hold + self.turn)
        k = int(k)
        if k >= self.stops or (k == self.stops - 1 and u >= self.hold):
            return "done", self.stops, 0.0
        return ("hold", k, self.hold - u) if u < self.hold else ("turn", k + 1, self.hold + self.turn - u)


class Recording:
    """Runs a Schedule, collecting raw frames per hold and giving the cues."""

    def __init__(self, sched: Schedule, now: float, cue=beep):
        self.sched, self.t0, self.cue = sched, now, cue
        self.frames: list[list[Frame]] = [[] for _ in range(sched.stops)]
        self._last = ("lead", None)

    def step(self, f: Frame | None, now: float) -> tuple[bool, str]:
        phase, k, left = self.sched.at(now - self.t0)
        tick = int(np.ceil(left)) if phase in ("lead", "turn") and left <= 3 else None
        if phase != self._last[0]:
            if phase == "hold":
                self.cue(1320, 0.35)
            elif phase in ("turn", "done"):
                self.cue(440, 0.35 if phase == "turn" else 0.9)
        elif tick is not None and tick != self._last[1]:
            self.cue(880, 0.08)
        self._last = (phase, tick)
        if phase == "hold" and f is not None:
            self.frames[k].append(f)
        msg = {"lead": f"starting in {left:.0f}s", "hold": f"HOLD STILL  {k + 1}/{self.sched.stops}",
               "turn": f"turn LEFT to stop {k + 1}/{self.sched.stops}  {left:.0f}s", "done": "done"}[phase]
        return phase == "done", msg


def save_stops(out: Path, intr: Intrinsics, empty: list[Frame], stops: list[list[Frame]], rot: int,
               head: bool = False, up=None, yield_to=None, **meta) -> Path:
    """Write a scan. ``yield_to`` is called before every frame, so that saving
    can pause while the next scan is being recorded."""
    w = SequenceWriter(out, intr, 1000.0, source="orbbec")
    ids = []
    for group in [empty, *stops]:
        ids.append([])
        for f in group:
            if yield_to is not None:
                yield_to()
            ids[-1].append(w.add(f.rgb, depth_raw=f.depth_mm, t=f.t - empty[0].t))
    K = len(stops)
    w.extra.update(meta, rotate_deg=rot * 90,
                   stops=dict(head=head, up=up, empty=ids[0], frames=ids[1:], yaw_deg=[360.0 * k / K for k in range(K)], down=DOWN[rot]))
    w.close()
    return Path(out)


# ------------------------------------------------------------------ facing


def facing(yaw_deg: float) -> str:
    """How to stand after turning ``yaw_deg`` to one's own left from facing the camera."""
    names = {0: "face the camera", 90: "right side to the camera", 180: "back to the camera",
             270: "left side to the camera"}
    y = yaw_deg % 360
    for a, text in names.items():
        if abs((y - a + 180) % 360 - 180) < 1:
            return text
    if y < 90 or y > 270:
        return f"front {'right' if y < 90 else 'left'} to the camera"
    return f"back {'right' if y < 180 else 'left'} to the camera"


# ------------------------------------------------------------------ live checks


@dataclass
class Check:
    key: str
    label: str
    ok: bool | None  # None: can't tell yet
    detail: str = ""
    fix: str = ""  # what to change, when not ok
    say: str = ""  # the same, spoken


@dataclass
class Limits:
    distance: tuple[float, float]  # metres to the front of the body
    far: float  # beyond this it isn't the subject
    pitch: tuple[float, float]  # degrees, + = looking up
    roll: float = 5.0


BODY = Limits(distance=(1.10, 1.55), far=2.1, pitch=(-10, 10))
HEAD = Limits(distance=(0.55, 0.82), far=1.25, pitch=(-45, 20))
STEP = 4  # checks look at every 4th pixel
MIN_COVERAGE = 0.80
MOVED_PX = 3.0
MOVED_DEG = 0.5
FEET_SLACK = 24  # pixels; the estimate of where the sole is isn't better than this
LEG_END = 6  # rows (of STEP pixels): a leg seen this close to the edge has its foot beyond it
TURN_ROOM = 20  # pixels to spare for a foot coming round: people also drift as they turn


def to_display(v: np.ndarray, rot: int) -> np.ndarray:
    """An image-plane vector (x right, y down) after np.rot90(image, rot)."""
    x, y = float(v[0]), float(v[1])
    for _ in range(rot % 4):
        x, y = y, -x
    return np.array([x, y])


def tilt(up, rot: int) -> tuple[float, float]:
    """(roll, pitch) in degrees. Roll > 0: upright things lean right in the
    picture, so the camera must turn clockwise. Pitch > 0: looking up."""
    d = to_display(np.asarray(up)[:2], rot)
    return float(np.degrees(np.arctan2(d[0], -d[1]))), float(np.degrees(np.arcsin(np.clip(up[2], -1, 1))))


def _heights(z: np.ndarray, intr: Intrinsics, up: np.ndarray, step: int) -> np.ndarray:
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32) * step
    return ((u - intr.cx) / intr.fx * up[0] + (v - intr.cy) / intr.fy * up[1] + up[2]) * z


def floor_height(z: np.ndarray, h: np.ndarray) -> float | None:
    """Height (relative to the camera) of the lowest big level layer."""
    q = h[(z > 0.3) & (z < 5) & (h < -0.25)]
    if len(q) < 0.02 * z.size:
        return None
    n, e = np.histogram(q, np.arange(-2.6, -0.2, 0.03))
    n = n + np.r_[n[1:], 0]  # layers of 6 cm
    big = np.nonzero(n > max(0.015 * z.size, 0.25 * n.max()))[0]
    if not len(big) or n[:big[0]].sum() > n[big[0]]:
        return None
    return float(e[big[0]] + 0.03)


def person_mask(z: np.ndarray, empty: np.ndarray | None, far: float, h=None, floor=None) -> np.ndarray:
    """The subject in a (subsampled) depth image in metres: nearer than the empty
    room, or without one, near things that aren't the floor. Largest piece only."""
    m = (z > 0.2) & (z < far)
    if empty is not None:
        m &= (empty > 0) & (z < empty - 0.05 * np.maximum(1, empty / 2))
    elif h is not None and floor is not None:
        m &= h > floor + 0.10
    if empty is None:  # furniture behind the subject would join up with them, or pass for them
        m &= z < min(far, 1.75)
        H, W = z.shape
        mid = np.zeros(z.shape, bool)
        mid[H // 3:2 * H // 3, W // 3:2 * W // 3] = True
        if (m & mid).sum() > 0.05 * mid.sum():
            m &= z < np.percentile(z[m & mid], 20) + 0.45
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros(z.shape, bool)
    k = 1 + st[1:, 4].argmax()
    if st[k, 4] <= 0.01 * z.size:
        return np.zeros(z.shape, bool)
    out = lab == k
    if empty is not None:  # dark clothes leave gaps that can cut the legs off from the rest
        d = np.median(z[out])
        for j in range(1, n):
            if j != k and st[j, 4] > 0.0005 * z.size and abs(np.median(z[lab == j]) - d) < 0.6:
                out |= lab == j
    return out


def depth_rows(z: np.ndarray, rot: int) -> tuple[int, int]:
    """First and last row of the upright picture that has depth. Registered depth
    covers less than the colour picture: about 40 pixels are missing at the bottom."""
    n = np.rot90(z > 0, rot).mean(1)
    ok = np.nonzero(n > 0.02)[0]
    if not len(ok):
        return 0, len(n) - 1
    # a blank ceiling has no depth either; only a narrow band is the sensor's edge
    edge = 0.06 * len(n)
    return int(ok[0]) if ok[0] < edge else 0, int(ok[-1]) if len(n) - 1 - ok[-1] < edge else len(n) - 1


@dataclass
class Feet:
    now: float  # pixels between the nearest sole and the lower edge of the depth picture; < 0: outside
    turning: float  # the least that is left when a foot comes round to the front


def feet_room(z: np.ndarray, m: np.ndarray, h: np.ndarray, floor: float, last_row: int, intr: Intrinsics,
              up: np.ndarray, rot: int) -> Feet | None:
    """Room below the feet. A sole can't be told from the floor it stands on, and
    a foot outside the picture can't be seen, so find where the floor is under the
    lower legs instead."""
    a = h - floor
    low = m & (a > 0.03) & (a < 0.35)
    if low.sum() < 8:
        return None
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32) * STEP
    P = np.dstack([(u - intr.cx) / intr.fx * z, (v - intr.cy) / intr.fy * z, z])
    n = np.asarray(up, np.float32) / np.linalg.norm(up)
    fwd = np.array([0, 0, 1], np.float32) - n[2] * n
    fwd /= np.linalg.norm(fwd)
    side = np.cross(fwd, n)
    size = np.rot90(z, rot).shape

    def room(ahead: np.ndarray, sideways: np.ndarray) -> np.ndarray:
        q = floor * n + ahead[:, None] * fwd + sideways[:, None] * side
        px = np.c_[q[:, 0] / q[:, 2] * intr.fx + intr.cx, q[:, 1] / q[:, 2] * intr.fy + intr.cy]
        d = to_display(np.array([1, 0]), rot)[1], to_display(np.array([0, 1]), rot)[1]
        row = px @ np.array(d) / STEP  # from the picture's top or bottom, whichever is at pixel 0
        return STEP * (last_row - (row if sum(d) > 0 else size[0] - 1 + row))

    ahead, sideways = P[low] @ fwd, P[low] @ side
    now = float(np.percentile(room(ahead, sideways), 2))
    # they turn about the middle of the body, a hand's breadth behind its visible surface
    trunk = m & (a > 0.8)
    if not trunk.any():
        return Feet(now, now)
    ca, cs = float(np.median(P[trunk] @ fwd)) + 0.10, float(np.median(P[trunk] @ side))
    reach = float(np.percentile(np.hypot(ahead - ca, sideways - cs), 95))
    return Feet(now, min(now, float(room(np.array([ca - reach]), np.array([cs]))[0])))


def coverage(z: np.ndarray, mask: np.ndarray) -> float:
    """Share of the subject's area that has depth (small gaps count as area)."""
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    return float((z[closed] > 0).mean()) if closed.any() else 0.0


class Background:
    """Trackable points of the empty room, to notice a camera that was nudged.
    Depth alone misses small sideways turns, and so does the accelerometer."""

    def __init__(self, f: Frame, empty: np.ndarray):
        self.gray, self.empty = self._gray(f.rgb), empty
        p = cv2.goodFeaturesToTrack(self.gray, 300, 0.01, 8)
        self.pts = np.zeros((0, 1, 2), np.float32) if p is None else p

    @staticmethod
    def _gray(rgb):
        g = cv2.cvtColor(rgb[::2, ::2], cv2.COLOR_RGB2GRAY)
        return cv2.createCLAHE(2.0, (8, 8)).apply(g)  # exposure changes when someone walks in

    def shift(self, f: Frame) -> float | None:
        """Median movement of the background in full-size pixels, or None if too little is visible."""
        if len(self.pts) < 15:
            return None
        g = self._gray(f.rgb)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, g, self.pts, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(g, self.gray, q, None, winSize=(21, 21), maxLevel=3)
        good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm((back - self.pts)[:, 0], axis=1) < 0.7)
        # leave out points now covered by the subject
        z = cv2.erode(np.where(f.depth_mm[::STEP, ::STEP] > 0, f.depth_mm[::STEP, ::STEP] / 1000, 9).astype(np.float32),
                      np.ones((9, 9), np.uint8))
        u, v = (self.pts[:, 0] * 2 / STEP).astype(int).T
        e = self.empty[np.minimum(v, z.shape[0] - 1), np.minimum(u, z.shape[1] - 1)]
        good &= ~((e > 0) & (z[np.minimum(v, z.shape[0] - 1), np.minimum(u, z.shape[1] - 1)] < e - 0.4))
        if good.sum() < 15:
            return None
        return 2 * float(np.median(np.linalg.norm((q - self.pts)[good, 0], axis=1)))


def setup_checks(depth_mm: np.ndarray, intr: Intrinsics, rot: int, head: bool, up=None,
                 empty: np.ndarray | None = None, empty_up=None, shift: float | None = None,
                 turning: bool = True) -> list[Check]:
    """``empty``: median empty-room depth in metres, already subsampled by STEP;
    ``shift``: ``Background.shift`` of this frame; ``turning``: a full turn is to
    follow, so leave room for the feet to come round."""
    lim = HEAD if head else BODY
    z = depth_mm[::STEP, ::STEP].astype(np.float32) / 1000
    out = []

    # camera level
    if up is None:
        out.append(Check("level", "Camera level", None, "no motion sensor"))
    else:
        roll, pitch = tilt(up, rot)
        fix = ""
        if abs(roll) > 45:
            fix = "Picture is sideways: press r"
        elif abs(roll) > lim.roll:
            fix = f"Turn the camera {'clockwise' if roll > 0 else 'anticlockwise'} {abs(roll):.0f}°"
        elif not lim.pitch[0] <= pitch <= lim.pitch[1]:
            fix = f"Tilt the camera {'down' if pitch > 0 else 'up'}"
        look = "level" if abs(pitch) < 2 else f"looking {'up' if pitch > 0 else 'down'} {abs(pitch):.0f}°"
        out.append(Check("level", "Camera level", not fix, f"{look}, leaning {abs(roll):.0f}°", fix))

    g = np.asarray(up if up is not None else [-c for c in DOWN[rot]], np.float32)
    h = _heights(z, intr, g, STEP)
    floor = floor_height(empty, _heights(empty, intr, g, STEP)) if empty is not None else floor_height(z, h)
    if not head:
        out.append(Check("floor", "Floor visible", floor is not None,
                         "" if floor is None else f"camera {-floor:.2f} m up",
                         "Tilt down or move back until the floor shows"))
    if empty is not None:
        turned = None if up is None or empty_up is None else float(np.degrees(np.arccos(np.clip(np.dot(up, empty_up), -1, 1))))
        known = [v < lim_ for v, lim_ in ((shift, MOVED_PX), (turned, MOVED_DEG)) if v is not None]
        ok = all(known) if known else None
        out.append(Check("still", "Camera not moved", ok, {True: "", False: "changed since the empty room", None: "can't tell"}[ok],
                         "Camera or room moved: press b to record the empty room again"))

    # the subject
    m = person_mask(z, empty, lim.far, h, floor)
    names = ("Distance", "Head and shoulders in view" if head else "Head and feet in view", "Depth coverage")
    if not m.any():
        where = "nobody close enough yet"
        out += [Check(k, n, None, where) for k, n in zip(("distance", "frame", "depth"), names)]
        return out
    d = float(np.median(z[m]))
    lo, hi = lim.distance
    near, target = d < lo, 0.65 if head else 1.3
    out.append(Check("distance", names[0], lo <= d <= hi, f"{d:.2f} m (aim for {target:g})",
                     f"{'Move back' if near else 'Come closer'} {100 * abs(d - target):.0f} cm",
                     "Move back a little" if near else "Come a little closer"))
    r = np.rot90(m, rot)
    ys, xs = np.nonzero(r)
    H, W = r.shape
    fix = say = ""
    first, last = depth_rows(z if empty is None else empty, rot)
    feet = None if head or floor is None else feet_room(z, m, h, floor, last, intr, g, rot)
    if ys.min() <= first + 0.01 * H:
        fix, say = "Top of the head is cut off: move back or raise the camera", "Your head is cut off. Move back"
    elif not head and (ys.max() >= last - LEG_END or (feet and feet.now < -FEET_SLACK)):
        fix, say = "Feet are cut off: tilt the camera down or move back", "Your feet are cut off. Move back"
    elif feet and turning and feet.turning < TURN_ROOM:
        fix = "Feet will be cut off as you turn: tilt the camera down or move back"
        say = "Your feet will be cut off when you turn. Move back a little"
    elif xs.min() <= 1 and xs.max() >= W - 2:
        fix, say = "Too wide for the picture: move back", "Move back"
    elif xs.min() <= 1 or xs.max() >= W - 2:
        # the picture isn't mirrored: its left is the right hand of someone facing the camera
        side = "left" if xs.min() <= 1 else "right"
        fix, say = f"Cut off at the {side} edge: move towards the centre line", f"Step to your {side}"
    out.append(Check("frame", names[1], not fix, "", fix, say))
    c = coverage(z, m)
    out.append(Check("depth", names[2], c >= MIN_COVERAGE, f"{100 * c:.0f}%",
                     "Gaps in the depth: avoid black or shiny clothes, and don't stand too close"))
    return out


# ------------------------------------------------------------------ quality


@dataclass
class StopQuality:
    frames: int
    motion_mm: float
    coverage: float
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


MAX_MOTION_MM = 15.0
MIN_FRAMES = 10


def median_depth(frames: list[Frame], step: int = STEP) -> np.ndarray:
    """Per-pixel median depth in metres; 0 where fewer than half the frames see anything."""
    s = np.stack([f.depth_mm[::step, ::step] for f in frames])
    n = (s > 0).sum(0)
    s = np.sort(np.where(s > 0, s, 65535), axis=0)  # invalid last
    med = np.take_along_axis(s, (np.maximum(n - 1, 0) // 2)[None], 0)[0]
    return np.where(2 * n >= len(frames), med, 0).astype(np.float32) / 1000


def stop_quality(frames: list[Frame], empty: np.ndarray, rot: int, head: bool, expected: int,
                 intr: Intrinsics | None = None, up=None) -> StopQuality:
    if len(frames) < MIN_FRAMES:
        return StopQuality(len(frames), 0.0, 0.0, ["too few frames"])
    lim = HEAD if head else BODY
    third = max(3, len(frames) // 3)
    a, z, b = (median_depth(x) for x in (frames[:third], frames, frames[-third:]))
    m = person_mask(z, empty, lim.far)
    if not m.any():
        return StopQuality(len(frames), 0.0, 0.0, ["nobody in view"])
    q = m & (a > 0) & (b > 0)
    # 75th percentile: an arm or the head moving is enough to matter
    motion = float(np.percentile(np.abs(a - b)[q], 75)) * 1000 if q.any() else 999.0
    cov = coverage(z, m)
    bad = []
    if len(frames) < 0.6 * expected:
        bad.append("dropped frames")
    if motion > MAX_MOTION_MM:
        bad.append("moved")
    if cov < MIN_COVERAGE:
        bad.append("gaps in depth")
    d = float(np.median(z[m]))
    if not lim.distance[0] - 0.15 <= d <= lim.distance[1] + 0.2:
        bad.append("too close" if d < lim.distance[0] else "too far")
    ys = np.nonzero(np.rot90(m, rot))[0]
    first, last = depth_rows(empty, rot)
    if ys.min() <= first:
        bad.append("head cut off")
    if not head and intr is not None:
        g = np.asarray(up if up is not None else [-c for c in DOWN[rot]], np.float32)
        floor = floor_height(empty, _heights(empty, intr, g, STEP))
        feet = None if floor is None else feet_room(z, m, _heights(z, intr, g, STEP), floor, last, intr, g, rot)
        # a foot on the floor blends into it, so a whole leg ends well above the edge
        if ys.max() >= last - LEG_END or (feet and feet.now < -FEET_SLACK):
            bad.append("feet cut off")
    return StopQuality(len(frames), round(motion, 1), round(cov, 3), bad)


def empty_problem(frames: list[Frame], expected: int) -> str:
    """Why an empty-room recording can't be used, or ''."""
    if len(frames) < MIN_FRAMES:
        return "Too few frames from the camera"
    third = max(3, len(frames) // 3)
    a, b = median_depth(frames[:third]), median_depth(frames[-third:])
    both = (a > 0) & (b > 0) & (a < 4)
    if both.sum() < 0.1 * both.size:
        return "The camera sees almost no depth"
    if (np.abs(a - b)[both] > 0.08 * np.maximum(1, a[both])).mean() > 0.01:
        return "Something moved in the empty room"
    return ""


# ------------------------------------------------------------------ session


def clean_name(s: str) -> str:
    """A safe folder name."""
    return re.sub(r"[^\w-]+", "-", s.strip()).strip("-_")[:40]


@dataclass
class Status:
    """Everything the screen shows."""

    stage: str  # framing, empty, ready, scan, review
    head: bool
    name: str
    naming: str | None  # text being typed, or None
    note: str
    checks: list[Check]
    phase: str = ""  # while recording: lead, hold, turn
    left: float = 0.0
    waiting: str = ""  # why the countdown is paused
    stop: int = 0  # the stop being held or turned to
    done: tuple[int, ...] = ()
    stops: int = 8
    quality: list[StopQuality] | None = None
    saving: str = ""
    saved: tuple[str, ...] = ()
    voice: bool = False


def _thread(fn):
    t = threading.Thread(target=fn)
    t.start()
    return t


class Session:
    MAX_WAIT = 15.0  # longest the countdown waits for someone to get into place

    def __init__(self, intr: Intrinsics, rot: int = 1, head: bool = False, name: str | None = None,
                 scans: Path = Path("scans"), stops: int = 8, lead: float = 10.0, hold: float = 2.0, turn: float = 6.0,
                 preset: str | None = None, cue=beep, voice=None, spawn=_thread, log=print, fps: float = 30.0):
        self.intr, self.rot, self.head, self.scans = intr, rot, head, Path(scans)
        self._name, self._began_head = clean_name(name or ""), head
        self.stops, self.lead, self.hold, self.turn, self.preset, self.fps = stops, lead, hold, turn, preset, fps
        self.cue, self.voice, self.log, self._spawn = cue, voice, log, spawn
        self.lock = threading.RLock()
        self.stage, self.note, self.naming = "framing", "", None
        self.checks: list[Check] = []
        self.up = None  # latest accelerometer reading
        self.empty: list[Frame] = []
        self.empty_small: np.ndarray | None = None
        self.empty_up = None
        self.background: Background | None = None
        self.rec: Recording | None = None
        self._todo: list[int] = []  # stop number of each hold being recorded
        self._takes: list[list[Frame]] = []  # frames of the last scan
        self._empty_no = 0
        self._scan_no = 0  # ignores results of background work for an older scan
        self._phase = ("", 0)
        self._last_now = 0.0
        self._waited = self._hint_at = 0.0
        self._waiting = ""
        self._force = False
        self.quality: list[StopQuality] | None = None
        self.saving = 0
        self.saved: list[str] = []
        self.jobs: list = []

    # -------------------------------------------------------------- helpers
    @property
    def name(self) -> str:
        """Switching to a close-up mid-session adds "-head", so the two can be told apart."""
        if not self._name:
            return "head" if self.head else "scan"
        return self._name + ("-head" if self.head and not self._began_head else "")

    @property
    def recording(self) -> bool:
        return self.rec is not None

    @property
    def holding(self) -> bool:
        """True while frames are being kept: other work should wait."""
        return self.rec is not None and self._phase[0] == "hold"

    @property
    def capturing(self) -> bool:
        """True from the first hold to the end of a recording."""
        return self.rec is not None and self._phase[0] in ("hold", "turn")

    def _say(self, text: str, delay: float = 0.0):
        if self.voice is not None:
            self.voice.say(text, delay)

    def tell(self, note: str, log: bool = True):
        self.note = note
        if log and note:
            self.log(note)

    def bad_stops(self) -> list[int]:
        return [k for k, q in enumerate(self.quality or []) if not q.ok]

    def status(self) -> Status:
        with self.lock:
            phase, k, left = self.rec.sched.at(self._last_now - self.rec.t0) if self.rec else ("", 0, 0.0)
            todo = self._todo if self.stage == "scan" else []
            return Status(self.stage, self.head, self.name, self.naming, self.note, list(self.checks), phase, left,
                          self._waiting, todo[min(k, len(todo) - 1)] if todo else 0,
                          tuple(i for i in range(self.stops) if i not in todo or todo.index(i) < k) if todo else (),
                          self.stops, self.quality, f"{self.saving}" if self.saving else "", tuple(self.saved),
                          bool(self.voice is not None and self.voice.enabled))

    # -------------------------------------------------------------- recording
    def _start(self, stage: str, todo: list[int], now: float):
        self.stage, self._todo, self.note = stage, todo, ""
        self.rec = Recording(Schedule(len(todo), self.lead, self.hold, self.turn if stage == "scan" else 0.0), now, self.cue)
        self._phase, self._waited, self._hint_at, self._waiting, self._last_now = ("lead", 0), 0.0, 0.0, "", now
        self._force = False
        if stage == "empty":
            self._say("Leave the picture, and take nothing with you that belongs in it.")
        else:
            self._say(f"{'Sit' if self.head else 'Stand'} in place, and {facing(360 * todo[0] / self.stops)}.")

    def _position_problem(self) -> Check | None:
        return next((c for c in self.checks if c.key in ("distance", "frame") and c.ok is not True), None)

    def _wait_for_subject(self, now: float, dt: float):
        """Hold the countdown at 3 until the subject is in place (for a while)."""
        self._waiting = ""
        _, _, left = self.rec.sched.at(now - self.rec.t0)
        c = self._position_problem()
        if self.stage != "scan" or c is None or not self.checks:
            return
        if now - self.rec.t0 > min(4.0, self.lead / 2) and now - self._hint_at > 4.0 and c.say:
            self._hint_at = now
            # left and right only hold for someone facing the camera
            self._say("Move towards the middle" if self._todo[0] and c.say.startswith("Step") else c.say)
        if left <= 3.2 and self._waited < self.MAX_WAIT:
            self.rec.t0 += dt
            self._waited += dt
            self._waiting = c.fix if c.ok is False else "Waiting for you to get into place"

    def on_frame(self, f: Frame | None, now: float):
        """Called for every camera frame (or None on a timeout)."""
        with self.lock:
            dt, self._last_now = now - self._last_now, now
            if self.rec is None:
                return
            if self._phase[0] == "lead":
                self._wait_for_subject(now, dt)
            done, _ = self.rec.step(f, now)
            phase, k, _ = self.rec.sched.at(now - self.rec.t0)
            if (phase, k) != self._phase:
                self._phase, self._waiting = (phase, k), ""
                if phase == "turn" and self.turn >= 4:
                    yaw = 360 * self._todo[k] / self.stops
                    self._say(f"Turn left. {facing(yaw).capitalize()}." if yaw % 90 < 1 else "Turn left.", 0.45)
            if done:
                frames, self.rec = self.rec.frames, None
                (self._empty_done if self.stage == "empty" else self._scan_done)(frames)

    def _empty_done(self, frames: list[list[Frame]]):
        why = empty_problem(frames[0], int(self.hold * self.fps))
        if why:
            self.stage = "ready" if self.empty else "framing"
            self.tell(f"{why}. Press b to record the empty room again")
            self._say(f"{why}. Please do the empty room again.", 1.0)
            return
        self.empty, self.empty_small, self.empty_up = frames[0], median_depth(frames[0]), self.up
        self.background = Background(frames[0][-1], self.empty_small)
        self.stage, self.quality, self._takes, self.checks = "ready", None, [], []
        self._empty_no += 1
        self._scan_no += 1
        self.tell("empty room recorded; space starts the scan")
        self._say("Empty room recorded.", 1.0)
        if not self.head:
            no, full = self._empty_no, frames[0][:: max(1, len(frames[0]) // 15)]
            self.jobs.append(self._spawn(lambda: self._verify_floor(no, full)))

    def _verify_floor(self, no: int, frames: list[Frame]):
        """Run the reconstruction's own floor search now, not after everyone has left."""
        from .stops import find_floor

        try:
            find_floor(median_depth(frames, 1), self.intr, np.array(DOWN[self.rot], float))
        except RuntimeError:
            with self.lock:
                if no == self._empty_no:  # useless for a body scan, so stop one that has begun
                    self.rec, self._waiting = None, ""
                    self._clear_empty()
                    self.tell("No floor found in the empty room. Show more floor, then press b")
                    self._say("The floor is not visible. Stopped.")

    def _scan_done(self, frames: list[list[Frame]]):
        takes = list(self._takes) if len(self._todo) < self.stops else [[] for _ in range(self.stops)]
        for k, fr in zip(self._todo, frames):
            takes[k] = fr
        redone = len(self._todo) < self.stops
        self.stage, self.quality, self._takes = "review", None, takes
        self._scan_no += 1
        self.saving += 1
        no, out = self._scan_no, self.scans / f"{self.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        while out.exists():
            out = out.with_name(out.name + "b")
        meta = dict(preset=self.preset, head=self.head, up=self.empty_up)
        if redone and self.saved:
            meta["redo_of"] = Path(self.saved[-1]).name
        args = (out, self.intr, self.empty, takes, self.rot)
        small, rot, head = self.empty_small, self.rot, self.head
        self.tell(f"saving {out} ...")
        self.jobs.append(self._spawn(lambda: self._finish(no, args, meta, small, rot, head)))

    def _finish(self, no: int, args: tuple, meta: dict, small: np.ndarray, rot: int, head: bool):
        """Background: check each stop, tell the subject, then write the files."""
        out, takes = args[0], args[3]
        try:
            q = [stop_quality(x, small, rot, head, int(self.hold * self.fps), self.intr, meta["up"]) for x in takes]
            meta["quality"] = [asdict(x) for x in q]
            with self.lock:
                if no == self._scan_no:
                    self.quality = q
                    bad = [str(k + 1) for k in self.bad_stops()]
                    if not bad:
                        self._takes = []  # over 2 GB, only needed for a redo
                        self._say("Done. All stops look good.", 0.8)
                    else:
                        which = f"Stop {bad[0]} looks" if len(bad) == 1 else f"Stops {', '.join(bad[:-1])} and {bad[-1]} look"
                        feet = any("feet cut off" in q[k].problems for k in self.bad_stops())
                        self._say(f"Done, but not finished. {which} bad. Press D to redo"
                                  + (", and stand further back." if feet else "."), 0.8)
        except Exception as e:  # never lose a scan to its own check
            self.log(f"quality check failed: {e}")
        try:
            short = [str(k + 1) for k, x in enumerate(takes) if len(x) < MIN_FRAMES]
            if short:  # can't be reconstructed; a redo fills the gaps and saves then
                with self.lock:
                    self.tell(f"NOT SAVED: too few frames at stop {', '.join(short)}. Press d to redo")
                return
            save_stops(*args, yield_to=self._yield, **meta)
            with self.lock:
                self.saved.append(str(out))
                self.tell(f"saved {out}")
        except Exception as e:
            with self.lock:
                self.tell(f"SAVE FAILED: {e}")
                self._say("Saving failed.")
        finally:
            with self.lock:
                self.saving -= 1

    def _yield(self):
        while self.holding:
            time.sleep(0.05)

    # -------------------------------------------------------------- keys
    def key(self, ch: str, now: float) -> bool:
        """Handle a key: a character, or 'enter', 'esc', 'backspace'. True if it was used."""
        with self.lock:
            if self.naming is not None:
                if ch == "enter":
                    self._name, self.naming = clean_name(self.naming), None
                    self.tell(f"scans are now called {self.name}", log=False)
                elif ch == "esc":
                    self.naming = None
                elif ch == "backspace":
                    self.naming = self.naming[:-1]
                elif len(ch) == 1 and ch.isprintable() and len(self.naming) < 40:
                    self.naming += ch
                return True
            if self.rec is not None:
                if ch in (" ", "esc"):
                    empty = self.stage == "empty"
                    self.rec, self._waiting = None, ""
                    self.stage = ("ready" if self.empty else "framing") if empty or not self.quality else "review"
                    self.tell("aborted")
                    self._say("Stopped.")
                    return True
                return ch != "q"  # nothing else may change mid-recording
            if ch == "b":
                self._start("empty", [0], now)
            elif ch == " ":
                self._begin_scan(list(range(self.stops)), now)
            elif ch == "d" and self.stage == "review" and self.bad_stops():
                self._begin_scan(self.bad_stops(), now)
            elif ch == "n":
                self.naming = self._name
            elif ch == "h":
                self.head = not self.head
                self._forget("Close-up of head and neck" if self.head else "Whole body")
            elif ch == "r":
                self.rot = (self.rot + 1) % 4
                self._forget("Rotated")
            elif ch == "v" and self.voice is not None and self.voice.available:
                self.voice.enabled = not self.voice.enabled
            else:
                return False
            return True

    def _forget(self, note: str):
        had = bool(self.empty)
        self._clear_empty()
        self.tell(note + (": record the empty room again" if had else ""), log=False)

    def _clear_empty(self):
        self.empty, self.empty_small, self.empty_up, self.background = [], None, None, None
        self.checks, self._takes, self.quality, self.stage = [], [], None, "framing"
        self._empty_no += 1
        self._scan_no += 1

    def close(self):
        """Stop recording and wait until everything is saved."""
        with self.lock:
            self.rec = None
        for j in self.jobs:
            if j is not None:
                j.join()

    def _begin_scan(self, todo: list[int], now: float):
        if not self.empty:
            self.tell("record the empty room first (b)")
            self._say("Record the empty room first.")
            return
        moved = next((c for c in self.checks if c.key == "still" and c.ok is False), None)
        if moved and not self._force:
            self._force = True
            self.tell("The camera or room moved. Press b for a new empty room, or the same key again to scan anyway")
            self._say("The camera moved. Record the empty room again.")
            return
        self._start("scan", todo, now)
        if len(todo) == self.stops:
            self._takes, self.quality = [], None
            self._scan_no += 1

    # -------------------------------------------------------------- live checks
    def update_checks(self, f: Frame, up=None):
        """Recompute the setup checks (call a few times a second, from any thread)."""
        with self.lock:
            self.up = up
            args = (self.intr, self.rot, self.head, up, self.empty_small, self.empty_up)
            bg = self.background
            turning = not (self.stage == "scan" and len(self._todo) < self.stops) and self.stage != "review"
            tag = (self.rot, self.head, id(bg))
        checks = setup_checks(f.depth_mm, *args, shift=bg.shift(f) if bg is not None else None, turning=turning)
        with self.lock:
            if tag == (self.rot, self.head, id(self.background)):
                self.checks = checks
                if self._force and all(c.ok is not False for c in checks if c.key == "still"):
                    self._force = False
