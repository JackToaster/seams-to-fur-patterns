"""Live viewer for a camera fixed on a tripod: framing, then the scan itself.

The camera is expected to be mounted sideways (portrait), so the picture is
rotated for display. Only the display is rotated; saved frames are raw.

A scan needs the empty room first (b), then the subject (space). Both start
after a countdown. During a scan: high tone = hold still, low tone = turn to
your LEFT to the next stop. Everything lands in one ``seq.Sequence`` that
``bodyscan reconstruct-stops`` reads (see ``stops.py``).

Keys: r rotate 90 deg | m colour/blend/depth | s snapshot
      b record empty room | space scan / abort | q or esc quit

With ``head`` the same recording is marked as a close-up of head and neck, for
``bodyscan reconstruct-stops BODY OUT --head CLOSEUP``. The floor needn't be in
view: the accelerometer gives the vertical.
"""

from __future__ import annotations

import io
import queue
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import _color_to_rgb, _configure, _ob, open_device
from .seq import Intrinsics, SequenceWriter

# camera-frame direction of gravity for each display rotation (np.rot90 k)
DOWN = {0: (0, 1, 0), 1: (-1, 0, 0), 2: (0, -1, 0), 3: (1, 0, 0)}
MODES = ("blend", "colour", "depth")


@dataclass
class Frame:
    rgb: np.ndarray
    depth_mm: np.ndarray  # registered to colour, 0 = invalid
    t: float


class Camera:
    """Undistorted colour + registered depth from the first Orbbec device."""

    def __init__(self, width=1280, height=800, fps=30, preset: str | None = "High Accuracy", log=print):
        ob = _ob()
        self.dev = open_device()
        self.preset = preset
        if preset:
            try:
                self.dev.load_preset(preset)
                time.sleep(1.5)
            except Exception as e:
                log(f"could not load preset {preset!r} ({e}); using the current one")
        self.pipe = ob.Pipeline(self.dev)
        try:
            self.pipe.enable_frame_sync()
        except Exception:
            pass
        cfg, self.align, prof = _configure(self.pipe, width, height, fps)
        self.pipe.start(cfg)
        i, d = prof.get_intrinsic(), prof.get_distortion()
        W, H = prof.get_width(), prof.get_height()
        K = np.array([[i.fx, 0, i.cx], [0, i.fy, i.cy], [0, 0, 1]])
        D = np.array([d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6])
        self._map = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
        self.intrinsics = Intrinsics(W, H, float(i.fx), float(i.fy), float(i.cx), float(i.cy))
        self._accel: list = []
        self._imu = None
        try:
            c = ob.Config()
            c.enable_accel_stream()
            self._imu = ob.Pipeline(self.dev)
            self._imu.start(c)
        except Exception as e:
            self._imu = None
            log(f"no accelerometer ({e})")

    def up(self) -> list[float] | None:
        """Unit vector against gravity in the camera frame (camera at rest).
        The IMU axes are parallel to the colour camera's to within 0.3 deg."""
        if self._imu is None:
            return None
        for _ in range(50):
            fs = self._imu.wait_for_frames(20)
            f = fs.get_frame(_ob().OBFrameType.ACCEL_FRAME) if fs is not None else None
            if f is not None:
                a = f.as_accel_frame()
                self._accel = [*self._accel[-49:], (a.get_x(), a.get_y(), a.get_z())]
        if not self._accel:
            return None
        g = np.mean(self._accel, 0)
        return (g / np.linalg.norm(g)).tolist()

    def read(self, timeout_ms=1000) -> Frame | None:
        fs = self.pipe.wait_for_frames(timeout_ms)
        if fs is None:
            return None
        if self.align is not None:
            fs = self.align.process(fs)
            if fs is None:
                return None
            fs = fs.as_frame_set()
        cf, df = fs.get_color_frame(), fs.get_depth_frame()
        if cf is None or df is None:
            return None
        rgb = _color_to_rgb(cf)
        if rgb is None:
            return None
        d = np.frombuffer(df.get_data(), np.uint16).reshape(df.get_height(), df.get_width())
        scale = df.get_depth_scale()  # mm per unit
        if scale != 1.0:
            d = np.round(d.astype(np.float32) * scale).astype(np.uint16)
        return Frame(cv2.remap(rgb, *self._map, cv2.INTER_LINEAR),
                     cv2.remap(d, *self._map, cv2.INTER_NEAREST), df.get_timestamp_us() * 1e-6)

    def close(self):
        if self._imu is not None:
            self._imu.stop()
        self.pipe.stop()


def beep(freq: float, seconds: float = 0.15) -> None:
    """Play a tone without blocking; silently does nothing without a player."""
    player = next((p for p in ("pw-play", "paplay", "aplay") if shutil.which(p)), None)
    if player is None:
        return
    rate = 44100
    t = np.arange(int(rate * seconds)) / rate
    env = np.minimum(1, np.minimum(t, seconds - t) / 0.01)
    pcm = (0.5 * 32767 * env * np.sin(2 * np.pi * freq * t)).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(pcm.tobytes())

    def play():
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(buf.getvalue())
            f.flush()
            subprocess.run([player, f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    threading.Thread(target=play, daemon=True).start()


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
               head: bool = False, up=None, **meta) -> Path:
    w = SequenceWriter(out, intr, 1000.0, source="orbbec")
    ids = []
    for group in [empty, *stops]:
        ids.append([w.add(f.rgb, depth_raw=f.depth_mm, t=f.t - empty[0].t) for f in group])
    K = len(stops)
    w.extra.update(meta, rotate_deg=rot * 90,
                   stops=dict(head=head, up=up, empty=ids[0], frames=ids[1:], yaw_deg=[360.0 * k / K for k in range(K)], down=DOWN[rot]))
    w.close()
    return Path(out)


def framing_stats(depth_mm: np.ndarray, intr: Intrinsics, portrait: bool) -> dict:
    """Distance at the image centre, the height visible at that distance, and
    how much of the central region has depth."""
    H, W = depth_mm.shape
    c = depth_mm[H * 2 // 5:H * 3 // 5, W * 2 // 5:W * 3 // 5]
    ok = c > 0
    z = float(np.median(c[ok])) / 1000 if ok.any() else float("nan")
    tall = z * (W / intr.fx if portrait else H / intr.fy)
    wide = z * (H / intr.fy if portrait else W / intr.fx)
    return dict(distance=z, tall=tall, wide=wide, valid=float(ok.mean()))


def render(f: Frame, intr: Intrinsics, rot: int, mode: str, note: str = "", max_h: int = 1000,
           near_far=(500, 3000)) -> np.ndarray:
    bgr = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR)
    # near = red, so a person separates clearly from the wall
    near, far = near_far
    x = np.clip((far - f.depth_mm.astype(np.float32)) / (far - near) * 255, 0, 255).astype(np.uint8)
    dv = cv2.applyColorMap(x, cv2.COLORMAP_TURBO)
    dv[f.depth_mm == 0] = 0
    vis = {"colour": bgr, "depth": dv}.get(mode)
    if vis is None:
        vis = cv2.addWeighted(bgr, 0.65, dv, 0.35, 0)
    vis = np.ascontiguousarray(np.rot90(vis, rot))
    s = max_h / vis.shape[0] if rot % 2 else min(1.0, 1280 / vis.shape[1])
    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = vis.shape[:2]
    # keep head and feet inside the 5% lines, the body on the centre line
    for y in (int(0.05 * h), int(0.95 * h)):
        cv2.line(vis, (0, y), (w, y), (0, 255, 255), 1)
    cv2.line(vis, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
    st = framing_stats(f.depth_mm, intr, bool(rot % 2))
    lines = [f"centre {st['distance']:.2f} m   sees {st['tall']:.2f} m tall x {st['wide']:.2f} m wide",
             f"centre depth {100 * st['valid']:.0f}%   [{mode}]  r m s b space q", note]
    for j, text in enumerate(lines):
        for col, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(vis, text, (10, int(0.05 * h) + 24 + 24 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, th, cv2.LINE_AA)
    return vis


def view(rotate: int = 90, preset: str | None = "High Accuracy", snapshots: Path = Path("scans/framing"),
         seconds: float = 0.0, scans: Path = Path("scans"), name: str | None = None, head: bool = False, stops: int = 8, lead: float = 10.0,
         hold: float = 2.0, turn: float = 6.0, log=print, cam=None) -> None:
    name = name or ("head" if head else "scan")
    cam = cam or Camera(preset=preset, log=log)
    intr = cam.intrinsics
    log(f"streaming {intr.width}x{intr.height}, fx {intr.fx:.1f} fy {intr.fy:.1f}")
    rot, mode, note = (rotate // 90) % 4, 0, ""
    win = "bodyscan view"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t0 = last = time.monotonic()
    n = 0
    empty: list[Frame] = []
    empty_rot = rot
    rec: Recording | None = None
    rec_empty = False
    up = None
    saved: queue.Queue = queue.Queue()
    savers: list[threading.Thread] = []

    def save(*args, **kw):
        try:
            p = save_stops(*args, **kw)
            saved.put(f"saved {p}")
        except Exception as e:
            saved.put(f"SAVE FAILED: {e}")

    try:
        while not seconds or time.monotonic() - t0 < seconds:
            f = cam.read()
            if rec is not None:
                done, note = rec.step(f, time.monotonic())
                if done:
                    counts = [len(x) for x in rec.frames]
                    if min(counts) < 10:
                        note = f"too few frames {counts}; try again"
                    elif rec_empty:
                        up = cam.up()
                        empty, empty_rot, note = rec.frames[0], rot, "empty room recorded; space starts the scan"
                    else:
                        out = Path(scans) / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
                        th = threading.Thread(target=save, args=(out, intr, empty, rec.frames, rot),
                                              kwargs=dict(preset=cam.preset, head=head, up=up))
                        th.start()
                        savers.append(th)
                        note = f"saving {out} ..."
                    log(note)
                    rec = None
            while not saved.empty():
                note = saved.get()
                log(note)
            if f is not None:
                n += 1
                cv2.imshow(win, render(f, intr, rot, MODES[mode], note,
                                       near_far=(350, 1500) if head else (500, 3000)))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" ") and rec is not None:
                rec, note = None, "aborted"
            elif rec is not None:
                pass  # nothing else may change mid-recording
            elif key == ord("b"):
                rec, rec_empty = Recording(Schedule(1, lead, hold, 0.0), time.monotonic()), True
            elif key == ord(" "):
                if not empty or empty_rot != rot:
                    note = "record the empty room first (b)"
                else:
                    rec, rec_empty = Recording(Schedule(stops, lead, hold, turn), time.monotonic()), False
            elif key == ord("r"):
                rot = (rot + 1) % 4
            elif key == ord("m"):
                mode = (mode + 1) % len(MODES)
            elif key == ord("s") and f is not None:
                out = Path(snapshots) / time.strftime("%Y%m%d-%H%M%S")
                w = SequenceWriter(out, intr, 1000.0, source="orbbec", rotate_deg=rot * 90, preset=cam.preset)
                w.add(f.rgb, depth_raw=f.depth_mm, t=0.0)
                w.close()
                note = f"saved {out}"
                log(note)
            now = time.monotonic()
            if f is not None and now - last > 5:
                st = framing_stats(f.depth_mm, intr, bool(rot % 2))
                log(f"{n / (now - last):.0f} fps  rotation {rot * 90}  " + "  ".join(f"{k} {v:.2f}" for k, v in st.items()))
                last, n = now, 0
    finally:
        cam.close()
        cv2.destroyAllWindows()
        for th in savers:
            th.join()
        while not saved.empty():
            log(saved.get())
