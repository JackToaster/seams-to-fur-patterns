"""Guided scans with a camera fixed on a tripod: framing, empty room, scan, saved.

This module has the camera and the window. ``session.py`` decides what happens,
``screen.py`` draws it and ``cues.py`` makes the sounds. Three threads: one only
reads the camera and feeds the session, so drawing can't cost frames; one runs
the setup checks; the main one draws and takes keys.

The camera is expected to be mounted sideways (portrait), so the picture is
rotated for display. Only the display is rotated; saved frames are raw.

High tone = hold still, low tone = turn to your LEFT to the next stop; the same
is spoken if a local speech program is installed. Everything lands in one
``seq.Sequence`` that ``bodyscan reconstruct-stops`` reads (see ``stops.py``).

Keys: b record empty room | space scan / stop | d redo the bad stops
      n name | h body or head close-up | v voice on/off | r rotate 90 deg
      m colour/blend/depth | s snapshot | f full screen
      q quit | esc stop a recording, otherwise quit

With ``head`` the recording is marked as a close-up of head and neck, for
``bodyscan reconstruct-stops BODY OUT --head CLOSEUP``. The floor needn't be in
view: the accelerometer gives the vertical.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .capture import _color_to_rgb, _configure, _ob, open_device
from .cues import Voice, beep
from .screen import H, W, draw
from .seq import Intrinsics, SequenceWriter
from .session import DOWN, Frame, Recording, Schedule, Session, save_stops  # noqa: F401 (also imported from here)

MODES = ("blend", "colour", "depth")
KEYS = {13: "enter", 10: "enter", 27: "esc", 8: "backspace", 127: "backspace"}


class Camera:
    """Undistorted colour + registered depth from the first Orbbec device."""

    def __init__(self, width=1280, height=800, fps=30, preset: str | None = "High Accuracy", log=print):
        ob = _ob()
        try:
            self.dev = open_device()
        except RuntimeError as e:
            if "Return Code: -6" in str(e):  # libusb: busy
                raise RuntimeError("the camera is in use by another program; close that first") from e
            raise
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


class Feed:
    """Reads the camera on its own thread and hands every frame to the session."""

    def __init__(self, cam, session: Session, log=print):
        self.cam, self.session, self.log = cam, session, log
        self.latest: Frame | None = None
        self.latest_at = time.monotonic()
        self.fps = 0.0
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=t, daemon=True) for t in (self._capture, self._check)]

    def start(self):
        for t in self._threads:
            t.start()

    def _capture(self):
        n, t0, logged = 0, time.monotonic(), time.monotonic()
        try:
            while not self._stop.is_set():
                f = self.cam.read()
                now = time.monotonic()
                self.session.on_frame(f, now)
                if f is not None:
                    self.latest, self.latest_at = f, now
                    n += 1
                if now - t0 >= 1:
                    self.fps, n, t0 = n / (now - t0), 0, now
                    if now - logged > 5:
                        logged = now
                        self.log(f"{self.fps:.0f} fps")
        except Exception as e:
            self.error = e

    def _check(self):
        failed = ""
        while not self._stop.wait(0.3):
            f = self.latest
            if f is None or self.session.capturing:
                continue
            try:
                self.session.update_checks(f, self.cam.up())
            except Exception as e:  # the checks only advise
                if str(e) != failed:
                    failed = str(e)
                    self.log(f"setup checks failed: {e}")

    def stop(self):
        self._stop.set()
        for t in self._threads:
            if t.ident is not None:
                t.join(3)


def snapshot(f: Frame, out: Path, intr: Intrinsics, rot: int, preset) -> Path:
    w = SequenceWriter(out, intr, 1000.0, source="orbbec", rotate_deg=rot * 90, preset=preset)
    w.add(f.rgb, depth_raw=f.depth_mm, t=0.0)
    w.close()
    return out


def view(rotate: int = 90, preset: str | None = "High Accuracy", snapshots: Path = Path("scans/framing"),
         seconds: float = 0.0, scans: Path = Path("scans"), name: str | None = None, head: bool = False, stops: int = 8, lead: float = 10.0,
         hold: float = 2.0, turn: float = 6.0, voice: bool = True, fullscreen: bool = False, log=print, cam=None) -> None:
    cam = cam or Camera(preset=preset, log=log)
    intr = cam.intrinsics
    log(f"streaming {intr.width}x{intr.height}, fx {intr.fx:.1f} fy {intr.fy:.1f}")
    speech = Voice()
    speech.enabled = speech.available and voice
    s = Session(intr, (rotate // 90) % 4, head, name, scans, stops, lead, hold, turn, cam.preset, beep, speech, log=log)
    feed = Feed(cam, s, log)
    mode, scale, win = 0, 1.0, "bodyscan view"

    def set_full():
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(win, W, H)
        if fullscreen:
            set_full()
        feed.start()
        t0 = time.monotonic()
        while not seconds or time.monotonic() - t0 < seconds:
            if feed.error is not None:
                raise RuntimeError(f"the camera stopped: {feed.error}") from feed.error
            began = time.monotonic()
            f = feed.latest
            cv2.imshow(win, draw(s.status(), f, s.rot, MODES[mode], scale, feed.fps, began - feed.latest_at > 2))
            # leave the processor to the camera thread: 10 pictures a second while recording, else 20
            wait = (0.1 if s.recording else 0.05) - (time.monotonic() - began)
            code = cv2.waitKey(max(5, int(1000 * wait)))
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            _, _, w, h = cv2.getWindowImageRect(win)
            if w > 0 and h > 0:
                scale = float(np.clip(round(min(w / W, h / H), 1), 0.5, 1.5))  # Qt enlarges beyond that
            if code < 0:
                continue
            key = KEYS.get(code & 0xFF, chr(code & 0xFF))
            if s.naming is None:
                key = key.lower()
            if s.key(key, time.monotonic()):
                continue
            if key in ("q", "esc"):
                break
            if key == "m":
                mode = (mode + 1) % len(MODES)
            elif key == "f":
                fullscreen = not fullscreen
                set_full()
            elif key == "s" and f is not None:
                s.tell(f"saved {snapshot(f, Path(snapshots) / time.strftime('%Y%m%d-%H%M%S'), intr, s.rot, cam.preset)}")
    finally:
        feed.stop()
        cam.close()
        cv2.destroyAllWindows()
        if s.saving:
            log("finishing the save ...")
        s.close()
        speech.close()
