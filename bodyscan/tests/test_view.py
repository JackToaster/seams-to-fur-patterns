"""The guided capture session, driven by a fake camera and a fake clock."""

import threading
import time

import cv2
import numpy as np
import pytest

from bodyscan import view as view_mod
from bodyscan.screen import draw
from bodyscan.seq import Intrinsics, Sequence
from bodyscan.session import (Background, Frame, Session, clean_name, facing, median_depth, setup_checks,
                              stop_quality, tilt)

INTR = Intrinsics(640, 400, 305.7, 305.7, 319.5, 199.5)
UP = [1.0, 0.0, 0.0]  # mounted sideways: image +x is up
TEXTURE = cv2.resize(np.random.default_rng(0).integers(0, 255, (50, 80, 3), np.uint8), (640, 400), interpolation=cv2.INTER_CUBIC)


def scene(person=None, side=0.0, top=0.65, t=0.0, floor=True, pan=0) -> Frame:
    """A wall 3 m away and a floor 1.1 m below the camera; ``person`` is a slab at that distance."""
    v, u = np.mgrid[0:400, 0:640].astype(np.float32)
    h, s = (u - INTR.cx) / INTR.fx, (v - INTR.cy) / INTR.fy
    z = np.full(h.shape, 3.0, np.float32)
    if floor:
        z = np.where(h < 0, np.minimum(z, -1.1 / np.minimum(h, -1e-3)), z)
    rgb = TEXTURE.copy()
    if pan:
        z, rgb = np.roll(z, pan, 0), np.roll(rgb, pan, 0)
    if person:
        m = (h * person > -1.08) & (h * person < top) & (np.abs(s * person - side) < 0.22)
        z = np.where(m, person, z)
        rgb[m] = 200
    return Frame(rgb, (z * 1000).astype(np.uint16), t)


def failing(checks):
    return {c.key for c in checks if c.ok is False}


def checks(f, head=False, up=UP, empty=False, shift=None):
    return setup_checks(f.depth_mm, INTR, 1, head, up, median_depth([scene()]) if empty else None, UP if empty else None, shift)


@pytest.mark.parametrize("empty", [False, True])
def test_setup_checks_name_the_problem(empty):
    assert not failing(checks(scene(1.3), empty=empty))
    assert failing(checks(scene(1.65), empty=empty)) == {"distance"}
    assert "frame" in failing(checks(scene(1.3, top=2), empty=empty))
    edge = next(c for c in checks(scene(1.3, side=0.8 * -1), empty=empty) if c.key == "frame")
    assert edge.ok is False
    assert {c.key: c.ok for c in checks(scene(), empty=empty)}["distance"] is None  # nobody there


def test_furniture_is_not_the_subject():
    c = {c.key: c.ok for c in checks(scene(1.9, side=0.3))}
    assert c["distance"] is None and c["frame"] is None


def test_floor_level_and_head_mode():
    assert "floor" in failing(checks(scene(floor=False)))
    assert "floor" not in {c.key for c in checks(scene(0.65, top=0.3), head=True)}
    assert not failing(checks(scene(0.65, top=0.3), head=True))
    a = np.radians(12)
    # up leaning towards image -y, which is the left of the displayed picture
    roll, pitch = tilt([np.cos(a), -np.sin(a), 0], 1)
    assert np.isclose(roll, -12) and np.isclose(pitch, 0)
    picture = np.zeros((400, 640), np.uint8)
    picture[100, 600] = 1  # high up and towards -y
    assert np.argwhere(np.rot90(picture))[0][1] < 200  # shown left of the middle
    c = next(c for c in checks(scene(), up=[np.cos(a), -np.sin(a), 0]) if c.key == "level")
    assert c.ok is False and "anticlockwise" in c.fix


def test_moved_camera_is_noticed_with_a_person_in_view():
    bg = Background(scene(), median_depth([scene()]))
    assert bg.shift(scene(1.3)) < 0.5
    assert abs(bg.shift(scene(1.3, pan=5)) - 5) < 0.5
    assert failing(checks(scene(1.3), empty=True, shift=5.0)) == {"still"}


def test_stop_quality():
    empty = median_depth([scene()])
    good = stop_quality([scene(1.3)] * 30, empty, 1, False, 30)
    assert good.ok and good.motion_mm == 0 and good.coverage > 0.95
    assert stop_quality([scene(1.3 + 0.002 * i) for i in range(30)], empty, 1, False, 30).problems == ["moved"]
    assert stop_quality([scene(1.3)] * 5, empty, 1, False, 30).problems == ["too few frames"]
    assert stop_quality([scene(1.3)] * 15, empty, 1, False, 30).problems == ["dropped frames"]
    assert stop_quality([scene()] * 30, empty, 1, False, 30).problems == ["nobody in view"]


def standing(d=1.35, edge=0, drop=0.0, foot=0.0, gap=False):
    """Someone with legs apart, seen by a camera 1.1 m up. ``edge``: blank depth
    pixels at the picture's bottom; ``foot``: how much nearer one leg is;
    ``gap``: no depth across the hips, as with dark shorts."""
    f = scene()
    v, u = np.mgrid[0:400, 0:640].astype(np.float32)
    h, s = (u - INTR.cx) / INTR.fx, (v - INTR.cy) / INTR.fy
    z = f.depth_mm / 1000
    for x, dist in ((-0.18, d - foot), (0.18, d)):
        z = np.where((h * dist > -1.05) & (h * dist < -0.2) & (np.abs(s * dist - x) < 0.06), dist, z)
    z = np.where((h * d >= -0.2) & (h * d < 0.65) & (np.abs(s * d) < 0.22), d, z)
    if gap:
        z = np.where((h * d > -0.25) & (h * d < -0.12), 0, z)
    z[:, :edge] = 0
    return Frame(f.rgb, (z * 1000).astype(np.uint16), 0.0)


def feet_checks(f, edge, turning=True):
    e = scene()
    e.depth_mm[:, :edge] = 0
    e = median_depth([e])
    c = next(c for c in setup_checks(f.depth_mm, INTR, 1, False, UP, e, UP, turning=turning) if c.key == "frame")
    return c, stop_quality([f] * 30, e, 1, False, 30, INTR, UP).problems


def test_feet_cut_off_by_the_edge_of_the_depth_picture():
    c, bad = feet_checks(standing(1.55), 0)
    assert c.ok and not bad
    # the depth picture ends above the colour picture's edge: the foot is lost though the colour shows it
    c, bad = feet_checks(standing(1.2, edge=36), 36)
    assert c.ok is False and "Feet are cut off" in c.fix and bad == ["feet cut off"]
    # also when a gap in the depth separates the legs from the body
    assert feet_checks(standing(1.2, edge=36, gap=True), 36)[1] == ["feet cut off"]


def test_feet_that_will_be_cut_off_when_turning():
    f = standing(1.2)
    c, bad = feet_checks(f, 0)
    assert c.ok is False and "as you turn" in c.fix and not bad  # fine now
    assert feet_checks(f, 0, turning=False)[0].ok  # redoing single stops


def test_facing_turns_left():
    assert [facing(45 * k) for k in range(8)] == [
        "face the camera", "front right to the camera", "right side to the camera", "back right to the camera",
        "back to the camera", "back left to the camera", "left side to the camera", "front left to the camera"]


class Spoken:
    available = enabled = True

    def __init__(self):
        self.said = []

    def say(self, text, delay=0.0):
        self.said.append(text)

    def close(self):
        pass


class Clock:
    """Runs a session at 15 fps on a fake clock."""

    def __init__(self, tmp_path, **kw):
        self.t, self.voice = 100.0, Spoken()
        kw = dict(dict(stops=4, lead=3.0, hold=1.0, turn=1.0, fps=15), **kw)
        self.s = Session(INTR, 1, scans=tmp_path, cue=lambda f, d: None, voice=self.voice,
                         spawn=lambda fn: fn(), log=lambda m: None, **kw)

    def run(self, scene_at, limit=60):
        """Feed frames until the recording ends. ``scene_at(phase, stop)`` gives the frame."""
        start, i = self.t, 0
        while self.s.recording:
            st = self.s.status()
            f = scene_at(st.phase, st.stop)
            f.t = self.t
            if i % 5 == 0 and st.phase == "lead":
                self.s.update_checks(f, UP)
            self.s.on_frame(f, self.t)
            draw(self.s.status(), f, 1, s=0.5) if i % 20 == 0 else None
            self.t, i = self.t + 1 / 15, i + 1
            assert self.t - start < limit
        return self.t - start

    def key(self, k):
        return self.s.key(k, self.t)


def test_whole_session_with_redo_and_names(tmp_path):
    c = Clock(tmp_path)
    c.key(" ")
    assert c.s.stage == "framing" and "empty room" in c.s.note
    c.key("b")
    c.run(lambda p, k: scene())
    assert c.s.stage == "ready"
    for k in ("n", *"al ex/q", "enter"):
        c.key(k)
    assert c.s.name == "al-ex-q" == clean_name("al ex/q")

    # sway during the third hold
    sway = iter(np.linspace(1.25, 1.40, 40))
    c.key(" ")
    c.run(lambda p, k: scene(float(next(sway)) if p == "hold" and k == 2 else 1.3))
    assert c.s.stage == "review" and c.s.bad_stops() == [2]
    assert any("Stop 3 looks bad" in x for x in c.voice.said)
    draw(c.s.status(), scene(1.3), 1, s=0.5)
    c.key("d")
    held = set()
    c.run(lambda p, k: (held.add(k) if p == "hold" else None, scene(1.31))[1])
    assert held == {2} and c.s.bad_stops() == []

    first, second = (Sequence.load(p) for p in c.s.saved)
    assert first.root.name.startswith("al-ex-q-") and first.root != second.root
    st = second.meta["stops"]
    assert set(st) == {"head", "up", "empty", "frames", "yaw_deg", "down"}
    assert st["yaw_deg"] == [0, 90, 180, 270] and st["up"] == UP and st["head"] is False
    at = [np.median(second.depth(ids[3])[150:250, 300:400]) for ids in st["frames"]]
    assert np.allclose(at, [1.3, 1.3, 1.31, 1.3], atol=2e-3)
    assert second.meta["redo_of"] == first.root.name and all(not q["problems"] for q in second.meta["quality"])


def test_countdown_waits_for_the_subject_but_not_forever(tmp_path):
    c = Clock(tmp_path)
    c.key("b")
    c.run(lambda p, k: scene())
    c.key(" ")
    begin = c.t
    normal = 3 + 4 + 3
    took = c.run(lambda p, k: scene(1.3) if c.t - begin > 6 else scene())
    assert normal + 5 < took < normal + 7  # they arrive after 6 s, then it counts down from 3
    c.key(" ")
    took = c.run(lambda p, k: scene())
    assert normal + 14 < took < normal + 16
    assert c.s.bad_stops() == [0, 1, 2, 3]


def test_moved_camera_needs_a_second_key(tmp_path):
    c = Clock(tmp_path)
    c.key("b")
    c.run(lambda p, k: scene())
    c.s.update_checks(scene(pan=8), UP)
    c.key(" ")
    assert not c.s.recording and "moved" in c.s.note
    c.key(" ")
    assert c.s.recording
    c.key("esc")
    assert not c.s.recording and c.s.stage == "ready"


def test_unusable_empty_rooms_are_refused(tmp_path):
    c = Clock(tmp_path)
    c.key("b")
    c.run(lambda p, k: scene(1.3, side=0.3 * np.sin(5 * c.t)))
    assert c.s.stage == "framing" and "moved" in c.s.note
    c.key("b")
    c.run(lambda p, k: scene(floor=False))
    assert c.s.stage == "framing" and "floor" in c.s.note.lower() and not c.s.empty


def test_stop_without_frames_is_not_saved_until_redone(tmp_path):
    c = Clock(tmp_path)
    c.key("b")
    c.run(lambda p, k: scene())
    c.key(" ")
    while c.s.recording:
        st = c.s.status()
        c.s.on_frame(None if st.phase == "hold" and st.stop == 1 else scene(1.3, t=c.t), c.t)
        c.t += 1 / 15
    assert c.s.saved == [] and "NOT SAVED" in c.s.note and c.s.bad_stops() == [1]
    c.key("d")
    c.run(lambda p, k: scene(1.3))
    assert len(c.s.saved) == 1 and c.s.bad_stops() == []


def test_head_mode_switch_forgets_the_room(tmp_path):
    c = Clock(tmp_path, name="alex")
    c.key("b")
    c.run(lambda p, k: scene(floor=False))
    c.key("h")
    assert c.s.head and not c.s.empty and c.s.stage == "framing" and c.s.name == "alex-head"


class FakeCamera:
    intrinsics, preset = INTR, "fake"

    def __init__(self):
        self.person, self.closed, self.next = None, False, time.monotonic()
        self.shots = {None: scene(), 1.3: scene(1.3)}

    def read(self, timeout_ms=1000):
        self.next += 1 / 30
        time.sleep(max(0, self.next - time.monotonic()))
        f = self.shots[self.person]
        return Frame(f.rgb, f.depth_mm, self.next)

    def up(self):
        return UP

    def close(self):
        self.closed = True


def test_window_loop_keeps_every_frame(tmp_path, monkeypatch):
    """The real loop and threads, with the window replaced by a script that
    presses keys, and a screen so slow that drawing in the loop would lose frames."""
    cam, seen, made = FakeCamera(), [], []
    real = view_mod.Session
    monkeypatch.setattr(view_mod, "Session", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    monkeypatch.setattr(view_mod, "beep", lambda *a: None)
    monkeypatch.setattr(view_mod, "Voice", Spoken)
    for n in ("namedWindow", "resizeWindow", "setWindowProperty", "destroyAllWindows"):
        monkeypatch.setattr(cv2, n, lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *a: (0, 0, 800, 450))
    monkeypatch.setattr(cv2, "imshow", lambda n, im: (seen.append(im.shape), time.sleep(0.15)))

    def wait_key(ms):
        s = made[0]
        if s.stage == "framing" and s.checks:
            return ord("b")
        if s.stage == "ready":
            cam.person = 1.3
            return ord(" ")
        if s.stage == "review" and s.saved:
            return ord("q")
        return -1

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    view_mod.view(cam=cam, scans=tmp_path, stops=2, lead=0.5, hold=1.0, turn=0.5, seconds=30, log=lambda m: None)
    assert cam.closed and len(made[0].saved) == 1 and seen
    st = Sequence.load(made[0].saved[0]).meta["stops"]
    assert all(28 <= len(ids) <= 32 for ids in [st["empty"], *st["frames"]])
    assert not [t for t in threading.enumerate() if t is not threading.main_thread() and not t.daemon]
