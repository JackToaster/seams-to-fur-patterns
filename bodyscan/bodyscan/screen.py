"""Draws a scan session (``session.Status``) as one picture.

No window and no camera here: ``draw`` turns a status and the latest frame into
an image, so layouts can be checked from a script. Positions are for a 1600x900
page and scale with ``s``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .session import Frame, Status, facing

W, H, PIC = 1600, 900, 560  # page size, width of the camera picture

# colours are BGR
BG, PANEL, LINE = (30, 26, 24), (48, 42, 38), (90, 82, 76)
TEXT, DIM = (245, 243, 240), (175, 168, 160)
GOOD, BAD, WARN = (110, 200, 90), (80, 90, 240), (60, 180, 250)
HOLD_BG, TURN_BG = (60, 120, 30), (140, 70, 20)

_font = None


def _face():
    global _font
    if _font is None:
        _font = cv2.FontFace("sans")
    return _font


class Page:
    def __init__(self, s: float, bg=BG):
        self.s = s
        self.img = np.full((round(H * s), round(W * s), 3), bg, np.uint8)

    def p(self, *v):
        return tuple(int(round(x * self.s)) for x in v)

    def width(self, text: str, size: float, weight=400) -> float:
        (_, _, w, _) = cv2.getTextSize((10, 10), text, (0, 0), _face(), max(6, round(size * self.s)), weight)
        return w / self.s

    def text(self, x, y, text, size=24, col=TEXT, weight=400, align="left", fit=None):
        """``fit``: largest width; the text shrinks to it."""
        if not text:
            return
        if fit:
            size = min(size, size * fit / max(1, self.width(text, size, weight)))
        w = self.width(text, size, weight) if align != "left" else 0
        x -= {"left": 0, "centre": w / 2, "right": w}[align]
        cv2.putText(self.img, text, self.p(x, y), col, _face(), max(6, round(size * self.s)), weight)

    def lines(self, text, size, width, weight=400) -> list[str]:
        out = [""]
        for word in text.split():
            t = f"{out[-1]} {word}".strip()
            if out[-1] and self.width(t, size, weight) > width:
                out.append(word)
            else:
                out[-1] = t
        return out

    def para(self, x, y, text, size, width, col=TEXT, weight=400) -> float:
        for ln in self.lines(text, size, width, weight):
            self.text(x, y, ln, size, col, weight)
            y += size * 1.3
        return y

    def box(self, x, y, w, h, col):
        cv2.rectangle(self.img, self.p(x, y), self.p(x + w, y + h), col, -1)

    def circle(self, x, y, r, col, th=-1):
        cv2.circle(self.img, self.p(x, y), max(1, round(r * self.s)), col, th if th < 0 else max(1, round(th * self.s)), cv2.LINE_AA)

    def line(self, pts, col, th):
        cv2.polylines(self.img, [np.int32(np.round(np.float32(pts) * self.s))], False, col, max(1, round(th * self.s)), cv2.LINE_AA)

    def poly(self, pts, col):
        cv2.fillPoly(self.img, [np.int32(np.round(np.float32(pts) * self.s))], col, cv2.LINE_AA)

    def mark(self, x, y, ok, r=15):
        """Tick, cross or dash, so it doesn't depend on seeing the colour."""
        self.circle(x, y, r, {True: GOOD, False: BAD, None: LINE}[ok])
        k = r / 15
        if ok:
            self.line([(x - 7 * k, y), (x - 2 * k, y + 6 * k), (x + 7 * k, y - 6 * k)], (255, 255, 255), 3)
        elif ok is None:
            self.line([(x - 6 * k, y), (x + 6 * k, y)], (255, 255, 255), 3)
        else:
            self.line([(x - 5 * k, y - 5 * k), (x + 5 * k, y + 5 * k)], (255, 255, 255), 3)
            self.line([(x - 5 * k, y + 5 * k), (x + 5 * k, y - 5 * k)], (255, 255, 255), 3)


def picture(f: Frame, rot: int, mode: str, box_w: int, box_h: int, near_far=(500, 3000)) -> np.ndarray:
    """The camera picture, upright, fitted into box_w x box_h pixels."""
    h, w = f.depth_mm.shape
    k = min(box_w / (h if rot % 2 else w), box_h / (w if rot % 2 else h))
    size = (max(1, round(w * k)), max(1, round(h * k)))
    # pick pixels, don't average: this runs next to a 30 fps recording
    bgr = cv2.cvtColor(cv2.resize(f.rgb, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_RGB2BGR)
    if mode != "colour":
        d = cv2.resize(f.depth_mm, size, interpolation=cv2.INTER_NEAREST)
        near, far = near_far  # near = red, so a person separates clearly from the wall
        x = np.clip((far - d.astype(np.float32)) / (far - near) * 255, 0, 255).astype(np.uint8)
        dv = cv2.applyColorMap(x, cv2.COLORMAP_TURBO)
        dv[d == 0] = 0
        bgr = dv if mode == "depth" else cv2.addWeighted(bgr, 0.65, dv, 0.35, 0)
    return np.ascontiguousarray(np.rot90(bgr, rot))


def _dir(yaw_deg):
    """Seen from above with the camera at the top: turning left goes anticlockwise."""
    a = np.radians(yaw_deg)
    return np.array([-np.sin(a), -np.cos(a)])


def ring(p: Page, cx, cy, r, st: Status, yaw: float | None, colours=None, arrow=False):
    """The person from above, the camera at the top, and one dot per stop."""
    p.box(cx - 26, cy - r - 82, 52, 30, TEXT)
    p.poly([(cx - 13, cy - r - 38), (cx + 13, cy - r - 38), (cx, cy - r - 54)], TEXT)
    p.text(cx + 40, cy - r - 58, "camera", 24, TEXT)
    p.circle(cx, cy, r, LINE if yaw is None else DIM, 3)
    if yaw is not None:
        d = _dir(yaw)
        n = np.array([-d[1], d[0]])
        c = np.array([cx, cy], float)
        for q, half, col in ((c, 0.46, TEXT),):
            t = np.linspace(0, 2 * np.pi, 40)[:, None]
            p.poly(q + np.cos(t) * n * r * half + np.sin(t) * d * r * 0.17, col)
        p.poly([c + d * r * 0.80, c + d * r * 0.30 + n * r * 0.17, c + d * r * 0.30 - n * r * 0.17], WARN)
        p.circle(cx, cy, r * 0.2, DIM)
        if arrow:  # the last eighth of a turn, to the left
            a = np.linspace(yaw - 360 / st.stops, yaw - 12, 14)
            pts = [c + _dir(v) * r * 0.90 for v in a]
            p.line(pts, WARN, 9)
            e, u = pts[-1], _dir(yaw - 8 + 90)
            m = np.array([-u[1], u[0]])
            p.poly([e + u * 26, e + m * 17, e - m * 17], WARN)
    for k in range(st.stops):
        x, y = np.array([cx, cy]) + _dir(360 * k / st.stops) * r
        col = colours[k] if colours else GOOD if k in st.done else LINE
        now = yaw is not None and k == st.stop
        p.circle(x, y, 27 if now else 22, TEXT if now else BG)
        p.circle(x, y, 22 if now else 19, col if not now else WARN)
        p.text(x, y + 9, str(k + 1), 25, BG if now else TEXT, 700, "centre")


def _steps(p: Page, st: Status, x=600):
    names = ("Framing", "Empty room", "Scan", "Saved")
    at = {"framing": 0, "empty": 1, "ready": 2, "scan": 2, "review": 3}[st.stage]
    if st.stage == "framing" and st.checks and all(c.ok is not False for c in st.checks):
        at = 1
    for i, n in enumerate(names):
        col = TEXT if i == at else DIM
        p.circle(x + 18, 48, 18, WARN if i == at else GOOD if i < at else LINE)
        p.text(x + 18, 56, str(i + 1), 22, BG if i <= at else TEXT, 700, "centre")
        p.text(x + 46, 57, n, 26, col, 700 if i == at else 400)
        x += 46 + p.width(n, 26, 700) + 38


def _headline(st: Status) -> tuple[str, str, tuple]:
    """(what to do next, more about it, colour)"""
    bad = next((c for c in st.checks if c.ok is False), None)
    if st.stage == "review":
        if st.quality is None:
            return "Checking the scan ...", "Stay where you are for a moment.", TEXT
        b = [str(k + 1) for k, q in enumerate(st.quality) if not q.ok]
        if b:
            which = f"Stop {b[0]} looks" if len(b) == 1 else f"Stops {', '.join(b[:-1])} and {b[-1]} look"
            return (f"{which} bad", f"Press d to record {'it' if len(b) == 1 else 'them'} again. The good stops are kept.", WARN)
        if st.saving:
            return "All stops look good", "Saving. Keep this window open until it's done.", GOOD
        return "Done: all stops look good", "Space scans again, n changes the name, q quits.", GOOD
    if bad:
        return bad.fix, "", WARN
    who = "Sit down" if st.head else "Stand on your mark"
    if st.stage == "ready":
        return "Press space to scan", f"Then {who[0].lower()}{who[1:]} and face the camera. It waits until you're in place.", TEXT
    return "Press b to record the empty room", "Check the framing with someone in place first. Then press b and leave the picture.", TEXT


def _setup_page(p: Page, st: Status):
    x, w = 600, 960
    title, more, col = _headline(st)
    y = p.para(x, 150, title, 50, w, col, 700)
    y = p.para(x, y - 12, more, 27, w, DIM) if more else y
    if st.stage == "review" and st.quality is not None:
        ring(p, x + 190, 500, 150, st, None, [GOOD if q.ok else BAD for q in st.quality])
        step = min(46, 380 / st.stops)
        for k, q in enumerate(st.quality):
            yy = 340 + step * k
            p.mark(x + 440, yy - 8, q.ok, min(15, step * 0.4))
            what = ", ".join(q.problems) if q.problems else "good"
            size, small, bold = min(26, step * 0.75), min(19, step * 0.6), 700 if q.problems else 400
            what = f"{k + 1}  {what}"
            stats = f"{q.frames} frames, moved {q.motion_mm:.0f} mm, depth {100 * q.coverage:.0f}%"
            p.text(x + 470, yy, what, size, TEXT, bold, fit=w - 470)
            if p.width(what, size, bold) + p.width(stats, small) < w - 490:
                p.text(x + w, yy, stats, small, DIM, align="right")
    else:
        y = max(y + 20, 300)
        for c in st.checks:
            p.mark(x + 18, y, c.ok, 18)
            p.text(x + 52, y + 10, c.label, 30, TEXT if c.ok is not None else DIM)
            p.text(x + w, y + 9, c.detail, 26, DIM, align="right")
            y += 46
            if c.ok is False:
                y = p.para(x + 52, y - 4, c.fix, 24, w - 52, WARN) + 12
            y += 8


def _scan_page(p: Page, st: Status):
    x, w = 600, 960
    n = max(1, int(np.ceil(st.left)))
    if st.stage == "empty":
        head, sub = ("LEAVE THE PICTURE", "Recording the empty room") if st.phase == "lead" else ("STAY OUT", "Recording the empty room")
    elif st.phase == "hold":
        head, sub = "HOLD STILL", facing(360 * st.stop / st.stops)
    elif st.phase == "turn":
        head, sub = "TURN LEFT", facing(360 * st.stop / st.stops)
    else:
        head, sub = "GET INTO PLACE", facing(360 * st.stop / st.stops)
    p.text(x, 205, head, 130, TEXT, 800, fit=w)
    p.text(x, 275, st.waiting or sub[0].upper() + sub[1:], 48, WARN if st.waiting else TEXT, 600, fit=w)
    if st.stage == "empty":
        p.text(x + w / 2, 700, str(n), 440, TEXT, 800, "centre")
        return
    p.text(x + 215, 640, str(n), 400, TEXT, 800, "centre", fit=430)
    p.text(x + 215, 775, f"stop {st.stop + 1} of {st.stops}", 56, TEXT, 700, "centre")
    ring(p, x + 710, 575, 175, st, 360 * st.stop / st.stops, arrow=st.phase == "turn")


def _footer(p: Page, st: Status, fps: float | None):
    x = 600
    p.box(PIC + 20, 800, W - PIC - 20, 100, PANEL)
    if st.naming is not None:
        p.text(x, 850, f"Name: {st.naming}_", 34, WARN, 700, fit=960)
        p.text(x, 884, "enter keeps it, esc cancels", 20, DIM)
        return
    if st.phase:
        p.text(x, 858, "space stops", 28, DIM)
        return
    mode = "Head close-up" if st.head else "Body"
    note = st.note
    p.text(x, 833, note or f"Scans are saved as {st.name}-<time>", 22, WARN if "FAILED" in note or "NOT SAVED" in note else TEXT, 600, fit=960)
    p.text(x, 861, f"{mode}   |   name: {st.name}   |   voice {'on' if st.voice else 'off'}   |   saved this session: {len(st.saved)}"
           + (f"   |   {fps:.0f} fps" if fps else ""), 20, DIM, fit=960)
    p.text(x, 887, "b empty room   space scan   n name   h body/head   v voice   m view   r rotate   s snapshot   f full screen   q quit",
           19, DIM, fit=960)


def draw(st: Status, f: Frame | None, rot: int, mode: str = "blend", s: float = 1.0, fps: float | None = None,
         stale: bool = False) -> np.ndarray:
    bg = {"hold": HOLD_BG, "turn": TURN_BG}.get(st.phase, BG)
    p = Page(s, bg)
    p.box(0, 0, PIC, H, (0, 0, 0))
    if f is not None:
        pic = picture(f, rot, mode, *p.p(PIC, H), near_far=(350, 1500) if st.head else (500, 3000))
        h, w = pic.shape[:2]
        y0, x0 = (p.img.shape[0] - h) // 2, (p.p(PIC)[0] - w) // 2
        p.img[y0:y0 + h, x0:x0 + w] = pic
        if not st.phase:  # keep the subject between the lines and on the centre line
            yel = (0, 255, 255)
            for y in (0.05, 0.95) if not st.head else (0.05,):
                cv2.line(p.img, (x0, int(y0 + y * h)), (x0 + w, int(y0 + y * h)), yel, 1)
            cv2.line(p.img, (x0 + w // 2, y0), (x0 + w // 2, y0 + h), yel, 1)
    if stale:
        p.box(0, 400, PIC, 90, BAD)
        p.text(PIC / 2, 458, "No picture from the camera", 34, TEXT, 700, "centre", fit=PIC - 30)
    _steps(p, st)
    (_scan_page if st.phase else _setup_page)(p, st)
    _footer(p, st, fps)
    return p.img
