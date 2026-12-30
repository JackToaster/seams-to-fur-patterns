"""Sounds for someone who can't see the screen: tones, and speech if a local
speech program is installed (espeak-ng, espeak or spd-say). Nothing here uses
the network, and nothing blocks the caller."""

from __future__ import annotations

import io
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np


def _player() -> str | None:
    return next((p for p in ("pw-play", "paplay", "aplay") if shutil.which(p)), None)


def beep(freq: float, seconds: float = 0.15) -> None:
    """Play a tone without blocking; silently does nothing without a player."""
    player = _player()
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
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(buf.getvalue())
            f.flush()
            subprocess.run([player, f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    threading.Thread(target=play, daemon=True).start()


class Voice:
    """Speaks short phrases from its own thread. A newer phrase replaces one
    that hasn't started, so late instructions are dropped and not queued up."""

    def __init__(self):
        self.tool = next((t for t in ("espeak-ng", "espeak", "spd-say") if shutil.which(t)), None)
        if self.tool != "spd-say" and _player() is None:
            self.tool = None
        self.enabled = self.available
        self._dir = tempfile.TemporaryDirectory(prefix="bodyscan-voice-") if self.available else None
        self._cache: dict[str, Path] = {}
        self._q: queue.Queue = queue.Queue()
        if self.available:
            threading.Thread(target=self._run, daemon=True).start()

    @property
    def available(self) -> bool:
        return self.tool is not None

    def say(self, text: str, delay: float = 0.0) -> None:
        if self.enabled and text:
            self._q.put((time.monotonic() + delay, text))

    def close(self) -> None:
        self.enabled = False
        if self._dir is not None:
            self._dir.cleanup()

    def _run(self):
        while True:
            at, text = self._q.get()
            while True:  # wait for its time, unless something newer arrives
                try:
                    at, text = self._q.get(timeout=max(0.0, at - time.monotonic()))
                except queue.Empty:
                    break
            try:
                self._speak(text)
            except Exception:
                pass  # a missing cue must never stop a scan

    def _speak(self, text: str):
        quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        if self.tool == "spd-say":
            subprocess.run(["spd-say", "--wait", text], **quiet)
            return
        if text not in self._cache:
            p = Path(self._dir.name) / f"{len(self._cache)}.wav"
            subprocess.run([self.tool, "-s", "165", "-a", "180", "-w", str(p), text], **quiet)
            self._cache[text] = p
        subprocess.run([_player(), str(self._cache[text])], **quiet)
