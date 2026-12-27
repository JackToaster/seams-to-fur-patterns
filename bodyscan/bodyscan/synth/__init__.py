"""Synthetic scans rendered with Blender, for validating the pipeline."""

from __future__ import annotations

import subprocess
from pathlib import Path

RENDER_SCRIPT = Path(__file__).with_name("render_blender.py")


def generate(out: Path, seed: int = 0, duration: float = 30.0, fps: float = 10.0, samples: int = 16,
             blender: str = "blender", sigma_d: float = 0.2, scale_bias: float = 0.0,
             wiggle: float = 1.0, breathing: float = 1.0, limit: int = 0) -> Path:
    """Subject + Blender render + noisy conversion. ``out`` gets the sequence;
    intermediate files go to ``out/_work``."""
    from .convert import convert
    from .subject import make_subject

    out = Path(out)
    work = out / "_work"
    if not (work / "subject.npz").exists():
        make_subject(work, seed=seed, duration=duration, fps=fps, wiggle=wiggle, breathing=breathing)
    cmd = [blender, "-b", "--factory-startup", "--python", str(RENDER_SCRIPT), "--",
           str(work / "subject.npz"), str(work / "render"), "--samples", str(samples), "--seed", str(seed)]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return convert(work / "render", work, out, seed=seed, sigma_d=sigma_d, scale_bias=scale_bias)
