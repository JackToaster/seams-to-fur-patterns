"""Command line entry point: ``bodyscan <command> ...``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def foot_length(s: str) -> tuple[float, float]:
    """"28.5" or "28.5,28" (left,right) in cm -> metres."""
    v = [float(x) for x in s.split(",")]
    if len(v) not in (1, 2) or not all(12 <= x <= 40 for x in v):
        raise argparse.ArgumentTypeError("give centimetres, e.g. 28.5, or left,right as 28.5,28.2")
    return v[0] / 100, v[-1] / 100


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bodyscan")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="render a synthetic scan with Blender")
    s.add_argument("out", type=Path)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--duration", type=float, default=30.0)
    s.add_argument("--fps", type=float, default=10.0)
    s.add_argument("--samples", type=int, default=16)
    s.add_argument("--sigma-d", type=float, default=0.2, help="stereo disparity noise, px at 1280 wide")
    s.add_argument("--scale-bias", type=float, default=0.0, help="depth scale error, e.g. 0.005")
    s.add_argument("--wiggle", type=float, default=1.0, help="subject motion scale (0 = statue)")
    s.add_argument("--breathing", type=float, default=1.0)
    s.add_argument("--limit", type=int, default=0)

    sub.add_parser("probe", help="list the connected Orbbec camera's presets and stream profiles")

    v = sub.add_parser("view", help="fixed camera: framing, then a guided scan of a person who turns")
    v.add_argument("--rotate", type=int, default=90, choices=(0, 90, 180, 270), help="display rotation, degrees CCW")
    v.add_argument("--preset", default="High Accuracy", help="depth preset ('' keeps the current one)")
    v.add_argument("--snapshots", type=Path, default=Path("scans/framing"))
    v.add_argument("--head", action="store_true", help="record a close-up of head and neck")
    v.add_argument("--name", help="scans are saved as scans/<name>-<time> (default: scan, or head)")
    v.add_argument("--stops", type=int, default=8, help="orientations per full turn")
    v.add_argument("--lead", type=float, default=10.0, help="seconds to get into place")
    v.add_argument("--hold", type=float, default=2.0)
    v.add_argument("--turn", type=float, default=6.0, help="seconds to turn to the next stop")
    v.add_argument("--no-voice", action="store_true", help="tones only, no spoken cues")
    v.add_argument("--fullscreen", action="store_true")
    v.add_argument("--seconds", type=float, default=0.0, help="close by itself after this long (0 = never)")

    c = sub.add_parser("capture", help="record an RGB-D sequence from the Orbbec camera")
    c.add_argument("out", type=Path)
    c.add_argument("--seconds", type=float, default=40.0)
    c.add_argument("--countdown", type=float, default=5.0)
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=800)
    c.add_argument("--fps", type=int, default=30)
    c.add_argument("--keep-every", type=int, default=2, help="store every Nth frame")
    c.add_argument("--preset", default="High Accuracy", help="depth preset ('' keeps the current one)")
    c.add_argument("--no-preview", action="store_true")

    r = sub.add_parser("reconstruct", help="sequence -> fitted body mesh + measurements")
    r.add_argument("seq", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--keyframes", type=int, default=60)
    r.add_argument("--gt-masks", action="store_true", help="synthetic only: use rendered person masks")
    r.add_argument("--gt-poses", action="store_true", help="synthetic only: use true camera poses")
    r.add_argument("--static", action="store_true", help="assume the subject held perfectly still")

    rs = sub.add_parser("reconstruct-stops", help="fixed-camera scan from `view` -> fitted body mesh + measurements")
    rs.add_argument("seq", type=Path)
    rs.add_argument("out", type=Path)
    rs.add_argument("--head", type=Path, action="append", default=[], metavar="SEQ",
                    help="close-up scan from `view --head` of the same person; may be repeated")
    rs.add_argument("--foot-length", type=foot_length, metavar="CM",
                    help="barefoot heel to longest toe, or left,right; the scan can't measure feet itself")

    ch = sub.add_parser("chart", help="printable measurement chart (PDF/PNG) of a reconstruction, to check with a tape")
    ch.add_argument("out", type=Path, help="reconstruction folder containing fit.npz")

    rg = sub.add_parser("rig", help="rigged quad mesh of a reconstruction as body_rigged.blend (needs Blender)")
    rg.add_argument("out", type=Path, help="reconstruction folder containing fit.npz")

    a = ap.parse_args(argv)
    if a.cmd == "rig":
        from .rig import export_rig

        export_rig(a.out)
    if a.cmd == "chart":
        from .chart import make_chart

        make_chart(a.out)
    if a.cmd == "probe":
        from .capture import probe

        print(json.dumps(probe(), indent=1))
    if a.cmd == "view":
        from .view import view

        view(rotate=a.rotate, preset=a.preset or None, snapshots=a.snapshots, seconds=a.seconds, name=a.name, head=a.head,
             stops=a.stops, lead=a.lead, hold=a.hold, turn=a.turn, voice=not a.no_voice, fullscreen=a.fullscreen)
    if a.cmd == "reconstruct-stops":
        from .stops import reconstruct_stops

        reconstruct_stops(a.seq, a.out, heads=a.head, foot_length=a.foot_length)
    if a.cmd == "capture":
        from .capture import record

        record(a.out, seconds=a.seconds, countdown=a.countdown, width=a.width, height=a.height, fps=a.fps,
               keep_every=a.keep_every, preset=a.preset or None, preview=not a.no_preview)
    if a.cmd == "reconstruct":
        from .fit import FitConfig
        from .reconstruct import reconstruct

        cfg = FitConfig(keyframes=a.keyframes, per_frame_pose=not a.static)
        reconstruct(a.seq, a.out, cfg, use_gt_masks=a.gt_masks, use_gt_poses=a.gt_poses)
    if a.cmd == "synth":
        from .synth import generate

        generate(a.out, seed=a.seed, duration=a.duration, fps=a.fps, samples=a.samples,
                 sigma_d=a.sigma_d, scale_bias=a.scale_bias, wiggle=a.wiggle, breathing=a.breathing, limit=a.limit)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
