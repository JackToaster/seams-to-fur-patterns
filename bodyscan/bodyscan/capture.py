"""Record an RGB-D sequence from an Orbbec Gemini 330-series camera.

Depth is aligned to the colour camera (hardware D2C when the device offers it
for the chosen colour profile, otherwise the SDK's AlignFilter), both images
are undistorted with the colour camera's distortion so the rest of the
pipeline can assume a pinhole camera, and frames are written as a
``seq.Sequence`` by background threads so the capture loop doesn't stall.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .seq import Intrinsics, SequenceWriter


def _ob():
    import pyorbbecsdk as ob

    return ob


def open_device():
    ob = _ob()
    ctx = ob.Context()
    devs = ctx.query_devices()
    if devs.get_count() == 0:
        raise RuntimeError("no Orbbec device found")
    try:
        return devs.get_device_by_index(0)
    except ob.OBError as e:
        raise RuntimeError(
            f"{e}\nThe SDK can see the camera but cannot open it - install the udev rules:\n"
            "  sudo cp .venv/lib/python3.12/site-packages/pyorbbecsdk/shared/99-obsensor-libusb.rules "
            "/etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger\n"
            "then replug the camera (into a USB3 port).") from e


def probe() -> dict:
    """Device info, presets and stream profiles."""
    ob = _ob()
    dev = open_device()
    info = dev.get_device_info()
    pipe = ob.Pipeline(dev)
    out = dict(name=info.get_name(), serial=info.get_serial_number(), firmware=info.get_firmware_version(),
               connection=info.get_connection_type(), presets=[], profiles={})
    try:
        pl = dev.get_available_preset_list()
        out["presets"] = [pl.get_name_by_index(i) for i in range(pl.get_count())]
        out["current_preset"] = dev.get_current_preset_name()
    except Exception:
        pass
    for name, st in (("depth", ob.OBSensorType.DEPTH_SENSOR), ("color", ob.OBSensorType.COLOR_SENSOR)):
        pl = pipe.get_stream_profile_list(st)
        profs = []
        for i in range(pl.get_count()):
            p = pl.get_stream_profile_by_index(i).as_video_stream_profile()
            profs.append(f"{p.get_width()}x{p.get_height()}@{p.get_fps()} {p.get_format()}")
        out["profiles"][name] = profs
    return out


def _color_to_rgb(frame) -> np.ndarray | None:
    ob = _ob()
    w, h, fmt = frame.get_width(), frame.get_height(), frame.get_format()
    data = np.asanyarray(frame.get_data())
    if fmt == ob.OBFormat.RGB:
        return data.reshape(h, w, 3).copy()
    if fmt == ob.OBFormat.BGR:
        return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_BGR2RGB)
    if fmt == ob.OBFormat.MJPG:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if fmt == ob.OBFormat.YUYV:
        return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2RGB_YUY2)
    return None


def _configure(pipe, width: int, height: int, fps: int):
    """Colour profile (RGB/MJPG at the requested size) + depth aligned to it.
    Returns (config, align_filter or None)."""
    ob = _ob()
    cfg = ob.Config()
    cl = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
    color = None
    for fmt in (ob.OBFormat.RGB, ob.OBFormat.MJPG, ob.OBFormat.YUYV):
        try:
            color = cl.get_video_stream_profile(width, height, fmt, fps)
            break
        except Exception:
            continue
    if color is None:
        raise RuntimeError(f"no colour profile {width}x{height}@{fps}; see `bodyscan probe`")
    try:
        hw = pipe.get_d2c_depth_profile_list(color, ob.OBAlignMode.HW_MODE)
        if hw.get_count() > 0:
            cfg.enable_stream(color)
            cfg.enable_stream(hw.get_stream_profile_by_index(0))
            cfg.set_align_mode(ob.OBAlignMode.HW_MODE)
            cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            return cfg, None, color
    except Exception:
        pass
    dl = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
    try:
        depth = dl.get_video_stream_profile(width, height, ob.OBFormat.Y16, fps)
    except Exception:
        depth = dl.get_default_video_stream_profile()
    cfg.enable_stream(color)
    cfg.enable_stream(depth)
    cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    return cfg, ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM), color


def record(out: Path, seconds: float = 40.0, countdown: float = 5.0, width: int = 1280, height: int = 800,
           fps: int = 30, keep_every: int = 2, preset: str | None = "High Accuracy", preview: bool = True,
           log=print) -> Path:
    ob = _ob()
    dev = open_device()
    if preset:
        try:
            dev.load_preset(preset)
            time.sleep(1.5)
            log(f"preset: {dev.get_current_preset_name()}")
        except Exception as e:
            log(f"could not load preset {preset!r} ({e}); using the current one")
    pipe = ob.Pipeline(dev)
    try:
        pipe.enable_frame_sync()
    except Exception:
        pass
    cfg, align, color_profile = _configure(pipe, width, height, fps)
    pipe.start(cfg)
    log(f"streaming {color_profile.get_width()}x{color_profile.get_height()}@{color_profile.get_fps()} "
        f"({'hardware' if align is None else 'software'} depth->colour alignment)")

    intr_ob = color_profile.get_intrinsic()
    dist_ob = color_profile.get_distortion()
    K = np.array([[intr_ob.fx, 0, intr_ob.cx], [0, intr_ob.fy, intr_ob.cy], [0, 0, 1]])
    D = np.array([dist_ob.k1, dist_ob.k2, dist_ob.p1, dist_ob.p2, dist_ob.k3, dist_ob.k4, dist_ob.k5, dist_ob.k6])
    W, H = color_profile.get_width(), color_profile.get_height()
    map_lin = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
    intr = Intrinsics(W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))

    info = dev.get_device_info()
    writer = SequenceWriter(out, intr, 1000.0, source="orbbec", device=info.get_name(),
                            serial=info.get_serial_number(), firmware=info.get_firmware_version(),
                            distortion_removed=D.tolist(), preset=preset, fps=fps / keep_every)
    q: queue.Queue = queue.Queue(maxsize=256)

    def worker():
        while True:
            item = q.get()
            if item is None:
                return
            rgb, depth_mm, t = item
            rgb = cv2.remap(rgb, *map_lin, cv2.INTER_LINEAR)
            depth_mm = cv2.remap(depth_mm, *map_lin, cv2.INTER_NEAREST)
            with lock:
                writer.add(rgb, depth_raw=depth_mm, t=t)

    lock = threading.Lock()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(3)]
    for th in threads:
        th.start()

    t_start = time.monotonic()
    t0_dev = None
    n_seen = n_kept = dropped = 0
    win = "bodyscan capture (q/esc: stop)"
    try:
        while True:
            fs = pipe.wait_for_frames(1000)
            if fs is None:
                continue
            if align is not None:
                fs = align.process(fs)
                if fs is None:
                    continue
                fs = fs.as_frame_set()
            cf, df = fs.get_color_frame(), fs.get_depth_frame()
            if cf is None or df is None:
                continue
            rgb = _color_to_rgb(cf)
            if rgb is None:
                continue
            scale = df.get_depth_scale()  # mm per unit
            depth = np.frombuffer(df.get_data(), np.uint16).reshape(df.get_height(), df.get_width())
            depth_mm = depth if scale == 1.0 else np.round(depth.astype(np.float32) * scale).astype(np.uint16)
            elapsed = time.monotonic() - t_start
            recording = countdown <= elapsed < countdown + seconds
            if recording:
                if n_seen % keep_every == 0:
                    ts = df.get_timestamp_us() * 1e-6
                    t0_dev = ts if t0_dev is None else t0_dev
                    try:
                        q.put_nowait((rgb.copy(), depth_mm.copy(), ts - t0_dev))
                        n_kept += 1
                    except queue.Full:
                        dropped += 1
                n_seen += 1
            elif elapsed >= countdown + seconds:
                break
            if preview:
                vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                dv = cv2.applyColorMap(np.clip(depth_mm / 3000 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                dv[depth_mm == 0] = 0
                vis = cv2.addWeighted(vis, 0.6, dv, 0.4, 0)
                msg = (f"REC {elapsed - countdown:4.1f}/{seconds:.0f}s  frames {n_kept}" if recording
                       else f"starting in {countdown - elapsed:3.1f}s")
                cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if recording else (0, 255, 0), 2)
                cv2.imshow(win, cv2.resize(vis, None, fx=0.75, fy=0.75))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        pipe.stop()
        if preview:
            cv2.destroyAllWindows()
        for _ in threads:
            q.put(None)
        for th in threads:
            th.join()
        # writer threads finish out of order: sort frames by timestamp
        writer.frames.sort(key=lambda f: f["t"])
        writer.close()
    log(f"recorded {n_kept} frames to {out}" + (f" ({dropped} dropped: disk too slow)" if dropped else ""))
    return Path(out)
