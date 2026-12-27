import numpy as np

from bodyscan.points import point_map
from bodyscan.seq import Intrinsics
from bodyscan.stops import camera_pose, find_floor, foreground, fuse_depth, stop_points

INTR = Intrinsics(320, 200, 153.0, 153.0, 159.5, 99.5)  # sideways camera: image +x is up or down


def _scene(person: bool, pitch=0.15, height=1.1):
    """Floor, a wall at y=3 and optionally a vertical cylinder at (0, 1.4), seen
    by a camera rolled 90 degrees so that image +x points down."""
    f = np.array([0, np.cos(pitch), -np.sin(pitch)])
    down = np.array([0, -np.sin(pitch), -np.cos(pitch)])
    R = np.stack([down, np.cross(f, down), f], 1)
    rays = point_map(np.ones((200, 320), np.float32), INTR) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(rays[..., 2] < 0, -height / rays[..., 2], np.inf)
        z = np.minimum(z, np.where(rays[..., 1] > 0, 3 / rays[..., 1], np.inf))
        if person:
            a = rays[..., 0] ** 2 + rays[..., 1] ** 2
            b = rays[..., 1] * 1.4
            disc = b * b - a * (1.4 ** 2 - 0.15 ** 2)
            s = np.where(disc > 0, (b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
            h = height + s * rays[..., 2]
            z = np.minimum(z, np.where((h > 0) & (h < 1.7), s, np.inf))
    return np.where(z < 6, z, 0).astype(np.float32), height


def test_fuse_depth_rejects_flicker_and_jumps():
    s = np.ones((10, 1, 3), np.float32)
    s[:7, 0, 1] = 0
    s[::2, 0, 2] = 2
    assert fuse_depth(s).tolist() == [[1.0, 0.0, 0.0]]


def test_floor_and_person_with_a_sideways_camera():
    empty, height = _scene(False)
    rng = np.random.default_rng(0)
    noisy = np.where(empty > 0, empty + rng.normal(0, 0.003, empty.shape), 0).astype(np.float32)
    n, d = find_floor(noisy, INTR, np.array([1.0, 0, 0]))
    assert abs(d - height) < 0.01
    cam = camera_pose(n, d)
    assert np.allclose(cam[:3, :3] @ cam[:3, :3].T, np.eye(3), atol=1e-6) and np.linalg.det(cam[:3, :3]) > 0
    depth, _ = _scene(True)
    fg = foreground(depth, noisy)
    assert 0.02 < fg.mean() < 0.5
    (f,), axis = stop_points([depth], noisy, INTR, cam)
    assert np.allclose(axis, [0, 1.4], atol=0.08)
    r = np.linalg.norm(f.pts[:, :2] - [0, 1.4], axis=1)
    side = (f.pts[:, 2] > 0.1) & (f.pts[:, 2] < 1.6)
    assert np.abs(r[side] - 0.15).max() < 0.02
    assert (f.nrm[side][:, 1] < 0.3).all()  # normals face the camera


def test_guided_scan_saves_every_stop(tmp_path):
    from bodyscan.seq import Sequence
    from bodyscan.view import Frame, Recording, Schedule, save_stops

    intr = Intrinsics(8, 4, 5.0, 5.0, 3.5, 1.5)
    cues = []
    rec = Recording(Schedule(3, lead=2.0, hold=1.0, turn=2.0), 100.0, cue=lambda f, s: cues.append(f))
    done, t = False, 100.0
    while not done:
        # depth encodes the time, so each saved frame can be traced to its hold
        done, _ = rec.step(Frame(np.zeros((4, 8, 3), np.uint8), np.full((4, 8), round((t - 100) * 1000), np.uint16), t), t)
        t += 0.1
        assert t < 120
    assert cues.count(1320) == 3 and cues.count(440) == 3
    empty = [Frame(np.zeros((4, 8, 3), np.uint8), np.full((4, 8), 9000, np.uint16), 50.0)]
    s = Sequence.load(save_stops(tmp_path / "s", intr, empty, rec.frames, 1))
    st = s.meta["stops"]
    assert st["yaw_deg"] == [0, 120, 240] and st["down"] == [-1, 0, 0]
    assert s.depth(st["empty"][0])[0, 0] == 9
    for k, ids in enumerate(st["frames"]):
        ts = [s.depth(i)[0, 0] for i in ids]
        assert len(ts) >= 9 and min(ts) >= 2 + 3 * k - 1e-3 and max(ts) <= 3 + 3 * k + 1e-3


def test_outline_is_subpixel_despite_a_wrong_mask():
    from bodyscan.stops import outline

    yy, xx = np.mgrid[0:200, 0:200]
    r = np.hypot(xx - 100.3, yy - 99.6)
    a = np.clip(50.4 - r + 0.5, 0, 1)[..., None]  # anti-aliased disc
    empty = np.full((200, 200, 3), 60, np.uint8)
    img = (a * [200, 150, 120] + (1 - a) * 66).astype(np.uint8)  # 10% brighter exposure
    for mask_radius in (47, 53):
        p, n = outline(r < mask_radius, img, empty)
        d = p - [100.3, 99.6]
        assert len(p) > 200 and np.abs(np.linalg.norm(d, axis=1) - 50.4).max() < 0.35
        assert (np.sum(d * n, 1) / np.linalg.norm(d, axis=1) > 0.95).all()


def test_closeup_outline_is_used_below_the_camera():
    """Close-ups have no floor: heights are relative to the camera, so the
    whole head can be at negative z and must still be matched."""
    import open3d as o3d
    import open3d.core as o3c
    import torch

    from bodyscan.body import Body
    from bodyscan.fit import Fitter
    from bodyscan.points import FramePoints
    from bodyscan.stops import outline
    from bodyscan.synth.subject import look_at

    body = Body()
    rest = body.rest(torch.full((len(body.phenotype_labels),), 0.5), torch.zeros(len(body.local_labels)))
    v = rest["rest_vertices"][0].numpy().astype(np.float32)
    v[:, 2] -= v[:, 2].max() + 0.05  # crown 5 cm below the camera
    cam = look_at(np.array([0, -0.7, 0.0]), np.array([0, 0, -0.15]))
    intr = Intrinsics(400, 640, 305.7, 305.7, 199.5, 319.5)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3c.Tensor(v), o3c.Tensor(body.faces_np.astype(np.uint32)))
    K = intr.K + np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]])
    hit = np.isfinite(sc.cast_rays(sc.create_rays_pinhole(o3c.Tensor(K), o3c.Tensor(np.linalg.inv(cam)), 400, 640))["t_hit"].numpy())
    img = np.where(hit[..., None], 200, 20).astype(np.uint8).repeat(3, -1)
    ol, on = outline(hit, img, np.full_like(img, 20))
    f = FramePoints(0, 0.0, cam, v[:500], np.zeros((500, 3), np.float32), ol, on, intr, head=True)
    fit = Fitter(body, [f], stop_yaw=[0.0])
    c = fit.corr = {0: fit._outline_corr(0, v, sc, 0.03)}
    assert len(c[0]["oe"]) > 60
    assert np.median(np.abs(fit._outline_residual(0, torch.tensor(v)).numpy())) < 0.001
