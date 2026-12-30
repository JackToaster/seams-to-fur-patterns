import argparse

import numpy as np
import pytest
import torch

from bodyscan.body import POSE_BONES, Body
from bodyscan.cli import foot_length
from bodyscan.fit import FitConfig, Fitter
from bodyscan.points import FramePoints


def frame(n=100, **k):
    p = np.random.default_rng(0).normal(0, 0.1, (n, 3)).astype(np.float32)
    return FramePoints(0, 0.0, np.eye(4), p, p, **k)


def test_foot_length_input():
    assert foot_length("28.5") == (0.285, 0.285)
    assert foot_length("28.5,28") == (0.285, 0.28)
    for bad in ("285", "11.5", "28,28,28"):
        with pytest.raises(argparse.ArgumentTypeError):
            foot_length(bad)


def test_measured_foot_length_only_moves_the_forefoot():
    f = Fitter(Body(), [frame()], FitConfig(foot_length=(0.285, 0.28)), stop_yaw=[0.0])
    before, rest = f.stance()[0].detach(), f.shape()[1].detach()
    f._start_foot_length()
    assert np.allclose(f.foot_lengths().detach(), [0.285, 0.28], atol=1e-4)
    after = f.stance()[0].detach()
    assert np.allclose(f.body.foot_lengths(after), [0.285, 0.28], atol=0.002)
    moved = (f.shape()[1].detach() - rest).norm(dim=1)
    ankles = f.shape()[0]["rest_bone_heads"][0][[f.body.bone_labels.index(f"foot.{s}") for s in "LR"]]
    for foot, a in zip(f.body.foot_verts(), ankles):
        behind = rest[foot, 1] > a[1] + 0.02
        assert behind.sum() > 50 and moved[foot][behind].max() < 1e-4  # the heel stays
    assert moved[rest[:, 2] > ankles[:, 2].min() + 0.12].max() < 5e-4  # so does the leg
    assert (after - before)[before[:, 2] > before[:, 2].min() + 0.3].norm(dim=1).max() < 0.001


def test_floating_toes_cost_more_than_flat_feet():
    f = Fitter(Body(), [frame()], FitConfig(), stop_yaw=[0.0])
    f.corr = {0: dict(tri=torch.zeros(0, dtype=torch.long), mv=torch.zeros(0, dtype=torch.long))}
    f.fit_feet = True
    feet = [POSE_BONES.index(b) for b in ("foot.L", "foot.R")]

    def cost(deg):
        with torch.no_grad():
            f.bones[feet, 0] = np.radians(deg)
            f.root_t[2] = 0
            f.root_t[2] = -float(f.posed()[0][:, 2].min())  # lowest point on the floor
            return float(f.loss(0.01)[1])

    assert cost(8) > cost(0) + 1e-5 and cost(-8) > cost(0) + 1e-5


def test_stance_keeps_the_lean_but_not_the_turn():
    f = Fitter(Body(), [frame()], FitConfig(), stop_yaw=[0.0])
    upright = f.stance()[0].detach()
    with torch.no_grad():
        f.root_rot[2] = 0.7
        assert torch.allclose(f.stance()[0], upright, atol=1e-5)
        f.root_rot[:] = torch.tensor([0.1, 0.0, 0.0])
        v, world = f.stance()[0], f.posed()[0]
    assert not torch.allclose(v, upright, atol=1e-2)
    assert torch.allclose(v - v.mean(0), world - world.mean(0), atol=1e-5)


def test_thinning_a_frame_keeps_its_landmarks():
    f = Fitter(Body(), [frame(5000, head=True, marks={"nose": np.zeros(2)})], FitConfig(max_points_per_frame=1000))
    assert len(f.frames[0].pts) == 1000 and f.frames[0].marks and f.frames[0].head


def test_t_pose_only_moves_the_arms():
    b = Body()
    rest = b.rest(torch.full((11,), 0.5), torch.zeros(len(b.local_labels)))
    rv = rest["rest_vertices"][0]
    v, bp = b.t_pose(rest, rv)
    heads = bp[:, :3, 3]
    at = lambda n: heads[b.bone_labels.index(n)]
    for s, x in (("L", 1), ("R", -1)):
        for p, q in (("upperarm01", "lowerarm01"), ("lowerarm01", "wrist"), ("wrist", "finger3-1")):
            d = torch.nn.functional.normalize(at(f"{q}.{s}") - at(f"{p}.{s}"), dim=0)
            assert d[0] * x > 0.999
        assert abs(at(f"finger2-1.{s}")[2] - at(f"finger5-1.{s}")[2]) < 0.01  # palm down
    zero = torch.zeros(1, 3)
    a = b.posed(rest, rv, b.pose_matrices(zero, zero, torch.zeros(1, len(POSE_BONES), 3)))[0][0]
    low = a[:, 2] < 0
    arm = torch.tensor([b.bone_labels[i].startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal"))
                        for i in b.model.vertex_bone_indices[torch.arange(b.n_verts), b.model.vertex_bone_weights.argmax(1)].tolist()])
    assert (v - a)[low & ~arm].norm(dim=1).max() < 1e-4
    assert abs(np.ptp(v[:, 0].numpy()) / np.ptp(v[:, 2].numpy()) - 1) < 0.1  # arm span is about the height


def test_toes_near_the_floor_are_kept():
    from bodyscan.points import point_map
    from bodyscan.seq import Intrinsics
    from bodyscan.stops import camera_pose, foreground, low_foreground

    intr = Intrinsics(640, 400, 305.0, 305.0, 319.5, 199.5)
    pitch, h = 0.6, 1.1
    cam = camera_pose(np.array([0, -np.cos(pitch), -np.sin(pitch)]), h)
    ray = point_map(np.ones((400, 640), np.float32), intr) @ cam[:3, :3].T
    down = np.minimum(ray[..., 2], -1e-3)
    empty = np.where(ray[..., 2] < -0.05, -h / down, 0).astype(np.float32)

    def with_box(d, x, y, top):
        """A horizontal plate at height ``top``."""
        s = (top - h) / down
        p = ray * s[..., None]
        on = (p[..., 0] > x[0]) & (p[..., 0] < x[1]) & (p[..., 1] > y[0]) & (p[..., 1] < y[1])
        return np.where(on, s, d).astype(np.float32), on

    d, toes = with_box(empty, (0, 0.1), (1.30, 1.5), 0.02)
    d, instep = with_box(d, (0, 0.1), (1.38, 1.5), 0.08)
    toes &= ~instep
    d, litter = with_box(d, (0.6, 0.7), (1.3, 1.4), 0.02)
    m = foreground(d, empty)
    low = low_foreground(d, empty, m, intr, cam)
    assert m[toes].mean() < 0.2 < 0.8 < low[toes].mean()
    assert not low[litter].any() and not low[~(toes | instep)].any()


def test_a_guided_scan_is_not_fitted_backwards():
    f = Fitter(Body(), [frame()], FitConfig(), stop_yaw=[0.0], log=lambda *_: None)
    tried = []

    def run(*a, label="", **k):
        tried.append(float(f.root_rot[2]))
        return -abs(np.sin(tried[-1] / 2))  # backwards would score best

    f._run = run
    f.init_rigid()
    assert len(tried) == 3 and all(np.cos(y) > 0.5 for y in tried)
    assert np.cos(float(f.root_rot[2].detach())) > 0.5


def test_feet_are_aimed_at_each_stop():
    """Feet turned out differently at each stop are found from the scan."""
    body, true = Body(), np.radians([[25.0, -10.0], [-5.0, -30.0]])  # stop x (left, right)
    feet = [POSE_BONES.index(b) for b in ("foot.L", "foot.R")]
    maker = Fitter(body, [frame(), frame()], FitConfig(), stop_yaw=[0.0, 0.0])
    with torch.no_grad():
        maker.d_bones[:, feet, 2] = torch.tensor(true, dtype=torch.float32)
        maker.root_t[2] = 0.9
        maker.root_t[2] -= float(maker.posed()[0][:, 2].min())
        V, n = maker.posed(), body.vertex_normals(maker.posed())
    frames = [FramePoints(k, 0.0, np.eye(4), V[k].numpy(), n[k].numpy()) for k in range(2)]
    f = Fitter(body, frames, FitConfig(max_points_per_frame=20000), stop_yaw=[0.0, 0.0], log=lambda *_: None)
    with torch.no_grad():
        f.root_t.copy_(maker.root_t)
    f.aim_feet()
    f.aim_feet(range(-15, 16, 5))
    got = (f.bones[feet, 2] + f.d_bones[:, feet, 2]).detach().numpy()
    assert np.abs(np.degrees(got - true)).max() < 6
    assert f.d_bones[:, feet].mean(0).abs().max() < 1e-6
