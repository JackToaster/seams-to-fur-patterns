import numpy as np
import torch

from bodyscan.body import Body
from bodyscan.fit import FitConfig, Fitter
from bodyscan.landmarks import unrotate, upright_turns, visible
from bodyscan.points import FramePoints
from bodyscan.seq import Intrinsics


def test_only_features_in_view_are_used():
    assert visible(0) == ["nose", "eye.L", "eye.R"]
    assert visible(45) == ["nose", "eye.R", "ear.R"]  # turned left: the right side shows
    assert visible(315) == ["nose", "eye.L", "ear.L"]
    assert visible(180) == []


def test_unrotate_matches_rot90():
    img = np.arange(5 * 7).reshape(5, 7)
    for k in range(4):
        r = np.rot90(img, k)
        y, x = np.mgrid[0:r.shape[0], 0:r.shape[1]]
        u, v = unrotate(np.c_[x.ravel(), y.ravel()], k, img.shape).T
        assert (img[v, u] == r.ravel()).all()
    assert upright_turns(np.array([1, 0, 0])) == 1  # the portrait mount
    assert upright_turns(np.array([0, -1, 0])) == 0


def test_mark_residual_is_zero_at_the_projection_and_metric_beside_it():
    body = Body()
    K = Intrinsics(800, 800, 600.0, 600.0, 400.0, 400.0)
    cam = np.eye(4)
    cam[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # looking along +y, z up
    fr = FramePoints(0, 0.0, cam, np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), intr=K, head=True)
    f = Fitter(body, [fr], FitConfig(per_frame_torso=True), stop_yaw=np.zeros(1), log=lambda *_: None)
    v = torch.zeros(body.n_verts, 3)
    v[:, 1] = 0.6
    fr.marks = {"nose": np.array([400.0, 400.0])}
    assert float(f._mark_residual(v, fr)[0]) < 1e-5
    fr.marks = {"nose": np.array([410.0, 400.0])}
    assert abs(float(f._mark_residual(v, fr)[0]) - 0.010) < 1e-4  # 10 px at 0.6 m
