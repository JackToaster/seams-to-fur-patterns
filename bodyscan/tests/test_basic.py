import numpy as np
import pytest
import torch

from bodyscan.points import discontinuity_mask, point_map
from bodyscan.seq import Intrinsics, Sequence, SequenceWriter


def test_sequence_roundtrip(tmp_path):
    intr = Intrinsics(64, 40, 50.0, 50.0, 31.5, 19.5)
    w = SequenceWriter(tmp_path / "s", intr, 1000.0, source="test")
    rgb = np.random.default_rng(0).integers(0, 255, (40, 64, 3), dtype=np.uint8)
    depth = np.full((40, 64), 1.234, np.float32)
    w.add(rgb, depth, t=0.5)
    w.close()
    s = Sequence.load(tmp_path / "s")
    assert len(s) == 1
    assert np.array_equal(s.color(0), rgb)
    assert np.allclose(s.depth(0), 1.234, atol=5e-4)
    assert s.timestamp(0) == 0.5
    assert s.intrinsics == intr


def test_point_map_pixel_centres():
    intr = Intrinsics(5, 3, 10.0, 10.0, 2.0, 1.0)
    P = point_map(np.ones((3, 5), np.float32), intr)
    assert np.allclose(P[1, 2], [0, 0, 1])  # principal point -> optical axis
    assert np.allclose(P[1, 3], [0.1, 0, 1])


def test_discontinuity_mask():
    d = np.ones((20, 20), np.float32)
    d[:, 10:] = 2.0
    m = discontinuity_mask(d, jump=0.03, px=2)
    assert m[:, 8:12].all() and not m[:, :6].any() and not m[:, 14:].any()


@pytest.fixture(scope="module")
def body():
    from bodyscan.body import Body

    return Body()


def test_identity_pose_is_close_to_rest(body):
    ph = torch.full((len(body.phenotype_labels),), 0.5)
    lc = torch.zeros(len(body.local_labels))
    rest = body.rest(ph, lc)
    z = torch.zeros(1, 3)
    P = body.pose_matrices(z, z, torch.zeros(1, len(body.pose_bone_index), 3))
    v, _ = body.posed(rest, rest["rest_vertices"][0], P)
    # Anny's identity pose is the rest mesh up to a root translation and small
    # bone-orientation differences (the reason synthetic GT uses gt_stance)
    d = v[0] - rest["rest_vertices"][0]
    assert (d - d.mean(0)).norm(dim=1).max() < 0.03


def test_default_body_measurements_are_plausible(body):
    from bodyscan.measure import measure

    ph = torch.full((len(body.phenotype_labels),), 0.5)
    rest = body.rest(ph, torch.zeros(len(body.local_labels)))
    m = measure(rest["rest_vertices"][0].numpy().astype(float), body, rest["rest_bone_heads"][0].numpy())["cm"]
    assert 150 < m["stature"] < 175
    assert m["waist"] < m["hip"] and m["waist"] < m["bust"]
    assert 30 < m["neck"] < 45 and 50 < m["head"] < 62
    assert m["wrist_left"] < m["elbow_left"] < m["bicep_left"] + 2
    assert abs(m["thigh_left"] - m["thigh_right"]) < 0.01  # default body is symmetric
