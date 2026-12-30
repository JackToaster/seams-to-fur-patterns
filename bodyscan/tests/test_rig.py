import shutil

import numpy as np
import pytest
import torch

from bodyscan.body import Body
from bodyscan.fit import FitConfig, Fitter
from bodyscan.points import FramePoints
from bodyscan.rig import export_rig, rig_data


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A made-up fit: odd shape, bent and leaning."""
    d = tmp_path_factory.mktemp("rig")
    p = np.zeros((10, 3), np.float32)
    f = Fitter(Body(), [FramePoints(0, 0.0, np.eye(4), p, p)], FitConfig(), stop_yaw=[0.0])
    rng = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for q, s in ((f.phen_logit, 0.5), (f.local_raw, 0.3), (f.bones, 0.15), (f.root_rot, 0.1), (f.offsets, 0.002)):
            q.copy_(s * torch.randn(q.shape, generator=rng))
    np.savez(d / "fit.npz", **{k: v for k, v in f.result().items() if isinstance(v, np.ndarray)})
    return d


def test_bone_motions_reproduce_the_fitted_poses(folder):
    d = rig_data(folder, Body())
    assert d["quads"].shape == (13710, 4)
    assert np.allclose(d["weights"].sum(1), 1, atol=1e-5)
    for D, want in zip(d["poses"], d["pose_verts"]):
        v = np.einsum("vk,vkab,vb->va", d["weights"], D[d["weight_bones"]][..., :3, :], np.c_[d["verts"], np.ones(len(d["verts"]))])
        assert np.abs(v - want).max() < 1e-4
        assert abs(want[:, 2].min()) < 1e-6
    assert (np.linalg.norm(d["tails"] - d["heads"], axis=1) > 0.004).all()


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_blender_file_matches_the_fit(folder):
    lines = []
    f = export_rig(folder, log=lines.append)  # raises if any pose is over 0.5 mm off
    assert f.exists() and "13710 quads" in lines[0]
