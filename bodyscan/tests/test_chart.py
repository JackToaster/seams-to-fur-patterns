import numpy as np
import pytest
import torch

from bodyscan.chart import ITEMS, _keys, build_html, overlaps
from bodyscan.measure import measure, path_length


@pytest.fixture(scope="module")
def posed():
    """Default body in Anny's identity pose with one arm swung, as (verts, heads, body)."""
    from bodyscan.body import POSE_BONES, Body

    body = Body()
    rest = body.rest(torch.full((len(body.phenotype_labels),), 0.5), torch.zeros(len(body.local_labels)))
    bones = torch.zeros(1, len(POSE_BONES), 3)
    bones[0, POSE_BONES.index("upperarm01.L"), 1] = 0.2
    z = torch.zeros(1, 3)
    v, bp = body.posed(rest, rest["rest_vertices"][0], body.pose_matrices(z, z, bones))
    return v[0].numpy().astype(float), bp[0, :, :3, 3].numpy(), body


def test_drawn_paths_have_the_reported_length(posed):
    V, heads, body = posed
    m = measure(V, body, heads)
    assert set(m["geometry"]) == set(m["cm"])
    for k, g in m["geometry"].items():
        assert abs(100 * path_length(g) - m["cm"][k]) <= 0.0051, k  # reported to 0.01 cm
        if g["closed"]:
            assert np.abs((g["path"] - g["origin"]) @ g["normal"]).max() < 1e-6, k  # lies in its plane


def test_chart_lists_everything_without_label_overlaps(posed):
    V, heads, body = posed
    doc, pages = build_html(V, heads, body, "test <body>")
    assert {key for i in ITEMS for key, _ in _keys(i)} == set(measure(V, body, heads)["cm"])
    assert len(pages) == 3 and not any(overlaps(p) for p in pages)
    for p in (q for page in pages for q in page):
        x0, y0, x1, y1 = p.rect()
        assert 0 <= x0 and x1 <= 192 and y0 >= 0, p.text  # on the page
    assert "standing pose" in doc and "test &lt;body&gt;" in doc and ">n/a<" not in doc
