"""Per-part signed distance of idealised observations to the fitted and GT posed meshes."""
import json, sys
import numpy as np, open3d as o3d, open3d.core as o3c
sys.argv = [sys.argv[0], sys.argv[1], "40"]
exec(open("scripts/fit_ideal.py").read().split("body = Body()")[0])
from bodyscan.body import Body
b = Body(); r = np.load(f"{work}/fit_ideal.npz")
idx = b.model.vertex_bone_indices.numpy(); w = b.model.vertex_bone_weights.numpy()
dom = np.array(b.bone_labels)[idx[np.arange(len(idx)), w.argmax(1)]]
group = lambda l: l.split(".")[0].rstrip("0123456789").split("-")[0]
def sdist(V, P):
    sc = o3d.t.geometry.RaycastingScene(); m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3c.Tensor(V.astype(np.float32)); m.triangle.indices = o3c.Tensor(b.faces_np.astype(np.uint32)); sc.add_triangles(m)
    a = sc.compute_closest_points(o3c.Tensor(P))
    sd = sc.compute_signed_distance(o3c.Tensor(P)).numpy()
    tri = a["primitive_ids"].numpy()
    return sd, b.faces_np[tri, 0]
acc = {}
for k, f in enumerate(frames):
    for name, V in (("fit", r["posed"][k]), ("gt", d["posed"][f.index])):
        sd, v0 = sdist(V, f.pts)
        g = np.array([group(x) for x in dom[v0]])
        for gg in np.unique(g):
            acc.setdefault((name, gg), []).append(sd[g == gg])
for gg in sorted({k[1] for k in acc}):
    a = np.concatenate(acc[("fit", gg)]); c = np.concatenate(acc[("gt", gg)])
    if len(a) > 2000:
        print(f"{gg:12s} n={len(a):7d}  data-vs-fit mean {a.mean()*1000:+.2f} mm  (median {np.median(a)*1000:+.2f})   data-vs-gt mean {c.mean()*1000:+.2f}")
