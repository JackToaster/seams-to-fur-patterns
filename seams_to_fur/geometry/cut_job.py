"""Cutting a mesh along its seams, from plain data to plain data.

Everything Blender knows is read into a job beforehand (operators.cutting),
so the job can be done right here or handed to another process
(cut_worker.py), and gives the same result either way.
"""

import bmesh
from mathutils import Matrix, Vector

from . import holes, islands, mesh_cut, seam_network


def _build_bmesh(job, scale):
    """The mesh, triangulated, in sized space and shelled outward by the
    material thickness."""
    bm = bmesh.new()
    verts = [bm.verts.new(co) for co in job["verts"]]
    for a, b in job["edges"]:
        bm.edges.new((verts[a], verts[b]))
    for face in job["faces"]:
        try:
            bm.faces.new([verts[i] for i in face])
        except ValueError:
            pass  # the same face twice
    bm.verts.index_update()
    bm.normal_update()

    # Triangulate up front: geometry.mesh_cut's face-walking cut assumes
    # each face is planar (it projects points into a 2D basis derived from
    # the face's own normal+one vertex) to test path/edge crossings - a
    # generative modifier stack (Subdivision Surface, geometry nodes) can
    # leave genuinely non-planar n-gons, where that 2D projection doesn't
    # faithfully represent the face's real shape and can miss a crossing
    # that's geometrically really there (confirmed on a real mesh: several
    # percent of seam segments silently failed to find any exit on such
    # faces). Triangles are always exactly planar, removing the ambiguity
    # at the source rather than working around it in the cutter.
    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    for v in bm.verts:
        v.co = scale @ v.co
    if scale.determinant() < 0.0:
        # Mirrors the shape without reversing its faces, which would leave
        # the pattern seen from the inside.
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.normal_update()

    thickness = job["thickness"]
    if thickness:
        offsets = [v.normal * thickness for v in bm.verts]
        for v, offset in zip(bm.verts, offsets):
            v.co += offset
        bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def run(job, progress=lambda fraction: None):
    """job, in lists, tuples and numbers only (sized space is explained in
    operators.cutting):

    name, verts, edges, faces: the evaluated mesh, in local space
    scale: 3x3 matrix from there to sized space
    thickness: how far to shell it outward
    skeletons: a (vertices, edges) pair per seam, in sized space
    segment_length: how finely seams are resampled
    mirror: (point, normal, merge distance) of its mirror plane, or None

    Returns a dict: islands, a list of (verts, faces, centroid, hash, problem,
    area) - problem says why it can't be flattened, or is empty - and seam_runs."""
    scale = Matrix(job["scale"])
    to_local = scale.inverted()
    skeletons = [([Vector(v) for v in verts], edges) for verts, edges in job["skeletons"]]
    segment_length = job["segment_length"]
    bm = _build_bmesh(job, scale)
    try:
        if skeletons:
            oversized = mesh_cut.check_oversized_faces(bm, segment_length)
            if oversized:
                print(
                    f"Seams to Fur Patterns: '{job['name']}' has {oversized} face(s) much larger than its "
                    f"seams' resample spacing ({segment_length:.4g}) - the cut may follow the seams' "
                    f"curvature less precisely than the preview suggests there. Consider subdividing the mesh more."
                )
            mirror = job["mirror"] and (Vector(job["mirror"][0]), Vector(job["mirror"][1]), job["mirror"][2])
            seam_network.cut_seams(bm, skeletons, segment_length, mirror, progress)

        seam_edges = mesh_cut.seam_edge_indices(bm)
        face_island, count = islands.isolate_islands(bm, seam_edges)
        if skeletons:
            # A cut can leave slivers on strongly curved surfaces. Fold
            # anything implausibly small back into its real neighbor.
            seam_edges = islands.merge_small_islands(bm, face_island, seam_edges, (segment_length * 0.25) ** 2)
            count = len(set(face_island.values()))

        faces_of = [[] for _ in range(count)]
        for face_index, island_id in face_island.items():
            faces_of[island_id].append(face_index)
        made = []
        for face_indices in faces_of:
            verts, faces = islands.split_island_for_flatten(bm, face_indices, seam_edges)
            centroid = to_local @ islands.island_centroid(bm, face_indices)
            area = sum(bm.faces[i].calc_area() for i in face_indices)
            try:
                holes.find_holes(verts, faces)
                problem = ""
            except islands.TopologyError as exc:
                problem = str(exc)
            made.append((verts, faces, tuple(centroid), islands.island_hash(verts, faces), problem, area))
        runs = {
            pair: [[tuple(to_local @ co) for co in run] for run in pair_runs]
            for pair, pair_runs in islands.find_seam_partners(bm, face_island, seam_edges).items()
        }
    finally:
        bm.free()
    return {"islands": made, "seam_runs": runs}
