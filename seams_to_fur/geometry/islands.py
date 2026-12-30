"""Pattern islands: the parts a mesh falls into once its seams are cut
(geometry.seam_network), and the geometry of each one to be flattened.

Works on the cut BMesh. Reconciling islands with the piece list the user
sees is operators.pieces' job.
"""

import hashlib
from collections import Counter

import numpy as np
from mathutils import Vector


class TopologyError(Exception):
    """Raised when a mesh can't be cut, or an island isn't valid disk
    topology for flattening."""


def isolate_islands(bm, seam_edge_indices):
    """Flood-fill faces into islands, treating seam_edge_indices as barriers.

    Returns a dict: face_index -> island_id (0-based, contiguous).
    """
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    seam_set = set(seam_edge_indices)

    face_island = {}
    island_id = 0
    for start_face in bm.faces:
        if start_face.index in face_island:
            continue
        stack = [start_face]
        face_island[start_face.index] = island_id
        while stack:
            f = stack.pop()
            for e in f.edges:
                if e.index in seam_set:
                    continue
                for nf in e.link_faces:
                    if nf.index not in face_island:
                        face_island[nf.index] = island_id
                        stack.append(nf)
        island_id += 1

    return face_island, island_id


def merge_small_islands(bm, face_island, seam_edge_indices, min_area):
    """Merges any island whose total face area is below min_area into
    whichever neighboring island it shares the most (seam) boundary with.

    A safety-net bodge for degenerate thin sliver islands (numerical
    artifacts of cutting, not intended pattern pieces) rather than
    something expected to trigger often. Small stray islands are folded
    back into their real neighbor and the seam edges between them are
    dropped, since they're
    no longer a genuine island boundary.

    Mutates face_island in place (island ids remain contiguous 0..N-1
    after merging/renumbering). Returns the updated seam edge index set.
    """
    bm.faces.ensure_lookup_table()
    seam_set = set(seam_edge_indices)

    island_faces = {}
    for f_idx, isl in face_island.items():
        island_faces.setdefault(isl, []).append(f_idx)
    island_area = {isl: sum(bm.faces[f].calc_area() for f in faces) for isl, faces in island_faces.items()}

    changed = True
    while changed:
        changed = False
        for isl, area in list(island_area.items()):
            if area >= min_area or len(island_area) <= 1:
                continue

            neighbor_votes = {}
            for f_idx in island_faces[isl]:
                for e in bm.faces[f_idx].edges:
                    if e.index not in seam_set:
                        continue
                    for nf in e.link_faces:
                        nf_isl = face_island.get(nf.index)
                        if nf_isl is not None and nf_isl != isl:
                            neighbor_votes[nf_isl] = neighbor_votes.get(nf_isl, 0) + 1
            if not neighbor_votes:
                continue

            target = max(neighbor_votes, key=neighbor_votes.get)
            # Only the seam between the two goes. The target can have cuts
            # of its own (a dart, or the slit that opens up a tube).
            for f_idx in island_faces[isl]:
                for e in bm.faces[f_idx].edges:
                    if any(face_island.get(lf.index) == target for lf in e.link_faces):
                        seam_set.discard(e.index)
            for f_idx in island_faces[isl]:
                face_island[f_idx] = target
            island_faces[target].extend(island_faces[isl])
            island_area[target] += area
            del island_faces[isl]
            del island_area[isl]

            changed = True

    remap = {old: new for new, old in enumerate(sorted(island_area.keys()))}
    for f_idx in list(face_island.keys()):
        face_island[f_idx] = remap[face_island[f_idx]]

    return seam_set


def split_island_for_flatten(bm, island_face_indices, seam_edge_indices):
    """Build the vertex/face lists to send to the flattening backend for one
    island, duplicating vertices along any seam edges that are *internal* to
    the island (e.g. a dart/slit cut that doesn't fully separate it into two
    islands) so the two sides of the cut can actually open up into a gap
    when flattened, instead of BFF seeing a fully-connected mesh and folding
    the "cut" shut.

    Boundary-of-island seam edges (where the seam separates this island from
    a *different* island) don't need special handling here - they're already
    single-sided since only this island's faces are included - but passing
    the full resolved seam edge set is harmless for those too: the
    wedge-grouping below degenerates to a single wedge whenever a vertex's
    other seam-adjacent faces simply aren't part of this island.
    """
    seam_set = set(seam_edge_indices)
    island_face_set = set(island_face_indices)

    vert_faces = {}
    for f_idx in island_face_indices:
        face = bm.faces[f_idx]
        for v in face.verts:
            vert_faces.setdefault(v.index, []).append(face)

    # (vert_index, face_index) -> wedge id, grouping a vertex's incident
    # island faces via face-adjacency that doesn't cross a seam edge at
    # that vertex - the same barrier-flood-fill idea as isolate_islands,
    # just scoped to one vertex's face fan instead of the whole mesh.
    wedge_of = {}
    for v_idx, faces in vert_faces.items():
        visited = {}
        next_wedge = 0
        for f in faces:
            if f.index in visited:
                continue
            stack = [f]
            visited[f.index] = next_wedge
            while stack:
                cur = stack.pop()
                for e in cur.edges:
                    if v_idx not in (e.verts[0].index, e.verts[1].index):
                        continue
                    if e.index in seam_set:
                        continue
                    for nf in e.link_faces:
                        if nf.index in island_face_set and nf.index not in visited:
                            visited[nf.index] = next_wedge
                            stack.append(nf)
            next_wedge += 1
        for f_idx2, wid in visited.items():
            wedge_of[(v_idx, f_idx2)] = wid

    local_index = {}
    verts_list = []
    faces_local = []
    for f_idx in island_face_indices:
        face = bm.faces[f_idx]
        local_face = []
        for v in face.verts:
            key = (v.index, wedge_of[(v.index, f_idx)])
            if key not in local_index:
                local_index[key] = len(verts_list)
                verts_list.append(tuple(v.co))
            local_face.append(local_index[key])
        faces_local.append(local_face)

    return verts_list, faces_local


def validate_disk_topology(faces):
    """Check that faces (lists of vertex indices, as returned by
    split_island_for_flatten) form a single disk: manifold, one boundary
    loop, no holes. Raises TopologyError with a human-readable reason if
    not, rather than letting bad topology reach the flattening backend.

    Works on the split island, not the raw one, because a cut inside an
    island changes its topology: a tube with one lengthwise seam is a ring
    until the seam's vertices are duplicated, and a disk after.
    """
    verts = set()
    edges = Counter()
    for face in faces:
        verts.update(face)
        edges.update(frozenset((face[i], face[(i + 1) % len(face)])) for i in range(len(face)))

    worst = max(edges.values(), default=0)
    if worst > 2:
        raise TopologyError(
            f"Island has a non-manifold edge (shared by {worst} faces); "
            f"clean up the mesh before flattening"
        )

    if all(count == 2 for count in edges.values()):
        raise TopologyError(
            "Island has no boundary (it wraps around closed, e.g. an "
            "un-seamed sphere) - add a seam curve to cut it open"
        )

    # Euler characteristic V - E + F is 1 for a disk with one boundary loop.
    euler = len(verts) - len(edges) + len(faces)
    if euler != 1:
        raise TopologyError(
            f"Island is not a single disk (Euler characteristic {euler}, "
            f"expected 1) - it likely has a hole or multiple boundary loops; "
            f"add another seam curve to split it further"
        )


def island_centroid(bm, face_indices):
    total = Vector((0.0, 0.0, 0.0))
    for f_idx in face_indices:
        total += bm.faces[f_idx].calc_center_median()
    return total / len(face_indices)


def island_hash(verts, faces):
    """A fingerprint of one island's geometry, as split_island_for_flatten
    returned it. Changes whenever the pattern piece's shape would: a seam or
    dart moving, the source mesh being edited, or the object being rescaled.
    Rounded, so float noise can't change it."""
    digest = hashlib.sha1()
    digest.update((np.round(np.array(verts, np.float64), 6) + 0.0).tobytes())  # + 0.0 turns -0.0 into 0.0
    digest.update(np.array([len(face) for face in faces], np.int32))
    digest.update(np.array([i for face in faces for i in face], np.int32))
    return digest.hexdigest()


def _chain_edges_into_runs(edges):
    """Groups a flat set of BMEdge (all known to lie on the same piece-to-
    piece boundary) into ordered polyline runs by walking shared vertices.
    Handles simple open chains and (starting from an arbitrary vertex)
    closed loops; a real branching junction (three-plus pieces meeting at
    one point) would produce more than one run through the branch point
    rather than a single correct traversal - an accepted MVP limitation,
    same spirit as the notch-placement rules that consume this."""
    adjacency = {}
    for edge in edges:
        v0, v1 = edge.verts
        adjacency.setdefault(v0, []).append(v1)
        adjacency.setdefault(v1, []).append(v0)

    def edge_key(a, b):
        return frozenset((a.index, b.index))

    visited_edges = set()
    endpoints = [v for v, neighbors in adjacency.items() if len(neighbors) == 1]
    other_verts = [v for v in adjacency if v not in endpoints]

    runs = []
    for start in endpoints + other_verts:
        for first_neighbor in list(adjacency.get(start, [])):
            key = edge_key(start, first_neighbor)
            if key in visited_edges:
                continue
            visited_edges.add(key)
            run = [start, first_neighbor]
            cur = first_neighbor
            while True:
                nexts = [n for n in adjacency.get(cur, []) if edge_key(cur, n) not in visited_edges]
                if not nexts or cur is start:
                    break
                nxt = nexts[0]
                visited_edges.add(edge_key(cur, nxt))
                run.append(nxt)
                cur = nxt
            runs.append(run)
    return runs


def find_seam_partners(bm, face_island, seam_edge_indices):
    """Groups resolved seam edges that separate two *different* islands
    (the sewn boundary between two pattern pieces, as opposed to an
    internal dart/slit seam or the mesh's own true boundary, which
    split_island_for_flatten already handles separately) into contiguous
    runs per (island_a, island_b) pair - the piece-to-piece adjacency data
    notch placement needs.

    Returns {(island_a, island_b): [run, run, ...]} with island_a <
    island_b, each run an ordered list of bm.verts.co (mathutils.Vector,
    in the evaluated mesh's own local space) tracing that shared edge
    chain from one end to the other. Positions, not vertex indices -
    see SeamsToFurSeamPartner's docstring for why a raw index doesn't survive
    the flatten pipeline's own vertex duplication."""
    bm.edges.ensure_lookup_table()

    edges_by_pair = {}
    for e_idx in seam_edge_indices:
        edge = bm.edges[e_idx]
        faces = edge.link_faces
        if len(faces) != 2:
            continue
        isl0 = face_island.get(faces[0].index)
        isl1 = face_island.get(faces[1].index)
        if isl0 is None or isl1 is None or isl0 == isl1:
            continue
        pair = (isl0, isl1) if isl0 < isl1 else (isl1, isl0)
        edges_by_pair.setdefault(pair, []).append(edge)

    result = {}
    for pair, edges in edges_by_pair.items():
        runs = _chain_edges_into_runs(edges)
        result[pair] = [[v.co.copy() for v in run] for run in runs]
    return result
