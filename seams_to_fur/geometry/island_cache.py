"""Session-scoped cache of the expensive cut + flood-fill result, so
appearance/metadata operators feel instant.

"Sync piece colors" (and anything else that only needs to know *which cut-
mesh face belongs to which piece*) used to freeze Blender for many seconds
on a dense mesh, even though nothing about the cut had changed, because it
re-ran the full seam-curve -> mesh cut -> flood-fill pipeline from scratch
(geometry.mesh_cut / geometry.islands) - the pipeline the *flatten*
operators exist to run - on every call.

This module removes that cost. It caches, per source object, keyed by a
cheap signature that changes whenever anything the cut depends on changes
(the source mesh's geometry + modifier stack, each seam curve's geometry +
position + modifier stack, the objects those modifiers refer to, the mesh's
scale, and the material-thickness offset), the ``ref_centers`` -
the ``(center_xyz, island_id)`` list on the cut mesh - populated for free by
the flatten/distortion pass that just computed it, so a following color sync
never re-cuts.

A signature miss simply recomputes and re-stores - correctness never
depends on the cache being warm, so a stale entry can only ever cost time,
never correctness. The cache lives in module state for the session only; it
does not survive a file reload (the first post-reload call is just a miss).
"""

import array
import hashlib

# source object session_uid -> {"sig": str, "ref_centers": list|None}
_cache = {}


def _hash_mesh(h, obj):
    """Fold an object's mesh geometry (vertex coords + edge topology) into h."""
    me = getattr(obj, "data", None)
    verts = getattr(me, "vertices", None)
    if verts is None:
        h.update(b"\x00nomesh")
        return
    n = len(verts)
    h.update(n.to_bytes(8, "little"))
    if n:
        buf = array.array("f", bytes(12 * n))
        verts.foreach_get("co", buf)
        h.update(buf.tobytes())
    edges = getattr(me, "edges", None)
    if edges is not None:
        ne = len(edges)
        h.update(ne.to_bytes(8, "little"))
        if ne:
            ebuf = array.array("i", bytes(8 * ne))
            edges.foreach_get("vertices", ebuf)
            h.update(ebuf.tobytes())


# Modifier settings that only affect how the modifier is shown or listed.
_UI_ONLY_MODIFIER_PROPS = {
    "rna_type", "name", "type", "show_expanded", "is_active", "show_on_cage",
    "show_in_editmode", "show_render", "use_pin_to_last", "persistent_uid",
}


def _hash_value(h, value):
    if isinstance(value, float):
        value = round(value, 6) + 0.0  # + 0.0 turns -0.0 into 0.0
    h.update(repr(value).encode())


def _hash_matrix(h, matrix):
    for row in matrix:
        for value in row:
            h.update(b"%.5f," % (round(value, 5) + 0.0))


def _hash_target(h, target, to_local, seen):
    """Fold in something a modifier refers to: for an object, its shape and
    where it sits relative to the source mesh."""
    if not hasattr(target, "matrix_world"):
        h.update(getattr(target, "name", "").encode())
        return
    if target in seen:
        return
    _hash_matrix(h, to_local @ target.matrix_world)
    _hash_object(h, target, to_local, seen)
    for spline in getattr(target.data, "splines", None) or ():
        for point in list(spline.points) + list(spline.bezier_points):
            for attr in ("co", "handle_left", "handle_right"):
                for value in getattr(point, attr, ()):
                    _hash_value(h, value)
    if target.pose is not None:
        for bone in target.pose.bones:
            _hash_matrix(h, bone.matrix)


def _hash_modifiers(h, obj, to_local, seen):
    """Fold an object's modifier stack (types + all editable settings) into h,
    so e.g. a Subdivision Surface level change or a Mirror axis toggle
    invalidates the cache even though it leaves the base mesh untouched."""
    for m in obj.modifiers:
        h.update(m.type.encode())
        h.update(b"\x01" if m.show_viewport else b"\x00")
        for prop in m.bl_rna.properties:
            if prop.identifier in _UI_ONLY_MODIFIER_PROPS:
                continue
            if prop.is_readonly and prop.type != "COLLECTION":
                continue
            try:
                value = getattr(m, prop.identifier)
                if prop.type == "POINTER":
                    if value is not None:
                        _hash_target(h, value, to_local, seen)
                elif prop.type == "COLLECTION":
                    h.update(b"%d" % len(value))
                elif getattr(prop, "is_array", False):
                    # repr() of an array property names it, without its values.
                    for item in value:
                        _hash_value(h, item)
                else:
                    _hash_value(h, value)
            except (AttributeError, TypeError, RuntimeError):
                continue
        if m.type == "NODES":
            # Geometry Nodes inputs are custom properties on the modifier.
            try:
                for key in sorted(m.keys()):
                    value = m[key]
                    h.update(key.encode())
                    if hasattr(value, "bl_rna"):
                        _hash_target(h, value, to_local, seen)
                    else:
                        _hash_value(h, value.to_list() if hasattr(value, "to_list") else value)
            except (AttributeError, TypeError, RuntimeError):
                pass


def _hash_shape_keys(h, obj):
    keys = getattr(obj.data, "shape_keys", None)
    for key in keys.key_blocks if keys is not None else ():
        _hash_value(h, 0.0 if key.mute else key.value)


def _hash_object(h, obj, to_local, seen):
    seen.append(obj)
    _hash_mesh(h, obj)
    _hash_shape_keys(h, obj)
    _hash_modifiers(h, obj, to_local, seen)


def compute_signature(mesh_obj, seam_curves):
    """Object positions are taken relative to the source mesh, so moving
    everything together changes nothing, but moving one seam does. Objects'
    matrix_world must be current - call view_layer.update() first if
    something may have been moved by a script."""
    h = hashlib.blake2b(digest_size=16)
    to_local = mesh_obj.matrix_world.inverted_safe()
    seen = []
    _hash_object(h, mesh_obj, to_local, seen)
    for value in mesh_obj.matrix_world.to_scale():
        _hash_value(h, round(value, 5))
    thickness_mm = getattr(mesh_obj, "seams_to_fur_thickness_mm", 0.0)
    _hash_value(h, thickness_mm)
    if thickness_mm:
        import bpy

        _hash_value(h, bpy.context.scene.unit_settings.scale_length)
    for c in sorted(seam_curves, key=lambda o: o.name):
        _hash_matrix(h, to_local @ c.matrix_world)
        _hash_object(h, c, to_local, seen)
    return h.hexdigest()


def _ref_centers_from(bm, face_island):
    bm.faces.ensure_lookup_table()
    return [
        (tuple(bm.faces[f_idx].calc_center_median()), island_id)
        for f_idx, island_id in face_island.items()
    ]


def store_from_islands(mesh_obj, seam_curves, bm, face_island):
    """Cache the face->island mapping a flatten/distortion pass just computed,
    so a following color sync can reuse it instead of re-cutting."""
    sig = compute_signature(mesh_obj, seam_curves)
    _cache[mesh_obj.session_uid] = {
        "sig": sig,
        "ref_centers": _ref_centers_from(bm, face_island),
    }


def is_cut_cached(mesh_obj, seam_curves):
    """True if a previously-stored cut (ref_centers) is still valid for the
    current signature - i.e. a caller that needs real per-face island
    membership can skip re-cutting entirely and reuse whatever it built off
    that earlier cut (e.g. a cut-preview object's existing per-face
    material assignments are still correct)."""
    sig = compute_signature(mesh_obj, seam_curves)
    entry = _cache.get(mesh_obj.session_uid)
    return entry is not None and entry["sig"] == sig and entry.get("ref_centers") is not None


def invalidate(mesh_obj):
    _cache.pop(mesh_obj.session_uid, None)


def clear():
    _cache.clear()
