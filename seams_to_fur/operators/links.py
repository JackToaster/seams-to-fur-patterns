"""How generated objects, seam curves, pieces and collections find each other.

Objects are linked by pointer (an ID-valued custom property, or a piece's
own PointerProperty), pieces by UUID - never by name, so renaming a mesh, a
piece or a seam can't silently disconnect anything. Blender also remaps
these pointers when linked objects are duplicated together, so a mesh
duplicated along with its seams gets its own working set.

A pointer counts as a user of the object it refers to: deleting that object
in the viewport takes it out of the scene but leaves it in bpy.data. So
every lookup here also requires the object to still be in a scene.

Files saved before this module existed store object *names* in the same
properties. migrate() converts them (on file load, and before every cut);
until it has run, the lookups below still understand a stored name.
"""

import uuid as uuid_mod

import bpy
from bpy.app.handlers import persistent

from . import collections

# On a seam curve: the mesh it cuts.
SEAM_SOURCE_PROP = "seams_to_fur_seam_source_object"
# On every other generated object and per-mesh collection: its source mesh.
SOURCE_PROP = "seams_to_fur_source_object"
PIECE_UUID_PROP = "seams_to_fur_piece_uuid"
# On a seam's display tube: the seam curve it traces.
SEAM_CURVE_PROP = "seams_to_fur_seam_curve"
# On a per-mesh collection: its name prefix. On a grain arrow: which arrow.
KIND_PROP = "seams_to_fur_kind"

SEAM_CURVE_COLLECTION = "STF Seam Curves"
TUBE_COLLECTION = "STF Seam Curve Tubes"
TUBE_SUFFIX = ".tube"
GRAIN_ARROW_COLLECTION = "STF Grain Directions"

PATTERN_COLLECTION_PREFIX = "STF Pattern — "
PREVIEW_COLLECTION_PREFIX = "STF Sliced — "
_MESH_COLLECTION_PREFIXES = (PATTERN_COLLECTION_PREFIX, PREVIEW_COLLECTION_PREFIX)
# Previews that used to be sets of objects of their own.
_RETIRED_COLLECTION_PREFIXES = ("STF Cut — ", "STF Distortion — ")

# On a preview collection: the signature of the cut it shows.
PREVIEW_SIGNATURE_PROP = "seams_to_fur_preview_signature"
# On a 3D piece object: the hash of the island it shows.
ISLAND_HASH_PROP = "seams_to_fur_island_hash"
# On a 3D piece object: why that island can't be flattened, or empty.
PROBLEM_PROP = "seams_to_fur_problem"

ARROW_CURVED = "GRAIN_ARROW"
ARROW_FLAT = "FLAT_GRAIN_ARROW"


def in_scene(obj):
    return obj is not None and any(scene.objects.get(obj.name) == obj for scene in bpy.data.scenes)


def object_by_uid(session_uid):
    """An object again after an undo, which replaces all of them."""
    return next((obj for obj in bpy.data.objects if obj.session_uid == session_uid), None)


def _linked(owner, prop):
    value = owner.get(prop)
    if isinstance(value, str):
        value = bpy.data.objects.get(value)
    return value


def source_mesh(obj):
    """The source mesh a generated object belongs to, or None if it isn't
    a generated object or its mesh has been deleted."""
    mesh_obj = _linked(obj, SOURCE_PROP) or _linked(obj, SEAM_SOURCE_PROP)
    return mesh_obj if mesh_obj is not None and mesh_obj.type == "MESH" and in_scene(mesh_obj) else None


def is_seam_curve(obj):
    return obj is not None and SEAM_SOURCE_PROP in obj


def find_seam_curves(mesh_obj):
    coll = bpy.data.collections.get(SEAM_CURVE_COLLECTION)
    if coll is None:
        return []
    return [o for o in coll.objects if _linked(o, SEAM_SOURCE_PROP) == mesh_obj]


def tube_for(curve_obj):
    coll = bpy.data.collections.get(TUBE_COLLECTION)
    if coll is None:
        return None
    for obj in coll.objects:
        if obj.get(SEAM_CURVE_PROP) == curve_obj:
            return obj
    legacy = coll.objects.get(curve_obj.name + TUBE_SUFFIX)
    return legacy if legacy is not None and SEAM_CURVE_PROP not in legacy else None


def orphan_tubes():
    """Display tubes whose seam has been deleted. Read-only and cheap, so
    fine to call from a depsgraph handler."""
    coll = bpy.data.collections.get(TUBE_COLLECTION)
    if coll is None:
        return []
    orphans = []
    for obj in coll.objects:
        if SEAM_CURVE_PROP in obj:
            curve_obj = obj[SEAM_CURVE_PROP]
        elif obj.name.endswith(TUBE_SUFFIX):  # from before tubes had a pointer
            curve_obj = bpy.data.objects.get(obj.name[: -len(TUBE_SUFFIX)])
        else:
            continue  # something the user put there
        if obj.is_editable and not in_scene(curve_obj):
            orphans.append(obj)
    return orphans


def remove_orphan_tubes():
    for tube in orphan_tubes():
        mesh = tube.data
        bpy.data.objects.remove(tube, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)


# --- Per-mesh collections ----------------------------------------------------


def get_collection(prefix, mesh_obj):
    for coll in bpy.data.collections:
        if coll.get(KIND_PROP) == prefix and coll.get(SOURCE_PROP) == mesh_obj:
            return coll
    legacy = bpy.data.collections.get(f"{prefix}{mesh_obj.name}")
    return legacy if legacy is not None and KIND_PROP not in legacy else None


def get_or_create_collection(context, prefix, mesh_obj):
    name = f"{prefix}{mesh_obj.name}"
    coll = get_collection(prefix, mesh_obj)
    if coll is None:
        coll = bpy.data.collections.new(name)
    elif coll.name != name and name not in bpy.data.collections:
        coll.name = name  # the mesh was renamed
    coll[KIND_PROP] = prefix
    coll[SOURCE_PROP] = mesh_obj
    collections.ensure_under_root(context, coll)
    return coll


def tag(obj, mesh_obj, piece=None):
    obj[SOURCE_PROP] = mesh_obj
    if piece is not None:
        obj[PIECE_UUID_PROP] = piece.uuid


def preview_objects(mesh_obj):
    """All of the mesh's 3D piece objects."""
    coll = get_collection(PREVIEW_COLLECTION_PREFIX, mesh_obj)
    if coll is None:
        return []
    return [obj for obj in coll.objects if obj.type == "MESH" and _linked(obj, SOURCE_PROP) == mesh_obj]


def preview_object(mesh_obj, piece):
    """piece's 3D object, if the preview has been built."""
    return next((obj for obj in preview_objects(mesh_obj) if obj.get(PIECE_UUID_PROP) == piece.uuid), None)


def preview_labels(mesh_obj):
    """The markers on pieces that can't be flattened, and on gaps in seams."""
    coll = get_collection(PREVIEW_COLLECTION_PREFIX, mesh_obj)
    if coll is None:
        return []
    return [obj for obj in coll.objects if obj.type == "EMPTY" and _linked(obj, SOURCE_PROP) == mesh_obj]


def remove_preview(mesh_obj):
    coll = get_collection(PREVIEW_COLLECTION_PREFIX, mesh_obj)
    if coll is not None:
        _remove_collection(coll, mesh_obj)


def _remove_collection(coll, mesh_obj):
    """Deletes a preview collection and the objects this add-on put in it."""
    for obj in list(coll.objects):
        if _linked(obj, SOURCE_PROP) == mesh_obj:
            bpy.data.objects.remove(obj, do_unlink=True)
    if not coll.objects and not coll.children:
        bpy.data.collections.remove(coll)


# --- Flattened pieces --------------------------------------------------------


def flat_object(mesh_obj, piece):
    """The piece's flattened object, or None if it has none of its own - a
    duplicated mesh's pieces still point at the original's."""
    obj = piece.flat_object or (bpy.data.objects.get(piece.flattened_object) if piece.flattened_object else None)
    if obj is None or obj.type != "MESH" or _linked(obj, SOURCE_PROP) != mesh_obj or not in_scene(obj):
        return None
    return obj


def cut_line(mesh_obj, piece):
    obj = piece.cut_line or (bpy.data.objects.get(piece.cut_line_object) if piece.cut_line_object else None)
    flat_obj = flat_object(mesh_obj, piece)
    if obj is None or obj.type != "CURVE" or flat_obj is None or obj.parent != flat_obj or not in_scene(obj):
        return None
    return obj


def grain_arrow(mesh_obj, piece, kind):
    coll = bpy.data.collections.get(GRAIN_ARROW_COLLECTION)
    if coll is None:
        return None
    for obj in coll.objects:
        if (
            obj.get(KIND_PROP) == kind
            and obj.get(PIECE_UUID_PROP) == piece.uuid
            and obj.get(SOURCE_PROP) == mesh_obj
        ):
            return obj
    return None


# --- Lifecycle ---------------------------------------------------------------


def _remove(obj, mesh_obj):
    view_layer = bpy.context.view_layer
    if view_layer is not None and view_layer.objects.active == obj:
        # Don't leave the panel with nothing selected.
        view_layer.objects.active = mesh_obj if mesh_obj.name in view_layer.objects else None
    bpy.data.objects.remove(obj, do_unlink=True)


def owned_flat_objects(mesh_obj):
    """{piece uuid: [its flat object and cut line, whichever exist]}"""
    return {
        piece.uuid: [o for o in (cut_line(mesh_obj, piece), flat_object(mesh_obj, piece)) if o is not None]
        for piece in mesh_obj.seams_to_fur_pieces
    }


def remove_orphans(mesh_obj, flat_objects_before):
    """Deletes generated objects of pieces that no longer exist.
    flat_objects_before is owned_flat_objects() from before the pieces were
    re-synced: flat pieces are only deleted if the piece itself pointed at
    them, so a copy the user made of one is left alone."""
    current = {p.uuid for p in mesh_obj.seams_to_fur_pieces}
    doomed = [o for uuid, objs in flat_objects_before.items() if uuid not in current for o in objs]

    colls = [
        get_collection(PREVIEW_COLLECTION_PREFIX, mesh_obj),
        bpy.data.collections.get(GRAIN_ARROW_COLLECTION),
    ]
    for coll in colls:
        if coll is None:
            continue
        for obj in coll.objects:
            uuid = obj.get(PIECE_UUID_PROP)
            if uuid and uuid not in current and _linked(obj, SOURCE_PROP) == mesh_obj:
                doomed.append(obj)
    for obj in doomed:
        _remove(obj, mesh_obj)


def ensure_own_identity(mesh_obj):
    """Gives mesh_obj's pieces new UUIDs if another mesh shares them, which
    is what duplicating a mesh does. Shared UUIDs would mean shared
    materials and flat pieces, so editing one would change the other. The
    mesh that owns the existing flat pieces keeps its UUIDs."""
    pieces = mesh_obj.seams_to_fur_pieces
    uuids = {p.uuid for p in pieces if p.uuid}
    sharers = [
        o
        for o in bpy.data.objects
        if o != mesh_obj and any(p.uuid in uuids for p in o.seams_to_fur_pieces) and in_scene(o)
    ]
    if not sharers:
        return

    def owns_flat(obj):
        return any(flat_object(obj, p) is not None for p in obj.seams_to_fur_pieces)

    if owns_flat(mesh_obj) and not any(owns_flat(o) for o in sharers):
        return

    new_uuid = {}
    for piece in pieces:
        flat_obj = flat_object(mesh_obj, piece)
        cut_obj = cut_line(mesh_obj, piece)
        old = piece.uuid
        piece.uuid = new_uuid[old] = str(uuid_mod.uuid4())
        piece.flat_object, piece.cut_line = flat_obj, cut_obj
        piece.flattened_object = piece.cut_line_object = ""
        if flat_obj is not None:
            flat_obj[PIECE_UUID_PROP] = piece.uuid

    preview = get_collection(PREVIEW_COLLECTION_PREFIX, mesh_obj)
    if preview is not None and PREVIEW_SIGNATURE_PROP in preview:
        del preview[PREVIEW_SIGNATURE_PROP]  # its materials belong to the other mesh
    for coll in (preview, bpy.data.collections.get(GRAIN_ARROW_COLLECTION)):
        for obj in coll.objects if coll is not None else ():
            if _linked(obj, SOURCE_PROP) == mesh_obj and obj.get(PIECE_UUID_PROP) in new_uuid:
                obj[PIECE_UUID_PROP] = new_uuid[obj[PIECE_UUID_PROP]]


def migrate():
    """Converts name links from older files to pointers, and clears out
    leftovers those files can contain. Safe to repeat."""
    objects = bpy.data.objects
    for obj in objects:
        if not obj.is_editable:
            continue
        if SEAM_CURVE_PROP in obj and not obj.hide_select:  # a tube
            for scene in bpy.data.scenes:
                for view_layer in scene.view_layers:
                    if obj.name in view_layer.objects:
                        obj.select_set(False, view_layer=view_layer)
            obj.hide_select = True
        for prop in (SEAM_SOURCE_PROP, SOURCE_PROP):
            name = obj.get(prop)
            # A name that matches nothing stays, so the object still reads
            # as generated rather than as an ordinary mesh.
            if isinstance(name, str) and name in objects:
                obj[prop] = objects[name]

    tubes = bpy.data.collections.get(TUBE_COLLECTION)
    for tube in tubes.objects if tubes is not None else ():
        if tube.is_editable and SEAM_CURVE_PROP not in tube and tube.name.endswith(TUBE_SUFFIX):
            curve_obj = objects.get(tube.name[: -len(TUBE_SUFFIX)])
            if is_seam_curve(curve_obj):
                tube[SEAM_CURVE_PROP] = curve_obj
    remove_orphan_tubes()

    for mesh_obj in objects:
        if not mesh_obj.is_editable or not mesh_obj.seams_to_fur_pieces:
            continue
        for prefix in _MESH_COLLECTION_PREFIXES:
            coll = bpy.data.collections.get(f"{prefix}{mesh_obj.name}")
            if coll is not None and KIND_PROP not in coll:
                coll[KIND_PROP] = prefix
                coll[SOURCE_PROP] = mesh_obj
        _remove_retired_previews(mesh_obj)
        for piece in mesh_obj.seams_to_fur_pieces:
            if piece.flat_object is None and piece.flattened_object:
                piece.flat_object = objects.get(piece.flattened_object)
                piece.flattened_object = ""
            if piece.cut_line is None and piece.cut_line_object:
                piece.cut_line = objects.get(piece.cut_line_object)
                piece.cut_line_object = ""
            arrows = [(f"{mesh_obj.name}.{piece.name}.grain_arrow", ARROW_CURVED)]
            if piece.flat_object is not None:
                arrows.append((f"{piece.flat_object.name}.flat_grain_arrow", ARROW_FLAT))
            for name, kind in arrows:
                arrow = objects.get(name)
                if arrow is not None and KIND_PROP not in arrow:
                    arrow[KIND_PROP] = kind
                    tag(arrow, mesh_obj, piece)


def _remove_retired_previews(mesh_obj):
    retired = [
        coll
        for coll in bpy.data.collections
        if (coll.get(KIND_PROP) in _RETIRED_COLLECTION_PREFIXES and coll.get(SOURCE_PROP) == mesh_obj)
        or (KIND_PROP not in coll and coll.name in {f"{p}{mesh_obj.name}" for p in _RETIRED_COLLECTION_PREFIXES})
    ]
    if any(not coll.hide_viewport and coll.objects for coll in retired):
        # The mesh and its seams were hidden to make room for it.
        for obj in (mesh_obj, *(tube_for(curve_obj) for curve_obj in find_seam_curves(mesh_obj))):
            for scene in bpy.data.scenes if obj is not None else ():
                for view_layer in scene.view_layers:
                    if obj.name in view_layer.objects:
                        obj.hide_set(False, view_layer=view_layer)
    for coll in retired:
        _remove_collection(coll, mesh_obj)


@persistent
def _migrate_on_load(*_args):
    migrate()


def _migrate_once():
    migrate()
    return None


def register():
    if _migrate_on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_migrate_on_load)
    # Enabling the add-on with a file already open: bpy.data isn't
    # available during register() itself.
    bpy.app.timers.register(_migrate_once, first_interval=0.0)


def unregister():
    if _migrate_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_migrate_on_load)
    if bpy.app.timers.is_registered(_migrate_once):
        bpy.app.timers.unregister(_migrate_once)
