"""Headless regression tests for Phase 2 appearance features (per-piece
coloring, grain direction, fur preview), run via:

    blender --background --factory-startup --python tests/headless/test_appearance.py

Separate file from test_flatten_pipeline.py so the two can be edited/run
independently without merge conflicts. Same small assert-based runner
pattern (see that file's docstring for why: no pytest inside Blender's
bundled interpreter here).
"""

import sys
import traceback

import bpy

ADDON_MODULE = "bl_ext.user_default.seams_to_fur"

_results = []


def test(name):
    def decorator(fn):
        _results.append((name, fn))
        return fn

    return decorator


def _clean_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)


def _flat_plane_with_piece():
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "Plane"
    bpy.context.view_layer.objects.active = mesh_obj
    assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
    return mesh_obj


@test("sync_piece_colors: creates a material per piece and colors the 3D piece and flattened object")
def test_sync_piece_colors():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    piece.color = (1.0, 0.0, 0.0, 1.0)

    result = bpy.ops.seams_to_fur.sync_piece_colors()
    assert result == {"FINISHED"}, f"expected FINISHED, got {result}"

    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    piece_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
    assert len(piece_obj.data.materials) == 1, "expected exactly one material slot for one piece"
    mat = piece_obj.data.materials[0]
    assert tuple(mat.diffuse_color) == (1.0, 0.0, 0.0, 1.0), (
        f"material diffuse_color not set from piece.color: {tuple(mat.diffuse_color)}"
    )

    assert len(mesh_obj.data.materials) == 0, "base source mesh must never be colored"

    flat_obj = bpy.data.objects[piece.flattened_object]
    assert tuple(flat_obj.color) == (1.0, 0.0, 0.0, 1.0), "flattened object's viewport color not synced"
    assert len(flat_obj.data.materials) == 1 and flat_obj.data.materials[0] is mat, (
        "flattened object's mesh should carry the piece material"
    )


@test("sync_piece_colors: two pieces get two distinct materials on the right objects")
def test_sync_piece_colors_two_pieces():
    _clean_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "Cube"

    face = next(f for f in mesh_obj.data.polygons if tuple(f.normal) == (0.0, 0.0, 1.0))
    world_pts = [mesh_obj.matrix_world @ mesh_obj.data.vertices[i].co for i in face.vertices]
    centroid = sum(world_pts, world_pts[0].__class__((0, 0, 0))) / len(world_pts)
    shrunk = [centroid + (p - centroid) * 0.8 for p in world_pts]

    from bl_ext.user_default.seams_to_fur.operators import seam_curve as seam_curve_ops

    seam_curve_ops.create_seam_curve_object(bpy.context, mesh_obj, shrunk, closed=True)

    bpy.context.view_layer.objects.active = mesh_obj
    assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
    assert len(mesh_obj.seams_to_fur_pieces) == 2

    mesh_obj.seams_to_fur_pieces[0].color = (1.0, 0.0, 0.0, 1.0)
    mesh_obj.seams_to_fur_pieces[1].color = (0.0, 1.0, 0.0, 1.0)

    assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}
    assert len(mesh_obj.data.materials) == 0, "base source mesh must never be colored"

    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    face_counts = []
    for piece in mesh_obj.seams_to_fur_pieces:
        piece_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        assert tuple(piece_obj.data.materials[0].diffuse_color) == tuple(piece.color)
        face_counts.append(len(piece_obj.data.polygons))
    assert face_counts[0] != face_counts[1], f"expected a small top piece and the rest, got {face_counts}"


@test("set_grain_direction writes a normalized vector to the active piece and creates an arrow")
def test_grain_direction_write_and_arrow():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    mesh_obj.seams_to_fur_active_piece_index = 0

    # Bypass the modal (no real mouse events in --background) and exercise
    # the underlying helper the operator calls directly.
    from bl_ext.user_default.seams_to_fur.operators import grain

    from mathutils import Vector

    piece.grain_direction = (3.0, 4.0, 0.0)  # length 5, not yet normalized
    piece.grain_anchor = (0.1, 0.1, 0.0)
    piece.has_grain_direction = True
    arrow_obj = grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    assert arrow_obj is not None, "expected an arrow object to be created"
    assert arrow_obj.type == "MESH"
    # shaft rings + head-base ring + apex + base center - real arrowhead
    # geometry, not just a couple of curve control points.
    assert len(arrow_obj.data.vertices) > 4

    # refresh_grain_arrow doesn't normalize piece.grain_direction itself
    # (the operator does, on commit) - verify the arrow's actual length
    # (anchor to its farthest vertex, i.e. the tip) is a real, nonzero
    # length regardless of the stored vector's length.
    anchor = Vector(piece.grain_anchor)
    verts = [Vector(v.co) for v in arrow_obj.data.vertices]
    tip = max(verts, key=lambda v: (v - anchor).length)
    seg_length = (tip - anchor).length
    assert seg_length > 1e-6

    # Re-running updates the same object rather than creating a duplicate.
    name_before = arrow_obj.name
    arrow_obj_2 = grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)
    assert arrow_obj_2.name == name_before, "expected the same arrow object to be reused, not duplicated"
    assert bpy.data.objects.get(name_before) is not None

    # has_grain_direction False removes the arrow entirely.
    piece.has_grain_direction = False
    assert grain.refresh_grain_arrow(bpy.context, mesh_obj, piece) is None
    assert bpy.data.objects.get(name_before) is None, "arrow should be removed once has_grain_direction is False"


def pytest_approx(value, tol=1e-5):
    class _Approx:
        def __eq__(self, other):
            return abs(other - value) <= tol

    return _Approx()


@test("set_grain_direction: clicking a piece identifies it, and Mirror Edit finds+mirrors the piece across the plane")
def test_grain_direction_click_pick_and_mirror():
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()
    mesh_obj.seams_to_fur_mirror_selection = True

    from bl_ext.user_default.seams_to_fur.operators import grain
    from mathutils import Vector

    # bpy Operator subclasses can't be instantiated directly (they only
    # exist as bpy_struct instances Blender creates itself when actually
    # run) - use a plain stand-in and call the unbound methods on it.
    class _FakeOp:
        pass

    OpCls = grain.SEAMS_TO_FUR_OT_set_grain_direction
    op = _FakeOp()
    op.mesh_obj = mesh_obj
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    OpCls._build_bvhs(op, bpy.context)
    assert len(op.piece_bvhs) == 2, "expected a 3D preview BVH for each of the two pieces"

    (
        op.mirror_point,
        op.mirror_normal,
        op.has_real_mirror,
        _thresh,
    ) = grain.curve_display.mirror_plane_for(mesh_obj)
    assert op.has_real_mirror
    op.mirror_edit = True

    # Click a point clearly on the right half (x > 0) and confirm the
    # correct piece is identified, and the mirror-plane reflection (x < 0)
    # correctly resolves to the OTHER piece.
    right_point = Vector((0.75, 0.25, 0.0))
    clicked_piece, clicked_co, clicked_normal = OpCls._piece_at(op, right_point)
    assert clicked_piece is not None
    assert clicked_co is not None and clicked_normal is not None

    mirrored_point = OpCls._mirror_local_point(op, right_point)
    assert mirrored_point.x < 0.0, "expected the mirror plane (x=0) to reflect to the left half"
    mirror_piece, mirror_co, mirror_normal = OpCls._piece_at(op, mirrored_point, exclude=clicked_piece)
    assert mirror_piece is not None
    assert mirror_co is not None and mirror_normal is not None
    assert mirror_piece is not clicked_piece, "mirror piece must be the OTHER piece, not the one clicked"

    # A direction reflected across the x=0 plane should have its x
    # component flipped and y/z preserved.
    direction = Vector((0.6, 0.8, 0.0))
    mirrored_direction = OpCls._mirror_local_direction(op, direction)
    assert mirrored_direction.x == pytest_approx(-direction.x)
    assert mirrored_direction.y == pytest_approx(direction.y)

    clicked_piece.grain_direction = (direction.x, direction.y, direction.z)
    mirror_piece.grain_direction = (mirrored_direction.x, mirrored_direction.y, mirrored_direction.z)
    assert clicked_piece.grain_direction[0] == pytest_approx(direction.x)
    assert mirror_piece.grain_direction[0] == pytest_approx(-direction.x)


@test("set_grain_direction: tangent-constrains the direction and maps an arrow onto the flattened piece too")
def test_grain_direction_tangent_and_flat_mapping():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]

    import types

    from bl_ext.user_default.seams_to_fur.operators import grain
    from mathutils import Vector

    class _FakeOp:
        pass

    OpCls = grain.SEAMS_TO_FUR_OT_set_grain_direction
    op = _FakeOp()
    op.mesh_obj = mesh_obj
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    OpCls._build_bvhs(op, bpy.context)
    (op.mirror_point, op.mirror_normal, op.has_real_mirror, _thresh) = grain.curve_display.mirror_plane_for(
        mesh_obj
    )
    op.mirror_edit = False
    # _apply calls self._place_flat_preview (and, with a
    # mirror piece, self._mirror_local_direction) - bind these onto the
    # plain stand-in so that unbound-method call resolves.
    for name in ("_place_flat_preview", "_mirror_local_direction"):
        setattr(op, name, types.MethodType(getattr(OpCls, name), op))

    click_point = Vector((0.2, 0.3, 0.0))  # a point on the plane's own surface
    piece_hit, co, normal = OpCls._piece_at(op, click_point)
    assert piece_hit is not None
    op.piece, op.mirror_piece = piece_hit, None
    op.start, op.start_normal = co, normal

    # A drag direction with a large out-of-plane component should still end
    # up perfectly flat (tangent) once projected - the plane's normal is
    # +/-Z, so any projected direction should end up with zero Z.
    raw_dir = Vector((1.0, 1.0, 5.0)).normalized()
    tangent_dir = grain._project_tangent(raw_dir, op.start_normal)
    assert tangent_dir is not None
    assert abs(tangent_dir.z) < 1e-5, "expected the tangent-projected direction to have no out-of-plane component"

    OpCls._apply(op, bpy.context, tangent_dir, 0.5, commit=True)

    assert piece_hit.has_grain_direction
    assert (Vector(piece_hit.grain_anchor) - co).length < 1e-6, "arrow should anchor at the clicked point, not a median"
    assert (Vector(piece_hit.grain_direction) - tangent_dir).length < 1e-5

    arrow_3d = bpy.data.objects.get(grain._arrow_object_name(mesh_obj, piece_hit))
    assert arrow_3d is not None, "expected the 3D arrow to be built"
    closest_dist = min((Vector(v.co) - co).length for v in arrow_3d.data.vertices)
    assert closest_dist < 1e-6, "expected a vertex (the base center) to sit exactly at the anchor point"

    flat_obj = bpy.data.objects.get(piece_hit.flattened_object)
    assert flat_obj is not None
    flat_arrow = bpy.data.objects.get(grain._flat_arrow_object_name(flat_obj))
    assert flat_arrow is not None, "expected an arrow on the flattened piece too"


@test("reset_grain_direction / reset_all_grain_directions clear direction and remove arrows")
def test_reset_grain_direction():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    mesh_obj.seams_to_fur_active_piece_index = 0

    from bl_ext.user_default.seams_to_fur.operators import grain

    def _set_and_refresh():
        piece.grain_direction = (0.0, 1.0, 0.0)
        piece.grain_anchor = (0.1, 0.1, 0.0)
        piece.has_grain_direction = True
        grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)

    arrow_name = grain._arrow_object_name(mesh_obj, piece)

    _set_and_refresh()
    assert bpy.data.objects.get(arrow_name) is not None
    assert bpy.ops.seams_to_fur.reset_grain_direction() == {"FINISHED"}
    assert not piece.has_grain_direction
    assert bpy.data.objects.get(arrow_name) is None

    _set_and_refresh()
    assert bpy.data.objects.get(arrow_name) is not None
    assert bpy.ops.seams_to_fur.reset_all_grain_directions() == {"FINISHED"}
    assert not piece.has_grain_direction
    assert bpy.data.objects.get(arrow_name) is None


@test("toggle_grain_arrows shows/hides the shared arrow collection; disabled/no-op when no arrows exist")
def test_toggle_grain_arrows():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    mesh_obj.seams_to_fur_active_piece_index = 0

    from bl_ext.user_default.seams_to_fur.operators import grain

    assert not grain.grain_arrows_exist()
    assert bpy.ops.seams_to_fur.toggle_grain_arrows() == {"CANCELLED"}, (
        "no arrows built yet, so toggling should be a safe no-op, not an error"
    )

    piece.grain_direction = (0.0, 1.0, 0.0)
    piece.grain_anchor = (0.1, 0.1, 0.0)
    piece.has_grain_direction = True
    grain.refresh_grain_arrow(bpy.context, mesh_obj, piece)

    assert grain.grain_arrows_exist()
    assert grain.grain_arrows_visible(), "arrow collection should start out visible"

    assert bpy.ops.seams_to_fur.toggle_grain_arrows() == {"FINISHED"}
    assert not grain.grain_arrows_visible()
    assert grain.grain_arrows_exist(), "toggling off must not delete the arrows"

    assert bpy.ops.seams_to_fur.toggle_grain_arrows() == {"FINISHED"}
    assert grain.grain_arrows_visible()


@test("target.resolve_mesh_obj: clicking a preview/flattened object resolves back to the source mesh")
def test_resolve_mesh_obj_from_generated_objects():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    from bl_ext.user_default.seams_to_fur.operators import preview, target

    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    sliced_objs = list(bpy.data.collections[f"{preview.PREVIEW_COLLECTION_PREFIX}{mesh_obj.name}"].objects)
    assert sliced_objs

    bpy.context.view_layer.objects.active = sliced_objs[0]
    assert target.resolve_mesh_obj(bpy.context) is mesh_obj, (
        "clicking a 3D preview object should resolve back to the source mesh"
    )

    piece = mesh_obj.seams_to_fur_pieces[0]
    flat_obj = bpy.data.objects.get(piece.flattened_object)
    assert flat_obj is not None
    bpy.context.view_layer.objects.active = flat_obj
    assert target.resolve_mesh_obj(bpy.context) is mesh_obj, (
        "clicking a flattened pattern piece should resolve back to the source mesh"
    )

    # An operator that used to require context.active_object == mesh_obj
    # directly now works with a 3D preview object active instead.
    bpy.context.view_layer.objects.active = sliced_objs[0]
    assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}


@test("target.resolve_piece_index: selecting a piece's object resolves to that piece's list index")
def test_resolve_piece_index():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    assert len(mesh_obj.seams_to_fur_pieces) == 2

    from bl_ext.user_default.seams_to_fur.operators import preview, target

    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    sliced_coll = bpy.data.collections[f"{preview.PREVIEW_COLLECTION_PREFIX}{mesh_obj.name}"]

    for expected_index, piece in enumerate(mesh_obj.seams_to_fur_pieces):
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        assert sliced_obj in list(sliced_coll.objects)
        bpy.context.view_layer.objects.active = sliced_obj
        assert target.resolve_piece_index(bpy.context, mesh_obj) == expected_index, (
            f"clicking {piece.name}'s sliced object should resolve to piece list index {expected_index}"
        )

    # A flattened pattern piece object should resolve the same way.
    piece0 = mesh_obj.seams_to_fur_pieces[0]
    flat_obj = bpy.data.objects.get(piece0.flattened_object)
    assert flat_obj is not None
    bpy.context.view_layer.objects.active = flat_obj
    assert target.resolve_piece_index(bpy.context, mesh_obj) == 0

    # An object with no piece tag at all (the base mesh itself) resolves
    # to None, not some stale/garbage index.
    bpy.context.view_layer.objects.active = mesh_obj
    assert target.resolve_piece_index(bpy.context, mesh_obj) is None


@test("Pieces list selection follows the viewport: clicking a sliced piece updates seams_to_fur_active_piece_index")
def test_panel_syncs_active_piece_from_selection():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}

    from bl_ext.user_default.seams_to_fur.ui import panels

    panels._last_synced_object_name = None  # this module-level cache persists across tests

    piece1 = mesh_obj.seams_to_fur_pieces[1]
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece1.name}.sliced"]
    bpy.context.view_layer.objects.active = sliced_obj
    mesh_obj.seams_to_fur_active_piece_index = 0  # start on a different piece than the one we're about to select

    panels._on_active_object_change()
    assert mesh_obj.seams_to_fur_active_piece_index == 1, (
        "selecting piece 1's object in the viewport should select it in the Pieces list"
    )

    # A manual list click (index changed without the active object
    # changing) must NOT get immediately overridden back on the next sync.
    mesh_obj.seams_to_fur_active_piece_index = 0
    panels._on_active_object_change()
    assert mesh_obj.seams_to_fur_active_piece_index == 0, (
        "a manual list selection shouldn't be fought while the same viewport object stays active"
    )


@test("fur preview adds one hair system per piece, on each piece's own 3D object, and is idempotent")
def test_fur_preview_idempotent():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()

    result = bpy.ops.seams_to_fur.show_preview(mode="FUR")
    assert result == {"FINISHED"}, f"expected FINISHED, got {result}"

    piece = mesh_obj.seams_to_fur_pieces[0]
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]

    assert len(mesh_obj.particle_systems) == 0, "fur must live on the piece's 3D object, not the source mesh"
    particle_mods = [m for m in sliced_obj.modifiers if m.type == "PARTICLE_SYSTEM"]
    assert len(particle_mods) == 1, f"expected exactly 1 particle modifier, got {len(particle_mods)}"
    assert len(sliced_obj.particle_systems) == 1
    assert sliced_obj.particle_systems[0].settings.type == "HAIR"
    assert abs(sliced_obj.particle_systems[0].settings.hair_length - piece.fur_length) < 1e-6, (
        "hair_length should come from the piece's own fur_length, not a global operator property"
    )

    # Re-run after changing the piece's fur_length: must update in place,
    # not stack a second system/modifier.
    piece.fur_length = 0.05
    result2 = bpy.ops.seams_to_fur.show_preview(mode="FUR")
    assert result2 == {"FINISHED"}, f"expected FINISHED, got {result2}"
    particle_mods_after = [m for m in sliced_obj.modifiers if m.type == "PARTICLE_SYSTEM"]
    assert len(particle_mods_after) == 1, (
        f"re-running it stacked a duplicate modifier: {len(particle_mods_after)}"
    )
    assert len(sliced_obj.particle_systems) == 1, (
        f"re-running it stacked a duplicate particle system: {len(sliced_obj.particle_systems)}"
    )
    assert abs(sliced_obj.particle_systems[0].settings.hair_length - 0.05) < 1e-6, (
        "re-running after changing piece.fur_length should update the existing system"
    )
    assert not sliced_obj.particle_systems[0].settings.use_advanced_hair, (
        "use_advanced_hair must stay off - it makes the rest shape an unbaked, unbent cloth-sim result "
        "(the actual cause of the 'long straight hairs ignoring grain direction' bug)"
    )


@test("fur preview: fur material tracks the piece's own color")
def test_fur_preview_respects_piece_color():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    piece.color = (0.1, 0.9, 0.2, 1.0)

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    piece = mesh_obj.seams_to_fur_pieces[0]
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]

    psys = sliced_obj.particle_systems[0]
    mat_name = psys.settings.material_slot
    mat = sliced_obj.data.materials.get(mat_name)
    assert mat is not None, "fur material slot should reference a real material on the sliced object"
    assert tuple(mat.diffuse_color)[:3] == (
        piece.color[0],
        piece.color[1],
        piece.color[2],
    ), "fur material color should match the piece's own color"


@test("fur preview: recolors even a pre-existing fur material with an incompatible (non-Hair-BSDF) node setup")
def test_fur_preview_recolors_stale_non_hair_material():
    # Materials are looked up and reused purely by name (see
    # fur._get_or_create_fur_material) - confirmed live on a real
    # project file that a material by that exact name can already exist
    # with a totally different node setup (a stray Principled BSDF node,
    # left over from before this function switched to a real Hair BSDF)
    # gets silently reused as-is. Silently skipping the color update
    # whenever the expected node isn't found left that piece's fur stuck at
    # the node's default grey forever, no matter how many times
    # it was refreshed - reproduce that exact setup here so a
    # regression can't silently reappear.
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    piece.color = (0.1, 0.9, 0.2, 1.0)

    from bl_ext.user_default.seams_to_fur.operators import fur

    stale_mat_name = f"{fur.FUR_MATERIAL_NAME} {piece.uuid[:8]}"
    stale_mat = bpy.data.materials.new(stale_mat_name)
    stale_mat.use_nodes = True
    stale_mat.node_tree.nodes.clear()
    stale_mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    piece = mesh_obj.seams_to_fur_pieces[0]
    mat = bpy.data.materials.get(stale_mat_name)
    assert mat is stale_mat, "should still reuse the same material datablock by name, not create a second one"
    bsdf = mat.node_tree.nodes.get("Hair BSDF")
    assert bsdf is not None, "a stale non-Hair-BSDF node setup must be rebuilt, not left as-is"
    assert tuple(bsdf.inputs["Color"].default_value)[:3] == (
        piece.color[0],
        piece.color[1],
        piece.color[2],
    ), "must actually recolor the rebuilt material to the piece's current color, not leave it at a node default"


@test("fur preview: grain direction drives tangent_factor/normal_factor, one system per piece's own sliced object")
def test_fur_preview_grain_direction_per_piece():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.grain_direction = (0.0, 1.0, 0.0)
        piece.grain_anchor = (0.0, 0.0, 0.5)
        piece.has_grain_direction = True

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    assert len(mesh_obj.particle_systems) == 0, "fur must live on each piece's 3D object, not the source mesh"

    for piece in mesh_obj.seams_to_fur_pieces:
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        assert len(sliced_obj.particle_systems) == 1, f"expected exactly one fur system on {sliced_obj.name}"
        assert sliced_obj.particle_systems[0].settings.tangent_factor > 0.0, (
            "a piece with a grain direction set should comb via tangent_factor"
        )


@test("fur preview: a Mirror-modifier-only piece gets its own fur too (no base-mesh geometry needed)")
def test_fur_preview_mirrored_piece_gets_fur():
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    assert len(mesh_obj.seams_to_fur_pieces) == 2
    for piece in mesh_obj.seams_to_fur_pieces:
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        assert len(sliced_obj.particle_systems) == 1, (
            f"{piece.name} (one half of a mirrored mesh) should get its own fur system too, "
            "not be skipped for having no real base-mesh geometry"
        )


@test("fur preview: comb direction is correctly aligned on BOTH halves of a mirrored piece")
def test_fur_preview_mirrored_piece_alignment():
    # A mirrored piece's 3D preview faces have reversed winding (kept
    # that way so normals stay outward-facing after the mirror transform)
    # - confirmed empirically that this flips the SIGN of how rotating a
    # piece's UV maps to a change in the actual rendered hair angle, so a
    # correction computed assuming the sign is always the same sent a
    # mirrored piece's fur in a wildly wrong direction (up to ~240 degrees
    # off) instead of just leaving a small residual error. This is the
    # single fixture most likely to silently regress that fix.
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()

    for piece in mesh_obj.seams_to_fur_pieces:
        piece.grain_direction = (0.6, 0.8, 0.0)
        piece.grain_anchor = tuple(piece.sample_point)
        piece.has_grain_direction = True

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}

    from bl_ext.user_default.seams_to_fur.geometry.flat_map import FlatMap
    from mathutils import Vector
    import math

    for piece in mesh_obj.seams_to_fur_pieces:
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        flat_obj = bpy.data.objects.get(piece.flattened_object)
        assert flat_obj is not None
        flat_map = FlatMap.from_mesh(flat_obj.data)
        assert flat_map is not None

        target = flat_map.direction(Vector(piece.grain_anchor), Vector(piece.grain_direction))
        assert target is not None
        target_angle = math.degrees(math.atan2(target[1].y, target[1].x))

        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_psys = sliced_obj.evaluated_get(depsgraph).particle_systems[0]
        p0 = eval_psys.particles[0]
        root, tip = p0.hair_keys[0].co, p0.hair_keys[-1].co
        mapped = flat_map.direction(root, (tip - root).normalized())
        assert mapped is not None
        actual_angle = math.degrees(math.atan2(mapped[1].y, mapped[1].x))

        diff = abs(((actual_angle - target_angle + 180) % 360) - 180)
        assert diff < 20.0, (
            f"{piece.name}: fur direction {actual_angle:.1f} deg is {diff:.1f} deg off the "
            f"target {target_angle:.1f} deg - the mirror-winding sign fix may have regressed"
        )


@test("fur preview: combed fur lifts slightly off the surface (normal_factor > 0) while keeping fur_length")
def test_fur_preview_combed_lift():
    import math

    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.grain_direction = (0.0, 1.0, 0.0)
        piece.grain_anchor = (0.0, 0.0, 0.5)
        piece.has_grain_direction = True

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}

    for piece in mesh_obj.seams_to_fur_pieces:
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        settings = sliced_obj.particle_systems[0].settings
        assert settings.normal_factor > 0.0, (
            "combed fur should lift slightly off the surface, not lie perfectly flat "
            f"(tangent-only) - normal_factor was {settings.normal_factor}"
        )
        assert settings.tangent_factor > 0.0, "combed fur should still be mostly combed along the grain"
        magnitude = math.sqrt(settings.normal_factor**2 + settings.tangent_factor**2)
        actual_length = settings.hair_step * magnitude
        assert abs(actual_length - piece.fur_length) < 1e-5, (
            f"lifting combed fur off the surface must still preserve fur_length - "
            f"got {actual_length}, expected {piece.fur_length}"
        )


@test("leaving fur mode hides the fur without deleting it, coming back shows it on every piece")
def test_fur_mode_switching():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    from bl_ext.user_default.seams_to_fur.operators import fur, links

    def modifiers():
        mods = [fur.piece_fur_modifier(mesh_obj, piece)[1] for piece in mesh_obj.seams_to_fur_pieces]
        assert len(mods) == 2 and None not in mods
        return mods

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    assert all(mod.show_viewport and mod.show_render for mod in modifiers())
    for mode in ("COLOR", "DISTORTION"):
        assert bpy.ops.seams_to_fur.show_preview(mode=mode) == {"FINISHED"}
        assert not any(mod.show_viewport or mod.show_render for mod in modifiers()), f"fur still shown in {mode} mode"
    # Confirmed live on a real file once: only newly-created pieces came
    # back, because a new modifier happens to start out visible.
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    assert all(mod.show_viewport and mod.show_render for mod in modifiers())

    # A grain direction set in another mode is combed the same as one set
    # while the fur is on screen.
    def comb():
        return [
            tuple(round(c, 4) for item in links.preview_object(mesh_obj, piece).data.uv_layers[fur.FUR_UV_LAYER].data for c in item.uv)
            for piece in mesh_obj.seams_to_fur_pieces
        ]

    def set_grain(direction):
        for piece in mesh_obj.seams_to_fur_pieces:
            piece.grain_anchor = piece.sample_point
            piece.has_grain_direction = True
            piece.grain_direction = direction

    set_grain((0.6, 0.8, 0.0))
    shown = comb()
    set_grain((1.0, 0.0, 0.0))
    assert comb() != shown
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    set_grain((0.6, 0.8, 0.0))
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    assert comb() == shown, "fur set up while hidden is combed differently"

    # Hiding and re-showing the whole preview keeps it too.
    assert bpy.ops.seams_to_fur.toggle_preview() == {"FINISHED"}
    assert bpy.ops.seams_to_fur.toggle_preview() == {"FINISHED"}
    assert all(mod.show_viewport for mod in modifiers())


def _cube_with_seam_loop():
    """A unit cube with a closed seam curve looping just inside its top face,
    which cuts it into two islands (the lone top face + the 5-face
    remainder) - the same fixture shape as test_sync_piece_colors_two_pieces.
    """
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "Cube"

    face = next(f for f in mesh_obj.data.polygons if tuple(f.normal) == (0.0, 0.0, 1.0))
    world_pts = [mesh_obj.matrix_world @ mesh_obj.data.vertices[i].co for i in face.vertices]
    centroid = sum(world_pts, world_pts[0].__class__((0, 0, 0))) / len(world_pts)
    shrunk = [centroid + (p - centroid) * 0.8 for p in world_pts]

    from bl_ext.user_default.seams_to_fur.operators import seam_curve as seam_curve_ops

    seam_curve_ops.create_seam_curve_object(bpy.context, mesh_obj, shrunk, closed=True)
    bpy.context.view_layer.objects.active = mesh_obj
    assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
    assert len(mesh_obj.seams_to_fur_pieces) == 2
    return mesh_obj


@test("fur preview stays in sync after a seam curve edit reshapes a piece, instead of fur rendering on stale 3D preview geometry")
def test_fur_preview_rebuilds_after_seam_edit():
    import bmesh

    from bl_ext.user_default.seams_to_fur.operators import seam_curve as seam_curve_ops

    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    piece = mesh_obj.seams_to_fur_pieces[0]

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
    verts_before = [tuple(v.co) for v in sliced_obj.data.vertices]

    # A real seam adjustment: shrink the loop further, so the actual cut
    # (which faces belong to which piece) genuinely changes shape - not
    # just a no-op re-save of the same geometry.
    curve_obj = seam_curve_ops._find_seam_curves_for(mesh_obj)[0]
    bm = bmesh.new()
    bm.from_mesh(curve_obj.data)
    bm.verts.ensure_lookup_table()
    center = sum((v.co for v in bm.verts), bm.verts[0].co.__class__((0, 0, 0))) / len(bm.verts)
    for v in bm.verts:
        v.co = center + (v.co - center) * 0.5
    bm.to_mesh(curve_obj.data)
    curve_obj.data.update()
    bm.free()

    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    sliced_obj_after = bpy.data.objects.get(f"{mesh_obj.name}.{piece.name}.sliced")
    assert sliced_obj_after is not None
    verts_after = [tuple(v.co) for v in sliced_obj_after.data.vertices]

    assert verts_after != verts_before, (
        "3D preview geometry (and therefore the fur built on it) must be rebuilt after a seam "
        "edit changes the cut - it must not be left stale just because an object with this piece's "
        "name already existed"
    )


def _mirrored_plane_two_pieces():
    """A plane occupying x in [0, 1] with a Mirror modifier (merge OFF) that
    duplicates it to x in [-1, 0], giving two mirror-image halves that are
    two separate islands/pieces on the evaluated mesh - but only ONE half of
    faces on the base (pre-mirror) mesh. This is the exact configuration that
    used to make base-mesh nearest-centroid coloring collapse both pieces
    onto the same faces (the user-reported mirrored-coloring bug).
    """
    import bmesh

    bpy.ops.mesh.primitive_plane_add(size=2.0)
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "MirrorPlane"
    me = mesh_obj.data

    bm = bmesh.new()
    bm.from_mesh(me)
    for v in bm.verts:
        v.co.x = (v.co.x * 0.5) + 0.5  # remap x from [-1, 1] to [0, 1]
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
    bm.to_mesh(me)
    bm.free()

    mod = mesh_obj.modifiers.new("Mirror", "MIRROR")
    mod.use_axis[0] = True
    mod.use_mirror_merge = False

    bpy.context.view_layer.objects.active = mesh_obj
    assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
    assert len(mesh_obj.seams_to_fur_pieces) == 2
    return mesh_obj


@test("show/clear_preview builds one still-3D object per piece and removes them")
def test_sliced_preview_show_hide():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    from bl_ext.user_default.seams_to_fur.operators import preview

    assert not mesh_obj.hide_get(), "base mesh should start visible"
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    # Both occupy the same space, so the mesh has to get out of the way for
    # the preview to be clickable.
    assert mesh_obj.hide_get(), "base mesh should be hidden while the preview is shown"

    coll_name = f"{preview.PREVIEW_COLLECTION_PREFIX}{mesh_obj.name}"
    coll = bpy.data.collections.get(coll_name)
    assert coll is not None, "3D preview collection was not created"
    assert len(coll.objects) == 2, f"expected one sliced object per piece (2), got {len(coll.objects)}"

    for obj in coll.objects:
        assert obj.type == "MESH"
        assert len(obj.data.materials) == 1, "each sliced object should carry its own piece material"
        assert obj.matrix_world == mesh_obj.matrix_world, "sliced object not at source's 3D transform"

    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    assert len(bpy.data.collections[coll_name].objects) == 2, "re-running stacked duplicate sliced objects"

    assert bpy.ops.seams_to_fur.clear_preview() == {"FINISHED"}
    assert bpy.data.collections.get(coll_name) is None, "3D preview collection not removed"
    assert not mesh_obj.hide_get(), "base mesh should be restored once the 3D preview is hidden"


@test("the display modes are views of the same objects, and only the first one cuts the mesh")
def test_modes_share_objects():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    from bl_ext.user_default.seams_to_fur.operators import cutting, distortion, links

    cutting._cuts.clear()
    cuts = []
    original = cutting.cut_job.run
    cutting.cut_job.run = lambda *args: cuts.append(1) or original(*args)
    try:
        shown = []
        for mode in ("COLOR", "DISTORTION", "FUR", "COLOR"):
            assert bpy.ops.seams_to_fur.show_preview(mode=mode) == {"FINISHED"}
            assert mesh_obj.seams_to_fur_preview_mode == mode
            assert mesh_obj.hide_get()
            shown.append({obj.name: obj.data.name for obj in links.preview_objects(mesh_obj)})
            for piece in mesh_obj.seams_to_fur_pieces:
                material = links.preview_object(mesh_obj, piece).data.materials[0]
                if mode == "DISTORTION":
                    assert material.name == distortion.DISTORTION_MATERIAL
                else:
                    assert material.name == f"STF Piece {piece.uuid[:8]}"
        assert all(names == shown[0] for names in shown) and len(shown[0]) == 2
        assert len(cuts) == 1, f"the mesh was cut {len(cuts)} times"
    finally:
        cutting.cut_job.run = original


@test("toggle_preview only flips visibility; showing again rebuilds only what changed; clear deletes")
def test_preview_cache_toggle_refresh_clear():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    from bl_ext.user_default.seams_to_fur.operators import cutting, links, preview

    def stale():
        return preview.is_stale(mesh_obj, cutting.current_signature(bpy.context, mesh_obj))

    def meshes():
        """{piece name: vertex positions}, tagging each mesh so a rebuild shows"""
        return {o.name: len(o.data.vertices) for o in links.preview_objects(mesh_obj)}

    assert not preview.is_built(mesh_obj) and stale()
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    assert preview.is_built(mesh_obj) and preview.is_visible(mesh_obj) and not stale()

    # Toggling never touches the objects.
    assert bpy.ops.seams_to_fur.toggle_preview() == {"FINISHED"}
    assert not preview.is_visible(mesh_obj) and preview.is_built(mesh_obj)
    assert not mesh_obj.hide_get(), "base mesh should be back while the preview is hidden"
    assert bpy.ops.seams_to_fur.toggle_preview() == {"FINISHED"}
    assert preview.is_visible(mesh_obj) and mesh_obj.hide_get()

    # Reshape everything below the seam: only that piece's object is rebuilt.
    # (An attribute on the mesh doesn't survive a rebuild.)
    for obj in links.preview_objects(mesh_obj):
        obj.data.attributes.new("mark", "FLOAT", "POINT")
    for v in mesh_obj.data.vertices:
        if v.co.z < 0:
            v.co.z -= 0.2
    mesh_obj.data.update()
    assert stale(), "editing the mesh should make the preview stale"
    before = meshes()
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    assert not stale() and set(meshes()) == set(before)
    kept = [o for o in links.preview_objects(mesh_obj) if "mark" in o.data.attributes]
    assert len(kept) == 1, f"expected only the reshaped piece to be rebuilt, {len(kept)} of 2 kept"

    assert bpy.ops.seams_to_fur.clear_preview() == {"FINISHED"}
    assert not preview.is_built(mesh_obj) and not mesh_obj.hide_get()
    # Nothing to toggle or clear any more.
    assert not bpy.ops.seams_to_fur.toggle_preview.poll()
    assert not bpy.ops.seams_to_fur.clear_preview.poll()


@test("sync_piece_colors: two MIRRORED pieces with different colors get different materials")
def test_sync_piece_colors_mirrored():
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()

    # Two different colors on the two mirror-image pieces.
    mesh_obj.seams_to_fur_pieces[0].color = (1.0, 0.0, 0.0, 1.0)
    mesh_obj.seams_to_fur_pieces[1].color = (0.0, 1.0, 0.0, 1.0)

    assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}

    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
    sides = []
    for piece in mesh_obj.seams_to_fur_pieces:
        piece_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        assert tuple(piece_obj.data.materials[0].diffuse_color) == tuple(piece.color)
        xs = [v.co.x for v in piece_obj.data.vertices]
        assert max(xs) < 1e-6 or min(xs) > -1e-6, "a piece spans both mirror halves"
        sides.append(max(xs) > 0.5)
    assert sorted(sides) == [False, True], "both pieces ended up on the same half"

    # The base (pre-mirror) mesh only has one half of the faces and can't
    # represent both mirrored pieces at all, so it must never be colored.
    assert len(mesh_obj.data.materials) == 0, "base source mesh must never be colored"


def _piece_by_uuid(mesh_obj, piece_uuid):
    return next(p for p in mesh_obj.seams_to_fur_pieces if p.uuid == piece_uuid)


@test("seams_to_fur_auto_color toggle assigns distinct colors and overrides manual edits while on")
def test_auto_color_toggle():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    # Start every piece on the same default color, so any post-condition of
    # "distinct colors" can only be explained by the auto-color toggle.
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.color = (0.8, 0.8, 0.8, 1.0)

    # Turning the toggle on immediately auto-assigns and syncs (the
    # update callback calls sync_piece_colors itself - no separate button).
    mesh_obj.seams_to_fur_auto_color = True

    tracked_uuid = mesh_obj.seams_to_fur_pieces[0].uuid
    piece_colors = {p.uuid: tuple(p.color) for p in mesh_obj.seams_to_fur_pieces}
    assert len(set(piece_colors.values())) == len(piece_colors), (
        f"auto-color toggle did not give every piece a distinct color: {piece_colors}"
    )
    for color in piece_colors.values():
        r, g, b, a = color
        assert max(r, g, b) - min(r, g, b) > 0.05, f"color looks unsaturated/gray: {color}"
        assert a == 1.0

    materials = {uuid: tuple(bpy.data.materials[f"STF Piece {uuid[:8]}"].diffuse_color) for uuid in piece_colors}
    assert materials == piece_colors, f"materials {materials} don't have the auto-assigned colors {piece_colors}"

    # While the toggle stays on, a manual edit gets overridden the next
    # time colors are (re)synced - that's the whole point of "override".
    _piece_by_uuid(mesh_obj, tracked_uuid).color = (0.0, 0.0, 0.0, 1.0)
    assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}
    assert tuple(_piece_by_uuid(mesh_obj, tracked_uuid).color) == piece_colors[tracked_uuid], (
        "sync_piece_colors should re-apply the auto-assigned color while seams_to_fur_auto_color is on"
    )

    # Turning it back off leaves colors exactly where they are (no forced
    # revert to some prior manual value) and manual edits stick again.
    mesh_obj.seams_to_fur_auto_color = False
    _piece_by_uuid(mesh_obj, tracked_uuid).color = (0.3, 0.6, 0.9, 1.0)
    assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}
    # A float64 literal here doesn't exactly equal what's read back - the
    # property is stored as float32, so 0.3 round-trips as
    # 0.30000001192092896 - approximate, not exact, equality is needed.
    final_color = tuple(_piece_by_uuid(mesh_obj, tracked_uuid).color)
    assert all(final_color[i] == pytest_approx(v) for i, v in enumerate((0.3, 0.6, 0.9, 1.0))), (
        f"manual color edits should stick once auto-color is off, got {final_color}"
    )


@test("coloring never cuts the mesh, and flattening and the preview share one cut")
def test_one_cut():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()

    from bl_ext.user_default.seams_to_fur.operators import cutting

    cuts = []
    original = cutting.cut_job.run
    cutting.cut_job.run = lambda *args: cuts.append(1) or original(*args)
    try:
        assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
        assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}
        assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
        assert not cuts, "cut an unchanged mesh again"
        cutting._cuts.clear()
        assert bpy.ops.seams_to_fur.sync_piece_colors() == {"FINISHED"}
        assert not cuts, "coloring doesn't need the cut at all"
        assert bpy.ops.seams_to_fur.flatten_all() == {"FINISHED"}
        assert len(cuts) == 1
    finally:
        cutting.cut_job.run = original


@test("rebuilding the 3D pieces while fur is shown brings the fur back intact")
def test_rebuild_preserves_fur():
    # A rebuild wipes the mesh's UV layer and material slots, but not the
    # particle modifier, which is on the object. It used to be left pointing
    # at things that no longer existed.
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.grain_direction = (0.0, 1.0, 0.0)
        piece.grain_anchor = (0.0, 0.0, 0.5)
        piece.has_grain_direction = True
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}

    from bl_ext.user_default.seams_to_fur.operators import fur, links, preview

    grain_before = {p.uuid: tuple(p.grain_direction) for p in mesh_obj.seams_to_fur_pieces}
    del links.get_collection(links.PREVIEW_COLLECTION_PREFIX, mesh_obj)[links.PREVIEW_SIGNATURE_PROP]
    for obj in links.preview_objects(mesh_obj):
        del obj[links.ISLAND_HASH_PROP]
    preview.show_pieces(bpy.context, mesh_obj)  # what the grain tool does
    assert {p.uuid: tuple(p.grain_direction) for p in mesh_obj.seams_to_fur_pieces} == grain_before

    for piece in mesh_obj.seams_to_fur_pieces:
        piece_obj = links.preview_object(mesh_obj, piece)
        uv = piece_obj.data.uv_layers.get(fur.FUR_UV_LAYER)
        assert uv is not None and any(tuple(item.uv) != (0.0, 0.0) for item in uv.data)
        assert len(piece_obj.particle_systems) == 1
        settings = piece_obj.particle_systems[0].settings
        assert settings.tangent_factor > 0.0, f"{piece.name}: no longer combed"
        assert piece_obj.data.materials.get(settings.material_slot) is not None


@test("set_fur_length: quick-set writes to the active piece's fur_length when nothing is selected in the viewport")
def test_set_fur_length():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    mesh_obj.seams_to_fur_active_piece_index = 0
    bpy.ops.object.select_all(action="DESELECT")

    assert bpy.ops.seams_to_fur.set_fur_length(length_m=0.0508) == {"FINISHED"}
    piece = mesh_obj.seams_to_fur_pieces[0]
    assert abs(piece.fur_length - 0.0508) < 1e-6


@test("set_fur_length: quick-set applies to every piece whose object is selected in the viewport, not just the active one")
def test_set_fur_length_viewport_selection():
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}

    bpy.ops.object.select_all(action="DESELECT")
    for piece in mesh_obj.seams_to_fur_pieces:
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        sliced_obj.select_set(True)
    mesh_obj.seams_to_fur_active_piece_index = 0  # only the active piece should NOT matter here

    assert bpy.ops.seams_to_fur.set_fur_length(length_m=0.0762) == {"FINISHED"}
    for piece in mesh_obj.seams_to_fur_pieces:
        assert abs(piece.fur_length - 0.0762) < 1e-6, (
            f"{piece.name} should have gotten the quick-set length too, not just the active piece"
        )


@test("apply_swatch_color: applies to the active piece when nothing is selected in the viewport")
def test_apply_swatch_color_active_piece():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    mesh_obj.seams_to_fur_active_piece_index = 0
    bpy.ops.object.select_all(action="DESELECT")

    assert bpy.ops.seams_to_fur.apply_swatch_color(color=(0.2, 0.5, 0.9)) == {"FINISHED"}
    piece = mesh_obj.seams_to_fur_pieces[0]
    assert abs(piece.color[0] - 0.2) < 1e-5
    assert abs(piece.color[1] - 0.5) < 1e-5
    assert abs(piece.color[2] - 0.9) < 1e-5


@test("apply_swatch_color: applies to every piece whose object is selected in the viewport, turning off auto-color")
def test_apply_swatch_color_viewport_selection():
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()
    mesh_obj.seams_to_fur_auto_color = True
    assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}

    bpy.ops.object.select_all(action="DESELECT")
    for piece in mesh_obj.seams_to_fur_pieces:
        sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
        sliced_obj.select_set(True)

    assert bpy.ops.seams_to_fur.apply_swatch_color(color=(0.15, 0.85, 0.35)) == {"FINISHED"}
    assert mesh_obj.seams_to_fur_auto_color is False, (
        "applying a swatch must turn auto-color off, or it would immediately overwrite the just-applied color"
    )
    for piece in mesh_obj.seams_to_fur_pieces:
        assert abs(piece.color[0] - 0.15) < 1e-5
        assert abs(piece.color[1] - 0.85) < 1e-5
        assert abs(piece.color[2] - 0.35) < 1e-5


@test("apply_swatch_color: reports an error and applies nothing when no piece can be resolved")
def test_apply_swatch_color_no_selection():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    mesh_obj.seams_to_fur_active_piece_index = -1
    bpy.ops.object.select_all(action="DESELECT")

    try:
        result = bpy.ops.seams_to_fur.apply_swatch_color(color=(0.2, 0.5, 0.9))
    except RuntimeError:
        return  # self.report({'ERROR'}, ...) + CANCELLED raises - acceptable rejection path
    assert result == {"CANCELLED"}, f"expected CANCELLED with no piece resolvable, got {result}"


@test("live fur refresh: editing piece.color while fur is shown updates the fur material immediately")
def test_live_refresh_color():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}
    piece = mesh_obj.seams_to_fur_pieces[0]
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
    from bl_ext.user_default.seams_to_fur.operators import fur

    mat = bpy.data.materials.get(f"{fur.FUR_MATERIAL_NAME} {piece.uuid[:8]}")
    bsdf = mat.node_tree.nodes.get("Hair BSDF")

    # A plain property assignment (what the color-picker widget does) must
    # trigger the update callback - no explicit refresh here.
    piece.color = (0.2, 0.4, 0.9, 1.0)
    assert abs(bsdf.inputs["Color"].default_value[0] - 0.2) < 1e-5
    assert abs(bsdf.inputs["Color"].default_value[1] - 0.4) < 1e-5
    assert abs(bsdf.inputs["Color"].default_value[2] - 0.9) < 1e-5

    # No particle-system settings should be touched by a color-only change.
    settings = sliced_obj.particle_systems[0].settings
    assert settings.count > 0


@test("live fur refresh: editing piece.fur_length while fur is shown rescales normal/tangent factor immediately, without recalibrating alignment")
def test_live_refresh_fur_length():
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    for piece in mesh_obj.seams_to_fur_pieces:
        piece.grain_direction = (0.0, 1.0, 0.0)
        piece.grain_anchor = (0.0, 0.0, 0.5)
        piece.has_grain_direction = True
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}

    piece = mesh_obj.seams_to_fur_pieces[0]
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
    settings = sliced_obj.particle_systems[0].settings
    uv_before = [tuple(item.uv) for item in sliced_obj.data.uv_layers[0].data]

    piece.fur_length = 0.1
    settings = sliced_obj.particle_systems[0].settings  # re-fetch defensively
    import math

    magnitude = math.sqrt(settings.normal_factor**2 + settings.tangent_factor**2)
    actual_length = settings.hair_step * magnitude
    assert abs(actual_length - 0.1) < 1e-5, (
        f"expected rescaled length 0.1, got {actual_length}"
    )

    # The UV data (which encodes the comb angle) must be untouched by a
    # length-only change - a full re-sync would rebuild it, but that's
    # deliberately skipped here for live-drag performance.
    uv_after = [tuple(item.uv) for item in sliced_obj.data.uv_layers[0].data]
    assert uv_before == uv_after, "fur_length-only refresh must not rebuild the UV layer"


@test("live fur refresh: committing a grain direction while fur is shown fully re-syncs that piece's fur")
def test_live_refresh_grain_direction_commit():
    # Exercises exactly what SEAMS_TO_FUR_OT_set_grain_direction._apply's commit
    # branch does (property writes + refresh_piece_fur_full), without
    # routing through the full modal operator (which also needs a bound
    # _place_flat_preview/instance context irrelevant to this refresh
    # behavior - see set_grain_direction's own tests for that part).
    _clean_scene()
    mesh_obj = _cube_with_seam_loop()
    assert bpy.ops.seams_to_fur.show_preview(mode="FUR") == {"FINISHED"}

    piece = mesh_obj.seams_to_fur_pieces[0]
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
    settings_before = sliced_obj.particle_systems[0].settings
    assert settings_before.tangent_factor == 0.0, "no grain direction yet - should still be normal-only"

    from bl_ext.user_default.seams_to_fur.operators import fur

    piece.grain_anchor = (0.0, 0.0, 0.5)
    piece.grain_direction = (0.0, 1.0, 0.0)
    piece.has_grain_direction = True
    fur.refresh_piece_fur_full(bpy.context, mesh_obj, piece)

    piece = next(p for p in mesh_obj.seams_to_fur_pieces if p.uuid == piece.uuid)  # re-fetch, refresh may re-sync pieces
    sliced_obj = bpy.data.objects[f"{mesh_obj.name}.{piece.name}.sliced"]
    settings_after = sliced_obj.particle_systems[0].settings
    assert settings_after.tangent_factor > 0.0, "grain-direction commit must live-refresh the fur to comb, not stay normal-only"


@test("live fur refresh hooks are safe no-ops when the fur preview isn't currently shown")
def test_live_refresh_noop_when_fur_not_shown():
    _clean_scene()
    mesh_obj = _flat_plane_with_piece()
    piece = mesh_obj.seams_to_fur_pieces[0]
    # No fur preview - no fur modifier exists on the sliced object (if any).
    piece.color = (0.3, 0.6, 0.1, 1.0)
    piece.fur_length = 0.05
    from bl_ext.user_default.seams_to_fur.operators import fur

    fur.refresh_piece_fur_full(bpy.context, mesh_obj, piece)  # must not raise


def _selection_modules():
    from bl_ext.user_default.seams_to_fur.operators import links, selection

    return links, selection


@test("selection: list and viewport agree, ranges and Select All work, and clicking a row selects just that piece")
def test_piece_selection():
    links, selection = _selection_modules()
    for preview_shown in (True, False):
        _clean_scene()
        mesh_obj = _mirrored_plane_two_pieces()
        if preview_shown:
            assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
        bpy.context.view_layer.objects.active = mesh_obj
        a, b = (p.uuid for p in mesh_obj.seams_to_fur_pieces)
        selected = lambda: selection.selected_uuids(bpy.context, mesh_obj)

        mesh_obj.seams_to_fur_list_index = 0
        assert mesh_obj.seams_to_fur_active_piece_index == 0 and selected() == {a}
        assert bpy.ops.seams_to_fur.select_piece(index=1) == {"FINISHED"}
        assert selected() == {a, b}
        if preview_shown:
            assert {o.get(links.PIECE_UUID_PROP) for o in bpy.context.selected_objects} >= {a, b}
        assert bpy.ops.seams_to_fur.select_piece(index=1) == {"FINISHED"}
        assert selected() == {a}
        mesh_obj.seams_to_fur_list_index = 0
        assert bpy.ops.seams_to_fur.select_piece(index=1, extend_range=True) == {"FINISHED"}
        assert selected() == {a, b}
        mesh_obj.seams_to_fur_list_index = 1
        assert selected() == {b}
        assert bpy.ops.seams_to_fur.select_all_pieces() == {"FINISHED"}
        assert selected() == {a, b}


@test("panel edits apply to every selected piece, while plain properties change just one")
def test_edit_selection():
    _links, selection = _selection_modules()
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()
    mesh_obj.seams_to_fur_mirror_selection = False
    first, second = mesh_obj.seams_to_fur_pieces
    first.offset_mm = 3.0
    assert second.offset_mm != 3.0

    mesh_obj.seams_to_fur_list_index = 0
    first.edit_offset_mm = 4.0
    assert first.offset_mm == 4.0 and second.offset_mm != 4.0

    selection.select(bpy.context, mesh_obj, {first.uuid, second.uuid})
    first.edit_offset_mm = 5.0
    first.edit_color = (0.25, 0.5, 0.75, 1.0)
    first.edit_fur_length_mm = 40.0
    for piece in (first, second):
        assert piece.offset_mm == 5.0
        assert tuple(piece.color) == (0.25, 0.5, 0.75, 1.0)
        assert abs(piece.fur_length - 0.04) < 1e-6
    assert abs(second.edit_fur_length_mm - 40.0) < 1e-3

    # A row that isn't part of the selection is edited on its own.
    selection.select(bpy.context, mesh_obj, {first.uuid})
    second.edit_offset_mm = 7.0
    assert first.offset_mm == 5.0 and second.offset_mm == 7.0


@test("Mirror Selection applies every setting to the piece on the other side, with the grain direction mirrored")
def test_mirror_selection():
    _links, selection = _selection_modules()
    _clean_scene()
    mesh_obj = _mirrored_plane_two_pieces()
    first, second = mesh_obj.seams_to_fur_pieces
    assert selection.partners(mesh_obj) == {first.uuid: second.uuid, second.uuid: first.uuid}
    for piece in (first, second):
        piece.has_grain_direction = True
    mesh_obj.seams_to_fur_mirror_selection = True
    mesh_obj.seams_to_fur_list_index = 0

    first.edit_offset_mm = 6.0
    first.edit_color = (0.5, 0.25, 0.75, 1.0)
    assert bpy.ops.seams_to_fur.set_fur_length(length_m=0.012) == {"FINISHED"}
    first.edit_grain_direction = (0.6, 0.8, 0.0)
    assert second.offset_mm == 6.0 and tuple(second.color) == (0.5, 0.25, 0.75, 1.0)
    assert abs(second.fur_length - 0.012) < 1e-6
    for got, expected in zip(second.grain_direction, (-0.6, 0.8, 0.0)):
        assert abs(got - expected) < 1e-5, tuple(second.grain_direction)

    assert bpy.ops.seams_to_fur.reset_grain_direction() == {"FINISHED"}
    assert not first.has_grain_direction and not second.has_grain_direction

    mesh_obj.modifiers.clear()
    assert selection.partners(mesh_obj) == {} and len(selection.targets(bpy.context, mesh_obj)) == 1


@test("set_grain_direction: a drag on one selected piece sets the others too, mirrored on the other side")
def test_grain_drag_on_selection():
    import types

    from bl_ext.user_default.seams_to_fur.operators import grain
    from mathutils import Vector

    _links, selection = _selection_modules()
    for mirror in (False, True):
        _clean_scene()
        mesh_obj = _mirrored_plane_two_pieces()
        mesh_obj.seams_to_fur_mirror_selection = mirror
        assert bpy.ops.seams_to_fur.show_preview(mode="COLOR") == {"FINISHED"}
        first, second = mesh_obj.seams_to_fur_pieces
        # With mirroring, selecting one is enough.
        selection.select(bpy.context, mesh_obj, {first.uuid} if mirror else {first.uuid, second.uuid})

        op = types.SimpleNamespace(mesh_obj=mesh_obj, piece=first, mirror_piece=None)
        OpCls = grain.SEAMS_TO_FUR_OT_set_grain_direction
        OpCls._build_bvhs(op, bpy.context)
        changed = OpCls._apply_to_rest(op, bpy.context, Vector((0.6, 0.8, 0.0)))
        assert [p.uuid for p in changed] == [second.uuid] and second.has_grain_direction
        expected = (-0.6 if mirror else 0.6, 0.8, 0.0)
        assert all(abs(a - b) < 1e-5 for a, b in zip(second.grain_direction, expected)), tuple(second.grain_direction)
        assert (Vector(second.grain_anchor) - Vector(second.sample_point)).length < 1e-4


def run_all():
    bpy.ops.preferences.addon_enable(module=ADDON_MODULE)

    failures = []
    for name, fn in _results:
        try:
            fn()
            print(f"PASS: {name}")
        except Exception:
            failures.append(name)
            print(f"FAIL: {name}")
            traceback.print_exc()

    print()
    print(f"{len(_results) - len(failures)}/{len(_results)} tests passed")
    if failures:
        print("Failed: " + ", ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    run_all()
