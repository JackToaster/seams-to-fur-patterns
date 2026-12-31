import textwrap

import bpy
import bpy.utils.previews
from bpy.app.handlers import persistent
from bpy.types import Panel, UIList

from ..backends import bff
from ..fur_colors import FUR_COLOR_SWATCHES
from ..operators import cutting, distortion, grain, jobs, links, pieces, preview, selection, target


# Session-only cache (not scene data) of the last active object we synced
# the Pieces list's selection from - see _sync_from_object.
_last_synced_object_name = None

# Dummy owner object for the msgbus subscription below - Blender's
# recommended pattern (see bpy.msgbus docs) for a stable, addon-lifetime-
# scoped subscription handle.
_msgbus_owner = object()

# One flat-color icon per FUR_COLOR_SWATCHES entry, generated once (not
# loaded from files - there are no swatch image files, just RGB tuples) so
# each color button in the Fur Colors panel actually shows its own color
# instead of a generic icon. Built lazily on first draw, not at register()
# time, since a fresh preview needs Blender's image/icon system already
# running.
_fur_color_previews = None


def _get_fur_color_previews():
    global _fur_color_previews
    if _fur_color_previews is None:
        _fur_color_previews = bpy.utils.previews.new()
        for name, color in FUR_COLOR_SWATCHES:
            preview = _fur_color_previews.new(name)
            preview.image_size = (8, 8)
            r, g, b = color
            pixels = [r, g, b, 1.0] * (8 * 8)
            preview.image_pixels_float = pixels
    return _fur_color_previews


def _sync_from_object(context, raw_obj):
    """Selecting a piece's object in the viewport (in the 3D
    preview, or a flattened pattern piece) selects the same piece in the
    Pieces list, so e.g. the grain direction / fur length fields update to
    match what's actually selected. Only re-syncs when the active object
    itself just changed, tracked via a session-only cache - otherwise this
    would fight a manual click in the list itself on every subsequent call
    while the same viewport object stays active."""
    global _last_synced_object_name
    current_name = raw_obj.name if raw_obj is not None else None
    if current_name == _last_synced_object_name:
        return
    _last_synced_object_name = current_name
    if raw_obj is None:
        return
    mesh_obj = target.resolve_mesh_obj(context)
    if mesh_obj is None:
        return
    index = target.resolve_piece_index(context, mesh_obj)
    if index is not None and mesh_obj.seams_to_fur_active_piece_index != index:
        mesh_obj.seams_to_fur_active_piece_index = index


def _sync_active_piece_from_selection(context, mesh_obj):
    """Panel-draw-time entry point - thin wrapper for _sync_from_object,
    kept as a cheap fallback alongside the msgbus subscription below (the
    real, reliable trigger: a panel only redraws on its own schedule, which
    isn't guaranteed to fire promptly - or in a background/headless
    context, at all - on a bare selection change).

    Reads target.view_layer_active(context), not context.active_object -
    the two differ once the active object is hidden (confirmed live: a
    3D preview hides the base mesh, and context.active_object
    then goes None even though the view layer's active pointer still holds
    it - see that function's docstring)."""
    raw_obj = target.view_layer_active(context)
    # Nothing can be written while drawing.
    if (raw_obj.name if raw_obj is not None else None) != _last_synced_object_name:
        if not bpy.app.timers.is_registered(_sync_later):
            bpy.app.timers.register(_sync_later, first_interval=0.0)


def _sync_later():
    _on_active_object_change()


def _on_active_object_change():
    """msgbus notify callback: fires specifically when the active object
    (bpy.types.LayerObjects.active) changes, which is the actual reliable
    signal for "the user clicked something else in the viewport" - unlike
    panel draw() timing, or bpy.app.handlers.depsgraph_update_post (which
    doesn't necessarily fire for a pure selection/active-object change with
    no other scene data touched)."""
    context = bpy.context
    view_layer = context.view_layer
    raw_obj = view_layer.objects.active if view_layer is not None else None
    _sync_from_object(context, raw_obj)
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


@persistent
def _subscribe_msgbus(*_args):
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.LayerObjects, "active"),
        owner=_msgbus_owner,
        args=(),
        notify=_on_active_object_change,
    )


def _wrapped(context, layout, text):
    # Labels don't wrap by themselves; a character is about 7 px.
    characters = int(context.region.width / (7 * context.preferences.system.ui_scale)) - 6
    for line in textwrap.wrap(text, max(20, characters)):
        layout.label(text=line)


def _draw_preview(layout, obj, signature):
    """One button per way of showing the 3D preview (red if clicking it means
    cutting the mesh again), then show/hide and delete."""
    built = preview.is_built(obj)
    visible = built and preview.is_visible(obj)
    column = layout.column(align=True)
    column.label(text="3D Preview:")
    row = column.row(align=True)
    modes = row.row(align=True)
    modes.alert = signature is not None and built and preview.is_stale(obj, signature)
    for mode, (label, _description) in preview.MODES.items():
        shown = visible and obj.seams_to_fur_preview_mode == mode
        modes.operator("seams_to_fur.show_preview", text=label, depress=shown).mode = mode
    row.operator("seams_to_fur.toggle_preview", icon="HIDE_OFF" if visible else "HIDE_ON", text="")
    row.operator("seams_to_fur.clear_preview", icon="X", text="")

    # Read-only: draw() must never create or change the material itself.
    ramp = distortion.existing_ramp() if visible and obj.seams_to_fur_preview_mode == "DISTORTION" else None
    if ramp is not None:
        column.template_color_ramp(ramp, "color_ramp", expand=False)
        legend = column.row(align=True)
        limit = distortion.DISTORTION_STRETCH_LIMIT * 100.0
        legend.label(text=f"-{limit:.0f}% bunched")
        legend.label(text="0%")
        legend.label(text=f"+{limit:.0f}% stretched")


class SEAMS_TO_FUR_UL_pieces(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        selected = item.uuid in selection.selected_uuids(context, data)
        row.operator(
            "seams_to_fur.select_piece", text="", emboss=False, icon="CHECKBOX_HLT" if selected else "CHECKBOX_DEHLT"
        ).index = index
        row.prop(item, "name", text="", emboss=False)
        if item.error_message:
            row.label(text="", icon="ERROR")
        elif pieces.is_outdated(data, item):
            row.label(text="", icon="FILE_REFRESH")
        row.prop(item, "edit_offset_mm", text="")
        row.prop(item, "edit_color", text="")


class SEAMS_TO_FUR_PT_main(Panel):
    bl_label = "Seams to Fur Patterns"
    bl_idname = "SEAMS_TO_FUR_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Seams to Fur"

    def draw(self, context):
        layout = self.layout
        job = jobs.current()
        if job is not None:
            box = layout.box()
            box.label(text=f"{job.label}...", icon="SORTTIME")
            box.progress(text=job.text, factor=job.fraction)
            box.operator("seams_to_fur.cancel", icon="CANCEL")
            layout = layout.column()
            layout.enabled = False
        # target.view_layer_active(context), not context.active_object -
        # the two differ once the active object is hidden (confirmed live:
        # showing the 3D preview hides the base mesh, and
        # context.active_object then goes None even though the view
        # layer's active pointer still holds it - see that function's
        # docstring). Using the raw pointer is what keeps this panel from
        # dropping to "Select a mesh object" the instant a preview hides
        # its own source mesh.
        raw_obj = target.view_layer_active(context)

        import os

        try:
            bff.find_binary(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            backend_ok = True
        except bff.BFFError:
            backend_ok = False

        box = layout.box()
        row = box.row()
        if backend_ok:
            row.label(text="Flattening backend ready", icon="CHECKMARK")
        else:
            row.label(text="Flattening backend missing", icon="ERROR")
            box.label(text="See Preferences > Add-ons > Seams to Fur Patterns", icon="INFO")

        if raw_obj is None:
            layout.label(text="Select a mesh object", icon="INFO")
            return

        if links.is_seam_curve(raw_obj):
            # The active object is itself a seam curve skeleton, not the
            # source mesh - Tab into Edit Mode to move/extrude/merge/delete
            # its points directly, and add modifiers (Mirror, Array, ...)
            # via the normal Modifier Properties panel.
            source = links.source_mesh(raw_obj)
            label = f"Seam curve for '{source.name}'" if source is not None else "Seam curve (its mesh was deleted)"
            layout.label(text=label, icon="MESH_DATA")
            layout.operator("seams_to_fur.mirror_seam_curve", icon="MOD_MIRROR", text="Mirror Seam Curve")
            layout.operator("seams_to_fur.refresh_seam_display", icon="FILE_REFRESH", text="Refresh Display")
            return

        # Resolves any Seams to Fur Patterns-generated object (3D preview,
        # flattened pattern piece) the user clicked on back to its
        # source mesh, so these controls stay put instead of disappearing
        # the moment the user clicks something other than the base mesh.
        obj = target.resolve_mesh_obj(context)
        if obj is None or obj.type != "MESH":
            layout.label(text="Select a mesh object", icon="INFO")
            return

        if obj is not raw_obj:
            layout.label(text=f"Editing '{obj.name}'", icon="INFO")

        _sync_active_piece_from_selection(context, obj)

        seam_row = layout.row(align=True)
        seam_row.operator("seams_to_fur.draw_seam_curve", icon="GREASEPENCIL", text="Draw Seam Curve")
        seam_row.operator("seams_to_fur.add_empty_seam_curve", icon="ADD", text="Add Empty")

        settings_box = layout.box()
        settings_box.prop(obj, "seams_to_fur_thickness_mm")
        settings_box.prop(obj, "seams_to_fur_placement_mode")
        # None while editing, when it can't be known.
        signature = cutting.signature_for_drawing(context, obj)
        _draw_preview(settings_box, obj, signature)

        col = layout.column()
        col.label(text="Pieces:")
        col.template_list(
            "SEAMS_TO_FUR_UL_pieces",
            "",
            obj,
            "seams_to_fur_pieces",
            obj,
            "seams_to_fur_list_index",
            rows=4,
        )
        select_row = col.row(align=True)
        select_row.operator("seams_to_fur.select_all_pieces", text="Select All")
        mirror = select_row.row(align=True)
        mirror.enabled = selection.has_mirror(obj)
        mirror.prop(obj, "seams_to_fur_mirror_selection", icon="MOD_MIRROR", toggle=True)

        if 0 <= obj.seams_to_fur_active_piece_index < len(obj.seams_to_fur_pieces):
            active_piece = obj.seams_to_fur_pieces[obj.seams_to_fur_active_piece_index]
            if active_piece.error_message:
                err_box = layout.box()
                err_box.alert = True
                col = err_box.column(align=True)
                col.label(text=f"'{active_piece.name}' failed to flatten:", icon="ERROR")
                _wrapped(context, col, active_piece.error_message)

        row = layout.row(align=True)
        row.operator("seams_to_fur.flatten_piece", icon="FILE_REFRESH")
        row.operator("seams_to_fur.reset_placement", icon="LOOP_BACK")

        for message, _places in cutting.warnings_of(obj):
            col = layout.box().column(align=True)
            col.label(text="Seams may have gaps:", icon="ERROR")
            _wrapped(context, col, message)

        changed = signature not in (None, obj.seams_to_fur_cut_signature)
        if changed and obj.seams_to_fur_pieces:
            layout.label(text="Changed since the last flatten", icon="FILE_REFRESH")
        layout.operator("seams_to_fur.flatten_all", icon="MOD_TRIANGULATE")
        layout.separator()
        layout.prop(obj, "seams_to_fur_pack")
        if obj.seams_to_fur_pack:
            pack_box = layout.box()
            size_row = pack_box.row(align=True)
            size_row.prop(obj, "seams_to_fur_sheet_width_in", text="W (in)")
            size_row.prop(obj, "seams_to_fur_sheet_height_in", text="H (in)")
            pack_box.prop(obj, "seams_to_fur_pack_spacing_mm")
            pack_box.prop(obj, "seams_to_fur_pack_rotation")
        export_row = layout.row(align=True)
        export_row.operator("seams_to_fur.export_svg", icon="EXPORT")
        export_row.operator("seams_to_fur.export_dxf", icon="EXPORT")


class SEAMS_TO_FUR_PT_appearance(Panel):
    bl_label = "Appearance (Color / Fur)"
    bl_idname = "SEAMS_TO_FUR_PT_appearance"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Seams to Fur"
    bl_parent_id = "SEAMS_TO_FUR_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return obj is not None and obj.type == "MESH"

    def draw(self, context):
        layout = self.layout
        layout.enabled = not jobs.busy()
        obj = target.resolve_mesh_obj(context)
        if obj is None:
            return
        shown = selection.shown_piece(context, obj)
        if shown is not None:
            row = layout.row(align=True)
            row.label(text=f"Applies to: {selection.summary(context, obj)}", icon="RESTRICT_SELECT_OFF")
            mirror = row.row()
            mirror.enabled = selection.has_mirror(obj)
            mirror.prop(obj, "seams_to_fur_mirror_selection", icon="MOD_MIRROR", text="", toggle=True)

        color_row = layout.row(align=True)
        color_row.operator("seams_to_fur.sync_piece_colors", icon="MATERIAL")
        color_row.prop(obj, "seams_to_fur_auto_color", icon="COLOR", text="Auto", toggle=True)

        fur_colors_header = layout.row(align=True)
        fur_colors_header.prop(
            obj,
            "seams_to_fur_show_fur_colors",
            icon="TRIA_DOWN" if obj.seams_to_fur_show_fur_colors else "TRIA_RIGHT",
            text="Fur Colors",
            emboss=False,
        )
        if obj.seams_to_fur_show_fur_colors:
            fur_colors_box = layout.box()
            fur_colors_box.label(text="Select pieces in the list or viewport, then click a swatch", icon="INFO")
            pcoll = _get_fur_color_previews()
            grid = fur_colors_box.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
            for name, color in FUR_COLOR_SWATCHES:
                op = grid.operator("seams_to_fur.apply_swatch_color", text=name, icon_value=pcoll[name].icon_id)
                op.color = color

        grain_row = layout.row(align=True)
        grain_row.operator("seams_to_fur.set_grain_direction", icon="EMPTY_SINGLE_ARROW")

        arrows_visible_sub = grain_row.row(align=True)
        arrows_visible_sub.enabled = grain.grain_arrows_exist()
        arrows_visible_sub.operator(
            "seams_to_fur.toggle_grain_arrows",
            icon="HIDE_OFF" if grain.grain_arrows_visible() else "HIDE_ON",
            text="",
        )
        layout.label(text="Click a piece in the 3D preview, then drag", icon="INFO")

        reset_row = layout.row(align=True)
        reset_row.operator("seams_to_fur.reset_grain_direction", icon="X", text="Reset")
        reset_row.operator("seams_to_fur.reset_all_grain_directions", icon="X", text="Reset All")

        if shown is not None:
            layout.prop(shown, "edit_color")
            layout.prop(shown, "edit_grain_direction", text="Grain Dir.")
            layout.prop(shown, "edit_fur_length_mm")
            length_row = layout.row(align=True)
            for length_mm in (50, 40, 25, 12, 6):
                length_op = length_row.operator("seams_to_fur.set_fur_length", text=f"{length_mm}")
                length_op.length_m = length_mm / 1000.0


_classes = (
    SEAMS_TO_FUR_UL_pieces,
    SEAMS_TO_FUR_PT_main,
    SEAMS_TO_FUR_PT_appearance,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    _subscribe_msgbus()
    if _subscribe_msgbus not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_subscribe_msgbus)


def unregister():
    if bpy.app.timers.is_registered(_sync_later):
        bpy.app.timers.unregister(_sync_later)
    global _fur_color_previews
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    if _subscribe_msgbus in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_subscribe_msgbus)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
    if _fur_color_previews is not None:
        bpy.utils.previews.remove(_fur_color_previews)
        _fur_color_previews = None
