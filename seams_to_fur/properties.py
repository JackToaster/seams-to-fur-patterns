"""Per-piece pattern data model.

`seam_allowance` (per edge) is reserved and unused; everything else is live.
"""

import contextlib
import math

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

_updates_suspended = False


@contextlib.contextmanager
def suspend_updates():
    """Skips the live-refresh callbacks below while pieces are rewritten in
    bulk: a half-restored piece must not redraw (or delete) its objects."""
    global _updates_suspended
    previous, _updates_suspended = _updates_suspended, True
    try:
        yield
    finally:
        _updates_suspended = previous


class SeamsToFurEdgeAllowance(PropertyGroup):
    """Reserved for Phase 2 per-edge seam allowance. Unused in Phase 1."""

    boundary_index: IntProperty(
        name="Boundary Segment Index",
        description="Index of the boundary edge segment this allowance applies to",
    )
    allowance_mm: FloatProperty(
        name="Allowance (mm)",
        default=0.0,
    )


class SeamsToFurSeamPartnerPoint(PropertyGroup):
    """One point along a shared-seam run - see SeamsToFurSeamPartner."""

    co: FloatVectorProperty(size=3)


class SeamsToFurSeamPartner(PropertyGroup):
    """One contiguous run of the resolved cut that separates this piece from
    a specific other piece - i.e. a boundary the two pieces actually get
    sewn together along. Computed by geometry.islands.find_seam_partners
    from the same evaluated-mesh cut every rebake already produces, and
    consumed by the fabrication-output exporters for notch placement.

    `points` are ordered 3D positions in the *source mesh's own local
    space* (not this piece's flattened space) - a raw boundary-loop index
    doesn't correspond 1:1 to a position in either piece's own flattened
    output, since split_island_for_flatten duplicates vertices along
    internal wedge boundaries. Storing real positions and matching them
    against each flattened piece's own "seams_to_fur_orig_co" attribute (the same
    3D<->2D correspondence the grain-direction arrows already use) is the
    robust way to find the corresponding point post-flatten, on either
    side, regardless of any duplication.
    """

    partner_piece_uuid: StringProperty(name="Partner Piece UUID")
    points: CollectionProperty(type=SeamsToFurSeamPartnerPoint)


class SeamsToFurPieceSettings(PropertyGroup):
    """One entry per pattern piece (mesh island) on the source object."""

    piece_id: IntProperty(
        name="Piece ID",
        description="Index of this piece's island in the last cut - not stable, use uuid",
    )
    uuid: StringProperty(
        name="UUID",
        description="Stable identity across re-bakes, independent of piece_id reassignment",
    )
    name: StringProperty(
        name="Name",
        default="Piece",
    )
    def _update_offset(self, context):
        if _updates_suspended:
            return
        from .operators import flatten

        flatten.refresh_cut_line(context, self.id_data, self)

    offset_mm: FloatProperty(
        name="Offset (mm)",
        description="Grow (positive) or shrink (negative) the flattened boundary",
        default=0.0,
        soft_min=-50.0,
        soft_max=50.0,
        unit="NONE",
        update=_update_offset,
    )
    # Fingerprints of this piece's shape (see geometry.islands.island_hash):
    # as of the last time the piece list was synced, and the one its
    # flattened object was made from - empty if that failed. The piece is
    # outdated if they differ (operators.pieces.is_outdated).
    island_hash: StringProperty(options={"HIDDEN"})
    baked_island_hash: StringProperty(options={"HIDDEN"})
    # The generated objects themselves. Read them through links.flat_object/
    # links.cut_line, which also check that they're still in the scene and
    # belong to this mesh.
    flat_object: PointerProperty(type=bpy.types.Object)
    cut_line: PointerProperty(type=bpy.types.Object)
    # Their current names, for scripts. Files from before the pointers
    # existed stored only these (see links.migrate).
    flattened_object: StringProperty(
        name="Flattened Object",
        description="Name of the flat mesh Object produced by the last bake, if any (read-only)",
        get_transform=lambda self, value, _is_set: self.flat_object.name if self.flat_object else value,
    )
    cut_line_object: StringProperty(
        name="Cut Line Object",
        description="Name of the generated offset-boundary Curve object, if offset_mm != 0 (read-only)",
        get_transform=lambda self, value, _is_set: self.cut_line.name if self.cut_line else value,
    )

    def _get_flatten_dirty(self):
        from .operators import pieces

        return pieces.is_outdated(self.id_data, self)

    # For scripts. Worked out, not stored.
    flatten_dirty: BoolProperty(
        name="Needs Flattening",
        description=(
            "Whether this piece changed since it was flattened, as of the last time the mesh was cut "
            "for flattening (read-only). Doesn't notice later changes to the mesh or its seams"
        ),
        get=_get_flatten_dirty,
    )
    error_message: StringProperty(
        name="Error",
        description="Set when the last flatten attempt for this piece failed; cleared on success",
    )
    sample_point: FloatVectorProperty(
        name="Sample Point",
        description=(
            "Local-space centroid of one face in this piece from the last "
            "bake, used to re-identify the same piece across re-bakes since "
            "modifiers (e.g. Subdivision) mean face indices aren't stable "
            "between evaluations"
        ),
        size=3,
    )

    # --- Phase 2 ---
    def _update_color(self, context):
        # Cheap live feedback only (flattened object's viewport color, and -
        # if a fur preview is currently shown for this piece - its fur
        # material's color) so dragging the color picker stays responsive;
        # the full per-piece material rebuild on the source mesh is
        # explicit (seams_to_fur.sync_piece_colors) since it's too heavy to run on
        # every color-drag tick.
        if _updates_suspended:
            return
        from .operators import fur, links

        flat_obj = links.flat_object(self.id_data, self)
        if flat_obj is not None:
            flat_obj.color = self.color

        fur.refresh_piece_fur_color(self.id_data, self)

    color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(0.8, 0.8, 0.8, 1.0),
        update=_update_color,
    )
    def _update_grain_direction(self, context):
        if _updates_suspended or not self.has_grain_direction:
            return
        from .operators import grain

        grain.refresh_grain_after_edit(context, self.id_data, self)

    grain_direction: FloatVectorProperty(
        name="Grain Direction",
        description="Local-space fabric/fur grain direction, tangent to the surface at grain_anchor",
        size=3,
        default=(1.0, 0.0, 0.0),
        update=_update_grain_direction,
    )
    grain_anchor: FloatVectorProperty(
        name="Grain Anchor",
        description=(
            "Local-space point on the piece's surface where the grain "
            "direction was clicked/dragged from - the arrow starts here, "
            "not at the piece's median point, so it stays readable on "
            "curved pieces"
        ),
        size=3,
    )
    has_grain_direction: BoolProperty(
        name="Has Grain Direction",
        description="Whether grain_direction/grain_anchor have actually been set (vs. still at their defaults)",
        default=False,
    )
    def _update_fur_length(self, context):
        # Cheap live feedback: rescales an already-shown fur preview's
        # length in place (no UV/alignment rebuild - see
        # fur.refresh_piece_fur_length for why that's both safe and
        # necessary here), so this stays responsive on every tick of a
        # live fur_length slider drag.
        if _updates_suspended:
            return
        from .operators import fur

        fur.refresh_piece_fur_length(self.id_data, self)

    fur_length: FloatProperty(
        name="Fur Length",
        description="Length of this piece's fur strands, in scene units (default 0.025 = 25mm assuming 1 unit = 1 m)",
        default=0.025,
        min=0.0001,
        soft_max=0.3,
        update=_update_fur_length,
    )
    area: FloatProperty(
        name="Area", description="Of the curved piece, with the object's scale applied (0 if not known yet)"
    )
    selected_in_list: BoolProperty(
        description="Selected, but without an object that could be selected instead - see operators.selection",
        options={"HIDDEN"},
    )

    # --- What the panel edits ---
    # Each changes all pieces that are selected (operators.selection.targets).
    def _edit(self, name, value):
        from .operators import selection

        for piece in selection.targets(bpy.context, self.id_data, self):
            setattr(piece, name, value)

    def _set_edit_color(self, value):
        from .operators import color, selection

        self._edit("color", value)
        for piece in selection.targets(bpy.context, self.id_data, self):
            color.get_or_create_piece_material(piece)

    edit_color: FloatVectorProperty(
        name="Color",
        description="Color of the selected pieces",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        get=lambda self: tuple(self.color),
        set=_set_edit_color,
    )
    edit_offset_mm: FloatProperty(
        name="Offset (mm)",
        description="Seam allowance of the selected pieces: grow (positive) or shrink (negative) their outline",
        soft_min=-50.0,
        soft_max=50.0,
        get=lambda self: self.offset_mm,
        set=lambda self, value: self._edit("offset_mm", value),
    )

    def _get_edit_fur_length(self):
        return self.fur_length * (bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0

    def _set_edit_fur_length(self, value):
        self._edit("fur_length", value / 1000.0 / (bpy.context.scene.unit_settings.scale_length or 1.0))

    edit_fur_length_mm: FloatProperty(
        name="Fur Length (mm)",
        description="Fur length of the selected pieces, in millimeters",
        min=0.1,
        soft_max=150.0,
        precision=1,
        step=100,
        get=_get_edit_fur_length,
        set=_set_edit_fur_length,
    )

    def _set_edit_grain_direction(self, value):
        from .operators import grain

        grain.set_directions(bpy.context, self.id_data, self, value)

    edit_grain_direction: FloatVectorProperty(
        name="Grain Direction",
        description=(
            "Grain direction of the selected pieces that have one, in the mesh's own axes. "
            "Drag across a piece with Set Grain Direction to give it one"
        ),
        size=3,
        get=lambda self: tuple(self.grain_direction),
        set=_set_edit_grain_direction,
    )
    seam_allowance: CollectionProperty(type=SeamsToFurEdgeAllowance)
    seam_partners: CollectionProperty(type=SeamsToFurSeamPartner)


_classes = (
    SeamsToFurEdgeAllowance,
    SeamsToFurSeamPartnerPoint,
    SeamsToFurSeamPartner,
    SeamsToFurPieceSettings,
)


def _update_auto_color(self, context):
    if self.seams_to_fur_auto_color:
        from .operators import color

        color.sync_piece_colors(self)


def _set_list_index(self, value):
    from .operators import selection

    selection.activate(bpy.context, self, value)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)

    bpy.types.Object.seams_to_fur_pieces = CollectionProperty(type=SeamsToFurPieceSettings)
    bpy.types.Object.seams_to_fur_active_piece_index = IntProperty(default=0)
    # The same for the list in the panel: clicking a row also selects the piece.
    bpy.types.Object.seams_to_fur_list_index = IntProperty(
        get=lambda self: self.seams_to_fur_active_piece_index, set=_set_list_index
    )
    # cutting.compute_signature of the cut the piece list was last synced
    # to. If it no longer matches, any piece may be outdated.
    bpy.types.Object.seams_to_fur_cut_signature = StringProperty(options={"HIDDEN"})
    bpy.types.Object.seams_to_fur_cut_warnings = StringProperty(options={"HIDDEN"})
    bpy.types.Object.seams_to_fur_preview_mode = EnumProperty(
        name="Preview Mode",
        items=[("COLOR", "Color", ""), ("DISTORTION", "Distortion", ""), ("FUR", "Fur", "")],
        options={"HIDDEN"},
    )
    bpy.types.Object.seams_to_fur_thickness_mm = FloatProperty(
        name="Material Thickness (mm)",
        description=(
            "Shells the surface outward along its normals by this full "
            "amount before cutting, so the flattened pattern accounts for "
            "material thickness (e.g. foam) rather than just the base "
            "mesh surface"
        ),
        default=0.0,
        min=0.0,
        soft_max=20.0,
    )
    bpy.types.Object.seams_to_fur_mirror_selection = BoolProperty(
        name="Mirror Selection",
        description=(
            "Apply every change to the selected pieces' mirror images as well, across the plane "
            "of the mesh's Mirror modifier. A grain direction is mirrored too"
        ),
        default=False,
    )
    bpy.types.Object.seams_to_fur_auto_color = BoolProperty(
        name="Auto Color",
        description=(
            "Keep every piece's color auto-assigned (golden-ratio hue "
            "stepping) instead of picking colors by hand - overrides "
            "whatever color each piece currently has and re-syncs "
            "immediately when turned on"
        ),
        default=False,
        update=_update_auto_color,
    )
    bpy.types.Object.seams_to_fur_show_fur_colors = BoolProperty(
        name="Show Fur Colors",
        description="Show/hide the faux-fur color swatch panel",
        default=False,
    )
    bpy.types.Object.seams_to_fur_placement_mode = EnumProperty(
        name="Placement",
        description="Where newly-flattened pieces are placed",
        items=[
            ("GRID", "Grid Layout", "Non-overlapping grid, for exporting/printing"),
            (
                "ORIGIN",
                "At Original Position",
                "Each piece's center placed where its curved piece's center was in 3D",
            ),
        ],
        default="GRID",
    )
    bpy.types.Object.seams_to_fur_pack = BoolProperty(
        name="Pack into Sheets",
        description=(
            "Export the pieces packed closely into sheets of a fixed size, separate ones for "
            "each fur color and length. Off: loose rows, to arrange by hand"
        ),
        default=True,
    )
    bpy.types.Object.seams_to_fur_sheet_width_in = FloatProperty(
        name="Sheet Width (in)",
        description="Width of a sheet, e.g. the laser bed. The fur's nap runs along the height",
        default=34.0,
        min=1.0,
        soft_max=120.0,
        precision=2,
    )
    bpy.types.Object.seams_to_fur_sheet_height_in = FloatProperty(
        name="Sheet Height (in)",
        description="Height of a sheet, e.g. the laser bed. The fur's nap runs down it",
        default=21.0,
        min=1.0,
        soft_max=120.0,
        precision=2,
    )
    bpy.types.Object.seams_to_fur_pack_spacing_mm = FloatProperty(
        name="Spacing (mm)",
        description="Smallest gap between the cut lines of two packed pieces",
        default=2.0,
        min=0.0,
        soft_max=25.0,
    )
    bpy.types.Object.seams_to_fur_pack_rotation = FloatProperty(
        name="Max Rotation",
        description=(
            "How far a packed piece may be turned away from its grain direction, either way, "
            "to fit closer. Pieces without a grain direction can also be turned by 90 or 180 degrees"
        ),
        subtype="ANGLE",
        default=math.radians(10.0),
        min=0.0,
        max=math.radians(45.0),
    )


def unregister():
    del bpy.types.Object.seams_to_fur_pack_rotation
    del bpy.types.Object.seams_to_fur_pack_spacing_mm
    del bpy.types.Object.seams_to_fur_sheet_height_in
    del bpy.types.Object.seams_to_fur_sheet_width_in
    del bpy.types.Object.seams_to_fur_pack
    del bpy.types.Object.seams_to_fur_placement_mode
    del bpy.types.Object.seams_to_fur_show_fur_colors
    del bpy.types.Object.seams_to_fur_auto_color
    del bpy.types.Object.seams_to_fur_mirror_selection
    del bpy.types.Object.seams_to_fur_thickness_mm
    del bpy.types.Object.seams_to_fur_preview_mode
    del bpy.types.Object.seams_to_fur_cut_signature
    del bpy.types.Object.seams_to_fur_cut_warnings
    del bpy.types.Object.seams_to_fur_list_index
    del bpy.types.Object.seams_to_fur_active_piece_index
    del bpy.types.Object.seams_to_fur_pieces

    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
