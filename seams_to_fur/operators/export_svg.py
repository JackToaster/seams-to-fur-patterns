import bpy
from bpy.props import FloatProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper

from ..export import svg as svg_export
from . import export_common, jobs, target


class SEAMS_TO_FUR_OT_export_svg(Operator, ExportHelper):
    """Export all flattened pattern pieces for the active object to an SVG file"""

    bl_idname = "seams_to_fur.export_svg"
    bl_label = "Export Sewing Pattern (SVG)"
    bl_options = {"REGISTER"}

    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg", options={"HIDDEN"})

    seam_allowance_mm: FloatProperty(
        name="Seam Allowance (mm)",
        description=(
            "Default seam allowance for pieces that don't have their own set "
            "(offset_mm == 0). Pieces with their own nonzero seam allowance are "
            "left exactly as configured - this never overrides them. 0 leaves "
            "every not-yet-configured piece with no cut line, as before"
        ),
        default=0.0,
        min=0.0,
        soft_max=25.0,
    )

    @classmethod
    def poll(cls, context):
        obj = target.resolve_mesh_obj(context)
        return not jobs.busy() and obj is not None and len(obj.seams_to_fur_pieces) > 0

    def execute(self, context):
        gathered = export_common.pieces_for_export(self, context)
        if gathered is None:
            return {"CANCELLED"}
        pieces, sheets = gathered

        svg_doc = svg_export.build_svg(pieces, sheets=sheets)
        with open(self.filepath, "w") as f:
            f.write(svg_doc)

        self.report({"INFO"}, export_common.export_summary(pieces, sheets, self.filepath))
        return {"FINISHED"}


_classes = (SEAMS_TO_FUR_OT_export_svg,)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
