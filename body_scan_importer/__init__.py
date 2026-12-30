"""Import the rigged body that ``bodyscan rig`` writes (body_rigged.blend) and put it in
the pose it was scanned in, an A-pose or a T-pose."""

from pathlib import Path

import bpy
from bpy.props import EnumProperty, PointerProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

RIG_FILE = "body_rigged.blend"
# pose -> name of its action in the file, button label, tooltip
POSES = {
    "SCAN": ("Standing", "Scan Pose", "The person's average stance during the scan"),
    "A": ("A-pose", "A-Pose", "Arms angled down; the rig's rest pose"),
    "T": ("T-pose", "T-Pose", "Arms straight out sideways, palms down"),
}
POSE_ITEMS = [(k, label, tip) for k, (_, label, tip) in POSES.items()]


class BodyScanSettings(bpy.types.PropertyGroup):
    """On the armature. Pointers, not names, so that several scans can be in one file."""
    pose_scan: PointerProperty(type=bpy.types.Action)
    pose_a: PointerProperty(type=bpy.types.Action)
    pose_t: PointerProperty(type=bpy.types.Action)

    def action(self, pose):
        return getattr(self, f"pose_{pose.lower()}")


def find_rig(obj):
    """The imported scan's armature that ``obj`` is or belongs to, else None."""
    while obj is not None:
        if obj.type == "ARMATURE" and obj.body_scan.pose_a:
            return obj
        obj = obj.parent
    return None


def apply_pose(rig, pose):
    """Set every bone to a stored pose. No action is assigned, so the bones stay free to edit."""
    action = rig.body_scan.action(pose)
    if action is None:
        raise RuntimeError(f"the {POSES[pose][1]} is no longer in this file; import the scan again")
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    rig.path_resolve(curve.data_path)[curve.array_index] = curve.evaluate(1)
    rig.update_tag(refresh={"DATA"})


def import_scan(context, path, pose="SCAN"):
    """Add the scan in ``path`` (the rig file or its folder) to the scene. Returns the armature."""
    path = Path(bpy.path.abspath(str(path)))
    if path.is_dir():
        path = path / RIG_FILE
    if not path.is_file():
        raise RuntimeError(f"No {path.name} in {path.parent}. Create it with: bodyscan rig {path.parent}")
    actions = [action for action, _, _ in POSES.values()]
    try:
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            complete = {"Rig", "Body"} <= set(src.objects) and set(actions) <= set(src.actions)
            if complete:
                dst.objects = ["Rig", "Body"]
                dst.actions = list(actions)
    except OSError as e:
        raise RuntimeError(f"Could not read {path.name}: {e}") from e
    if not complete:
        raise RuntimeError(f"{path.name} is not a rigged body scan")
    rig, body = dst.objects
    name = path.parent.name if path.name == RIG_FILE else path.stem
    rig.name, body.name = f"{name} Rig", name
    rig.data.name, body.data.name = rig.name, body.name
    if rig.animation_data:
        rig.animation_data_clear()
    for key, action in zip(POSES, dst.actions):
        action.name = f"{name} {POSES[key][1]}"
        setattr(rig.body_scan, f"pose_{key.lower()}", action)
        action.use_fake_user = False  # the rig keeps it, and deleting the rig frees it
    # the file is in metres
    rig.scale = [1 / context.scene.unit_settings.scale_length] * 3
    for obj in (rig, body):
        context.collection.objects.link(obj)
    for obj in context.selected_objects:
        obj.select_set(False)
    body.select_set(True)
    context.view_layer.objects.active = body
    apply_pose(rig, pose)
    return rig


class BODYSCAN_OT_import(bpy.types.Operator, ImportHelper):
    bl_idname = "body_scan.import_rig"
    bl_label = "Import Body Scan"
    bl_description = f"Import a rigged body scan: a reconstruction folder or its {RIG_FILE}"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".blend"
    filter_glob: StringProperty(default="*.blend", options={"HIDDEN"})
    pose: EnumProperty(name="Pose", items=POSE_ITEMS, default="SCAN")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def check(self, context):
        return False  # a folder is fine: don't let ImportHelper add ".blend" to it

    def execute(self, context):
        try:
            rig = import_scan(context, self.filepath, self.pose)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported {rig.children[0].name}")
        return {"FINISHED"}


class BODYSCAN_OT_apply_pose(bpy.types.Operator):
    bl_idname = "body_scan.apply_pose"
    bl_label = "Apply Pose"
    bl_options = {"REGISTER", "UNDO"}

    pose: EnumProperty(name="Pose", items=POSE_ITEMS, default="SCAN")

    @classmethod
    def description(cls, context, properties):
        return POSES[properties.pose][2] + ". Replaces the current pose"

    @classmethod
    def poll(cls, context):
        if context.mode not in {"OBJECT", "POSE"}:
            cls.poll_message_set("Switch to Object or Pose Mode first")
            return False
        if find_rig(context.active_object) is None:
            cls.poll_message_set("Select an imported body scan or its rig")
            return False
        return True

    def execute(self, context):
        try:
            apply_pose(find_rig(context.active_object), self.pose)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class BODYSCAN_PT_panel(bpy.types.Panel):
    bl_label = "Body Scan"
    bl_idname = "BODYSCAN_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Body Scan"

    def draw(self, context):
        layout = self.layout
        layout.operator(BODYSCAN_OT_import.bl_idname, icon="IMPORT")
        rig = find_rig(context.active_object)
        col = layout.column(align=True)
        col.label(text=rig.name if rig else "Select an imported scan to pose it", icon="ARMATURE_DATA" if rig else "INFO")
        for pose, (_, label, _) in POSES.items():
            col.operator(BODYSCAN_OT_apply_pose.bl_idname, text=label).pose = pose
        if rig and rig.animation_data and rig.animation_data.action:
            layout.label(text="Animated: playback overrides these poses", icon="ERROR")


def menu_import(self, context):
    self.layout.operator(BODYSCAN_OT_import.bl_idname, text="Body Scan (body_rigged.blend)")


CLASSES = (BodyScanSettings, BODYSCAN_OT_import, BODYSCAN_OT_apply_pose, BODYSCAN_PT_panel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.body_scan = PointerProperty(type=BodyScanSettings)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    del bpy.types.Object.body_scan
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
