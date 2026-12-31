"""Long operations that don't freeze Blender.

An operator that takes a while is written as a generator, steps(), which
starts work elsewhere (another process, a thread pool) and yields for as long
as it isn't done. With a UI, a timer resumes it a few times per second, the
panel shows its progress and a Cancel button, and everything else of the
add-on is disabled. Called from a script it just runs to the end.

Cancelling closes the generator, so whatever it started has to be stopped in
a finally block.
"""

import time
import traceback

import bpy
from bpy.types import Operator

_INTERVAL = 0.05

# What an operator is doing once its result is in place, and only the preview
# still has to follow. That's not worth cancelling, and couldn't be undone.
UPDATING_PREVIEW = "Updating the preview"


class _Job:
    def __init__(self, steps, label):
        self.steps = steps
        self.label = label
        self.fraction, self.text = 0.0, "Starting"
        self.cancelled = False

    @property
    def can_cancel(self):
        return self.text != UPDATING_PREVIEW


_current = None


def current():
    """The job that's running (label, text, fraction), or None."""
    return _current


def busy():
    return _current is not None


def _redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def finish(steps):
    """Runs steps to the end, and returns what it returns."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value
        time.sleep(0.01)


class SteppedOperator:
    """Mixin for an operator with a steps(context, background) generator.
    That yields (fraction done, what it's doing), and returns the operator's
    result. If background is false, it shouldn't yield but do things right away."""

    _job = None
    _timer = None

    def execute(self, context):
        """From a script, which expects it to be done afterwards."""
        return finish(self.steps(context, False))

    def invoke(self, context, _event):
        """From a button or menu."""
        global _current
        if bpy.app.background or context.window is None:
            return self.execute(context)  # nothing would ever call modal()
        steps = self.steps(context, True)
        try:
            fraction, text = next(steps)
        except StopIteration as done:
            return done.value  # nothing to wait for
        self._job = _current = _Job(steps, self.bl_label)
        _current.fraction, _current.text = fraction, text
        self._timer = context.window_manager.event_timer_add(_INTERVAL, window=context.window)
        context.window_manager.modal_handler_add(self)
        _redraw(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        job = self._job
        if event.type == "ESC" and event.value == "PRESS" and job.can_cancel:
            job.cancelled = True
        if job.cancelled:
            self.cancel(context)
            self.report({"WARNING"}, f"{self.bl_label} cancelled")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            job.fraction, job.text = next(job.steps)
        except StopIteration as done:
            self.cancel(context)
            return done.value
        except Exception as exc:
            traceback.print_exc()
            self.cancel(context)
            self.report({"ERROR"}, f"{self.bl_label} failed: {exc}")
            return {"CANCELLED"}
        _redraw(context)
        return {"PASS_THROUGH"}

    def cancel(self, context):
        """Also called by Blender itself, when it quits or opens a file."""
        global _current
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._job is not None:
            self._job.steps.close()
            if _current is self._job:
                _current = None
            self._job = None
        _redraw(context)


class SEAMS_TO_FUR_OT_cancel(Operator):
    """Stop, leaving everything as it was before (Esc does the same)"""

    bl_idname = "seams_to_fur.cancel"
    bl_label = "Cancel"

    @classmethod
    def poll(cls, context):
        return busy() and _current.can_cancel

    def execute(self, context):
        _current.cancelled = True
        return {"FINISHED"}


def register():
    bpy.utils.register_class(SEAMS_TO_FUR_OT_cancel)


def unregister():
    global _current
    if _current is not None:
        _current.steps.close()
        _current = None
    bpy.utils.unregister_class(SEAMS_TO_FUR_OT_cancel)
