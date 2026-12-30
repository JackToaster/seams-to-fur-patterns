from . import (
    preferences,
    properties,
)
from .operators import color, cutting, export_dxf, export_svg, flatten, fur, grain, links, preview, seam_curve
from .ui import operators_menu, panels

_modules = (
    properties,
    preferences,
    links,
    cutting,
    seam_curve,
    flatten,
    preview,
    color,
    grain,
    fur,
    export_svg,
    export_dxf,
    panels,
    operators_menu,
)


def register():
    for mod in _modules:
        mod.register()


def unregister():
    for mod in reversed(_modules):
        mod.unregister()
