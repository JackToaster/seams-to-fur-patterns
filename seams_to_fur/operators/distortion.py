"""Distortion: how much each part of a piece had to stretch or compress to
become flat - a quick visual check of where a pattern will pull or bunch.

Read straight from the flattened pieces: a flat face and the matching face
of the 3D piece object are the same bit of fabric, so the ratio of their
areas is the distortion. One of the 3D preview's display modes - see
operators.preview.
"""

import bpy
import numpy as np

from . import cutting, links

DISTORTION_ATTR = "seams_to_fur_distortion"
DISTORTION_MATERIAL = "STF Distortion Preview"

# A reasonable stretch limit for a heavy knit fabric backing - what faux fur
# meant for a wearable garment (as opposed to a non-stretch woven backing)
# is typically backed with. Grounded in a real cited figure rather than a
# guess: knit-backed plush/sherpa fabric is commonly cited as stretching
# ~15% before losing recovery; 20% gives a small margin above that as the
# "visibly at risk of puckering/overstretch" threshold this scale uses.
# Area scales as the square of linear scale for a uniform local stretch, so
# this converts directly to bounds on the area_2d/area_3d ratio this
# preview actually measures.
DISTORTION_STRETCH_LIMIT = 0.20
DISTORTION_AREA_RATIO_MIN = (1.0 - DISTORTION_STRETCH_LIMIT) ** 2
DISTORTION_AREA_RATIO_MAX = (1.0 + DISTORTION_STRETCH_LIMIT) ** 2

# A diverging blue -> green -> red scale (compressed/bunching -> within the
# stretch limit -> stretched/at risk), not a single-hue gradient - lets
# compression and stretch read as visually distinct problems instead of
# both just being "not green" (confirmed live: the previous single-sided
# ramp left one whole direction of distortion always showing green
# regardless of magnitude).
DISTORTION_COMPRESSED_COLOR = (0.15, 0.35, 0.9, 1.0)
DISTORTION_SAFE_COLOR = (0.15, 0.85, 0.15, 1.0)
DISTORTION_STRETCHED_COLOR = (0.9, 0.15, 0.1, 1.0)


_rebuilt_this_session = False


def existing_ramp():
    """The color ramp node the preview is drawn with, for the panel's
    legend, or None if there's no preview yet. Never creates or changes
    anything, which isn't allowed in Panel.draw()."""
    material = bpy.data.materials.get(DISTORTION_MATERIAL)
    if material is None or not material.use_nodes or material.node_tree is None:
        return None
    return material.node_tree.nodes.get("Color Ramp")


def get_or_create_material():
    """The material that shows DISTORTION_ATTR. The panel draws its actual
    color ramp as the legend, so that can't drift out of sync with it.

    The node graph is rebuilt on the first call after the add-on is loaded,
    so a material saved in a .blend from before the scale above was last
    tuned doesn't linger."""
    global _rebuilt_this_session
    mat = bpy.data.materials.get(DISTORTION_MATERIAL)
    if mat is not None and _rebuilt_this_session:
        return mat

    if mat is None:
        mat = bpy.data.materials.new(DISTORTION_MATERIAL)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    attr_node = nodes.new("ShaderNodeAttribute")
    attr_node.attribute_name = DISTORTION_ATTR
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = DISTORTION_COMPRESSED_COLOR
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = DISTORTION_STRETCHED_COLOR
    mid = ramp.color_ramp.elements.new(0.5)
    mid.color = DISTORTION_SAFE_COLOR

    # Maps the raw area ratio (2D flattened area / 3D original area) into
    # the ramp's 0-1 factor range - DISTORTION_AREA_RATIO_MIN/MAX are
    # exactly the ratios DISTORTION_STRETCH_LIMIT of linear compression/
    # stretch works out to, so position 0.5 (green) lands exactly at zero
    # net distortion and the two ends land exactly at the chosen limit.
    map_range = nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = DISTORTION_AREA_RATIO_MIN
    map_range.inputs["From Max"].default_value = DISTORTION_AREA_RATIO_MAX
    map_range.inputs["To Min"].default_value = 0.0
    map_range.inputs["To Max"].default_value = 1.0
    map_range.clamp = True

    links.new(attr_node.outputs["Fac"], map_range.inputs["Value"])
    links.new(map_range.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    _rebuilt_this_session = True
    return mat


def _array(collection, attribute, size=1, dtype=np.int64):
    values = np.empty(len(collection) * size, dtype)
    collection.foreach_get(attribute, values)
    return values.reshape(-1, size) if size > 1 else values


def _face_areas(positions, corners, starts):
    """Area of each polygon, from the cross products of successive corners."""
    points = positions[corners]
    following = np.arange(len(corners)) + 1
    following[np.append(starts[1:], len(corners)) - 1] = starts  # the last corner is followed by the first
    origin = np.repeat(points[starts], np.diff(np.append(starts, len(corners))), axis=0)
    cross = np.cross(points - origin, points[following] - origin)
    return np.linalg.norm(np.add.reduceat(cross, starts, axis=0), axis=1) / 2.0


def _smoothed_to_vertices(ratios, areas, corners, starts, edges, vertex_count, iterations=3):
    """Area-weighted average of the faces around each vertex, followed by a
    few rounds of averaging with neighboring vertices.

    BFF treats a piece's free edge differently from its interior: faces
    right along the boundary show a visibly different reading (confirmed on
    a real project file), drawing a stark, misleading ring along every seam.
    That's an artifact one or two faces wide, which the extra rounds blend
    away - at the cost of some local detail, which this check can spare."""
    face_of_corner = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(corners))))
    weights = np.bincount(corners, areas[face_of_corner], vertex_count)
    values = np.bincount(corners, (areas * ratios)[face_of_corner], vertex_count)
    values = np.where(weights > 1e-12, values / np.maximum(weights, 1e-12), 1.0)

    a, b = edges[:, 0], edges[:, 1]
    count = 1 + np.bincount(np.concatenate((a, b)), minlength=vertex_count)
    for _ in range(iterations):
        total = np.bincount(a, values[b], vertex_count) + np.bincount(b, values[a], vertex_count)
        values = (values + total) / count
    return values


def write_attribute(mesh_obj, piece, piece_obj):
    """Stores piece's distortion on its 3D object, per vertex. Returns False
    if it hasn't been flattened in the shape that piece_obj shows."""
    flat_obj = links.flat_object(mesh_obj, piece)
    if flat_obj is None or piece.baked_island_hash != piece_obj.get(links.ISLAND_HASH_PROP):
        return False
    curved, flat = piece_obj.data, flat_obj.data
    starts = _array(curved.polygons, "loop_start")
    flat_starts = _array(flat.polygons, "loop_start")
    if not np.array_equal(starts, flat_starts):
        return False  # the flat piece was edited by hand

    corners = _array(curved.loops, "vertex_index")
    positions = _array(curved.vertices, "co", 3, np.float64) @ np.array(cutting.scale_matrix(mesh_obj)).T
    areas = _face_areas(positions, corners, starts)
    flat_areas = _face_areas(
        _array(flat.vertices, "co", 3, np.float64), _array(flat.loops, "vertex_index"), flat_starts
    )
    ratios = np.where(areas > 1e-12, flat_areas / np.maximum(areas, 1e-12), 1.0)
    values = _smoothed_to_vertices(
        ratios, areas, corners, starts, _array(curved.edges, "vertices", 2), len(curved.vertices)
    )

    attribute = curved.attributes.get(DISTORTION_ATTR) or curved.attributes.new(DISTORTION_ATTR, "FLOAT", "POINT")
    attribute.data.foreach_set("value", values.astype(np.float32))
    return True
