# Architecture

This is a Blender 5.x extension (`seams_to_fur/`), a plain Python add-on
package with a `blender_manifest.toml`. Nothing here needs a build step
beyond zipping the package (`blender --command extension build`), apart
from the external BFF binary (see "Known rough edges").

## Pipeline overview

```
Seam curve(s) (edited on the source mesh)
        │
        ▼
operators/cutting.py   — cut all seams into a copy of the mesh as one
                          network and flood-fill it into islands (pattern
                          pieces); cached until something it depends on
                          changes
        │
        ├──────────────► operators/preview.py — the 3D preview: one object
        │                per island, colored by piece, distortion or fur
        ▼
operators/pieces.py    — match the islands to the existing piece list, so
                          each piece keeps its settings
        │
        ▼
backends/bff.py        — one BFF subprocess call per island: write a temp
                          OBJ, run bff-command-line, parse the flattened
                          OBJ back
        │
        ▼
geometry/layout.py      — non-overlapping shelf placement for freshly-baked
                          pieces (not a real nesting optimizer)
        │
        ▼
One flat mesh Object per piece, in scene units (mm only at export), in a per-source-mesh
Collection — this is the thing everything else (color, grain, fur, export)
attaches itself to via the piece's stable uuid.
```

Flattening is an explicit operator, never live, and runs in three stages
(`operators/flatten.py`):

1. **`_flatten_prepare`** (main thread) - gets the cut (made beforehand, see
   below), syncs the piece list to it, and takes the vertex/face lists of each
   outdated piece.
2. **`_flatten_run_one`** (one call per piece, no bpy/bmesh access) - the BFF
   subprocess, then a uniform rescale so the flat area equals the 3D area,
   boundary-loop ordering, and matching BFF's output vertices back to their
   original 3D positions.
3. **`_flatten_finish`** (main thread) - layout, flat objects, cut lines, and
   recording which shape each piece was flattened from. Anything can happen
   while stage 2 runs in the background, so it looks the mesh up again (undo
   replaces every object).

**Spaces.** Cutting happens in "sized" space: the mesh's local space with the
object's scale applied, so every length, area and thickness there is real.
Everything stored on a piece (`sample_point`, grain, seam partners,
`seams_to_fur_orig_co`) and the 3D preview objects are in plain local space;
`Cut.to_local` converts. A flat piece's vertices are centered on its own
origin, so its position is entirely in the object's transform and survives a
re-bake.

**In the background.** The operators that can take long (`flatten_all`,
`flatten_piece`, `reset_placement`, `show_preview`) are generators
(`operators/jobs.py`). Clicked in the UI, a modal timer resumes them a few
times a second; meanwhile the panel is disabled except for progress and
Cancel, and the add-on's other operators refuse to run. Called from a script
(`bpy.ops...`, which executes rather than invokes) they run to the end before
returning. What they wait for:

- The cut, nearly all of the time, runs in a second Blender process
  (`cut_worker.py`). It is pure Python, so a thread would fight the UI over
  the interpreter lock, and a process can be killed. `_job_for` puts
  everything it needs in plain data, and `geometry/cut_job.py` does the work,
  the same code as when it's done in place. If the mesh changed meanwhile, it
  is cut again.
- BFF, on a thread pool (up to 8 workers).
- Regrowing the fur, if that preview is on screen, has to be on the main
  thread, so it's done a few pieces at a time. By then the pieces are
  flattened, so it can't be cancelled.

Cancelling closes the generator, whose `finally` blocks stop what it started.

Only pieces whose shape changed since they were last flattened are sent to
BFF. A 33-piece head takes about 15 seconds from scratch.

**One cut, shared.** `cutting.get_cut` is the only place the mesh is cut. The
result is kept for the session, keyed by a signature: a hash of the evaluated
mesh and seams, the scale, the thickness and the mirror plane. So flattening
and every preview use the same islands, and the second one to ask gets them
for free. Getting a cut has no side effects. In particular it doesn't touch
the piece list; only flattening does that (and the first preview, when there
is no list yet), because a piece that disappears takes its settings with it.

## Data model

`SeamsToFurPieceSettings` (`properties.py`), one entry per piece in
`Object.seams_to_fur_pieces`, is the single source of truth every other
system reads from:

| Field | Purpose |
|---|---|
| `uuid` | Stable identity across re-bakes (see below) - everything else keys off this, not `piece_id` or list index. |
| `piece_id` | The island id from the *current* cut - the index into `Cut.islands`; not stable across cuts. |
| `name`, `offset_mm` | User-facing name and seam-allowance offset. |
| `island_hash`, `baked_island_hash` | Fingerprints of its shape as of the last sync, and of the shape it was flattened from (empty if that failed). |
| `flatten_dirty` | Read-only and computed: whether those two differ (see below). |
| `error_message` | Why the last flatten of this piece failed, shown in the panel; empty on success. |
| `flat_object`, `cut_line` | Pointers to the generated flat piece and its offset cut-line curve. Read them through `links.flat_object`/`links.cut_line`. |
| `flattened_object`, `cut_line_object` | The names of those two objects, read-only, for scripts. |
| `color` | Per-piece color, RGBA. |
| `grain_direction`, `grain_anchor`, `has_grain_direction` | Local-space (on the *curved* source mesh) tangent direction + the surface point it was set from. |
| `fur_length` | Per-piece fur/hair length. |
| `edit_color`, `edit_offset_mm`, `edit_fur_length_mm`, `edit_grain_direction` | What the panel shows. They read this piece's value, but setting one applies to the whole selection (see `selection.py`). |
| `area` | Of the curved piece; helps find its mirror image. |
| `sample_point` | A stable 3D reference point for this island, used only for identity-matching across re-bakes. |
| `seam_partners` | Which *other* pieces this one shares a sewn boundary with, and the actual 3D points along each shared run - see "Notches" below. |

A few settings live on the source object itself rather than per piece:
`seams_to_fur_thickness_mm` (shells the surface outward along its normals by
the full amount before cutting), `seams_to_fur_placement_mode` (grid, or each
piece at its original 3D position), `seams_to_fur_auto_color`,
`seams_to_fur_mirror_selection`, `seams_to_fur_preview_mode`, the active
piece index, and `seams_to_fur_cut_signature` (of the cut the piece list was
last synced to).

**Links.** `operators/links.py` owns how things find each other: objects by
pointer (seam curve, generated object or per-mesh collection → source mesh),
pieces by UUID. Never look anything up by name - names are only labels. A
pointer keeps a deleted object alive in `bpy.data`, so the lookups also check
that it is still in a scene. Files from before this stored names;
`links.migrate` converts them on load. A duplicated mesh starts out sharing
its original's UUIDs, and gets its own the next time it is flattened or
previewed (`ensure_own_identity`). Generated objects of pieces that no longer
exist are deleted when the piece list is synced (`remove_orphans`).

**Piece identity across re-bakes.** Island face indices are *not* stable
(a generative modifier like Subdivision Surface changes them), so identity
is tracked by nearest-3D-centroid matching against each piece's previous
`sample_point` (`operators/pieces.py::match_islands`), carrying the
UUID (and therefore color/grain/fur_length/offset) forward. This is a
greedy nearest-match, not a globally optimal assignment - good enough for
incremental seam edits, not guaranteed correct after a drastic reshape.

**Outdated pieces.** Whether a pattern is out of date is never stored, only
worked out, so there is no flag for each operator to remember to set. The
mesh or its seams changed if the current signature isn't
`seams_to_fur_cut_signature`; a piece needs flattening if its two hashes
differ or it has no flat object. Export refuses if either is the case
(`pieces.outdated`), and the panel shows it. `cutting.signature_for_drawing`
caches the signature between depsgraph updates, because hashing a dense mesh
on every redraw would be too slow. All this relies on the cutter being
deterministic: identical input must give identical geometry, so never iterate
a Python `set` of BMesh elements where order can affect the result.

## Module map

- **`geometry/`** - pure(ish) mesh algorithms, kept as bpy-light as
  practical so the non-Blender-specific parts (`boundary.py`, `layout.py`,
  `polygon_offset.py`, `simplify.py`, `text_fit.py`, `block_arrow.py`,
  `export_layout.py`) are plain-`pytest`-testable (`tests/unit/`).
  - `seam_network.py` - turns all of a mesh's seams into one network of
    paths. Seams can cross, meet or continue each other whether they are one
    object or several: a loose end close to another seam is joined to it
    (`SEAM_JOIN_FRACTION`), since "close" would otherwise leave two pieces
    connected through the gap.
  - `mesh_cut.py` - cuts one path into the mesh by walking face to face along
    it, inserting real vertices where it crosses an edge. The cut is marked
    in an edge layer (`SEAM_LAYER`), not a list of edges, because only a
    layer value is inherited by both halves when a later seam splits an edge.
  - `cut_job.py` - all of the above from plain data to plain data, so another
    process can do it.
    It also finds what could leave pieces connected although a seam runs
    between them (`Cut.warnings`): mirrored halves with open edges side by
    side along the center, and steps of a seam that nothing connects.
  - `islands.py` - flood-fill into islands →
    piece-to-piece adjacency (`find_seam_partners`). Islands too small to be
    intentional are folded into a neighbor, and vertices along a dart are
    duplicated so it can open.
  - `holes.py` - decides whether an island can be flattened, and covers its
    holes with a triangulated patch so that it's a disk; `flatten.py` drops the
    patch again. BFF can fill holes itself, but only with a fan around the
    center, which warps everything around a hole that isn't roundish. Darts
    that run off a hole are closed first.
  - `flat_map.py` - `FlatMap`, from a point or direction on the curved model
    to the same one on a flattened piece: a BVH over the flat mesh with each
    vertex at its *pre-flatten* position. Used by grain arrows, fur, notches
    and export.
  - `curve_display.py` - the always-visible tube mesh that traces a seam
    curve on the surface (a separate display object, not the curve's own
    render - matters if you're chasing a rendering artifact near a seam,
    see `operators/preview.py`, which hides it along with the base mesh
    while the 3D preview is shown).
  - `layout.py` - shelf placement for new pieces.
  - `polygon_offset.py` - hand-rolled 2D polygon grow/shrink (offset each
    edge, then re-intersect) - deliberately *not* a Clipper2/pyclipr
    binding, to stay a small dependency-free, cross-platform-trivial
    pure-Python module. Corners sharper than 60 degrees are beveled instead
    of mitered to a spike, and small self-intersecting loops (typically at
    a dart tip) are cut out. Raises `OffsetError` when the result is still
    unusable, e.g. a large shrink on an aggressively concave boundary.
  - `simplify.py` - Ramer-Douglas-Peucker cleanup of the exported boundary
    (0.75 mm tolerance), so mesh-topology noise isn't amplified by the
    seam-allowance offset.
  - `block_arrow.py`, `text_fit.py` - fit the grain arrow into a piece's
    largest open run of space, and size/format its label text.
  - `export_layout.py` - the export's own mm-space layout: packed sheets per
    fur type (color + length), or loose rows with packing off. Unrelated to
    `layout.py`'s viewport placement, which exports ignore.
  - `packing.py` - the packer behind those sheets. Works on the real outlines:
    each is rasterized (rounding outward), an FFT correlation finds every
    free position at once, and pieces are placed greedily. Several orders and
    directions are tried on a coarse grid, the best redone on a fine one and
    slid together to the exact spacing. Deterministic.
  - `obj_io.py` - minimal OBJ read/write for the BFF subprocess round trip.

- **`backends/bff.py`** - subprocess wrapper around the locally built
  `bff-command-line` binary, with a 30-second timeout per piece.

- **`operators/`** - the actual Blender operators, plus a few modules that
  are really "shared logic with a thin operator wrapper":
  - `seam_curve.py` - seam curve creation/editing/display refresh. A
    `depsgraph_update_post` handler notices edited skeletons but only queues
    them; a `bpy.app.timers` callback rebuilds the tube, because reading
    evaluated geometry inside the handler triggers a cascade of updates.
  - `links.py` - pointers and UUIDs between all of the above; see "Links".
  - `collections.py` - every generated collection lives under one shared
    "Seams to Fur Patterns" collection.
  - `cutting.py`, `pieces.py` - see "One cut, shared", "Piece identity" and
    "Outdated pieces" above.
  - `flatten.py` - the flatten operators.
  - `jobs.py` - running long operators in the background; see above.
  - `selection.py` - which pieces an edit applies to: those selected in the
    viewport (the list's checkboxes are the same selection), or else the
    active one, plus their mirror images with Mirror Selection on. A mirror
    image is the piece closest to the reflected position and size.
  - `target.py` - resolves "the source mesh the active object belongs to"
    - clicking a flattened piece, a 3D preview object, or the base
      mesh itself should all control the same N-panel, so every operator
      polls/executes against `target.resolve_mesh_obj(context)`, not
      `context.active_object` directly.
  - `preview.py` - the 3D preview: one object per piece, at its original
    curved position, shown instead of the base mesh and seam tubes. Color,
    distortion and fur are modes of the same objects: `show_preview` updates
    only the objects whose island changed, then sets the materials. Parts
    that aren't in the piece list yet are shown in gray, and pieces that
    can't be flattened in magenta: bad topology is known when the object is
    built (`PROBLEM_PROP`), other failures from the piece's `error_message`.
  - `distortion.py` - the distortion mode. Compares the area of each flat
    face with the matching face of the 3D object, so it needs flattened
    pieces but never runs BFF itself. Values are smoothed to vertices (raw
    per-face ratios have a real artifact right at each piece's own seam
    edge) and mapped onto a ±20%-linear-stretch scale via a `ColorRamp` that
    the N-panel legend reads directly off the material, so the two can't
    drift apart.
  - `color.py` - per-piece materials and swatches.
  - `grain.py` - the click-drag grain-direction tool and its arrow meshes (a real cylinder+cone, not a beveled
    curve - see `_place_arrow` for why).
  - `fur.py` - the hair particle systems of the fur mode. They live on the
    3D piece objects, not the source mesh: that may have no usable UV map, a
    Mirror-modifier piece has no real geometry there at all, and hair
    "tangent" direction reads from UV layer index 0 specifically, which a
    fresh piece object always starts at.
  - `export_common.py` - `gather_piece_export_data`, the one place that
    turns baked pieces + the data above into plain mm-space dicts
    (boundary, cut line, grain arrow, notch points, seam-partner labels,
    nearest fabric swatch name) - both exporters consume this, so SVG and
    DXF can never disagree about what a piece's data actually is. It reads
    the last-baked flat objects and never re-flattens. A piece with a grain
    direction is rotated so the nap points straight down the sheet (packing
    may then lean it by up to `seams_to_fur_pack_rotation`); the
    export's default seam allowance applies only to pieces whose own
    `offset_mm` is 0. Cut lines are always computed here, never read from
    the viewport's cut-line object. Pieces under 100 mm² are dropped as
    slivers; that, and any allowance that can't be applied, is reported.
    `pieces_for_export` is the operators' shared entry point and does the
    outdated-piece check.
  - `export_svg.py` / `export_dxf.py` - thin operators around
    `export/svg.py` / `export/dxf.py`.

- **`export/`** - bpy-free document builders (plain piece dicts in,
  document text out - directly `pytest`-testable):
  - `svg.py` - laid out for LightBurn, which assigns cut layers by exact
    stroke color and ignores SVG layers: black for cut lines and notch
    slits, blue for sew lines, red for the grain arrow and text, gray for
    sheet frames (or fur-type boxes). Each piece is one `<g>`, so it drags as
    a unit, and each packed sheet is a `<g>` of its frame and pieces that is
    exactly the sheet's size (its label is outside the group). A piece with no seam allowance has its outline drawn as the cut
    line.
  - `stroke_font.py` - single-stroke vector lettering for the SVG, since
    LightBurn doesn't import SVG text faithfully. Seam-partner numbers are
    kept upright and underlined, so 6 and 9 can't be confused.
  - `notch.py` - turns a notch point into a slit from the sew line out to
    the cut line (or 3 mm outward if there is none).
  - `dxf.py` - a minimal hand-written ASCII DXF R12 writer (no `ezdxf`
    dependency, same reasoning as `polygon_offset.py`) with
    `SEWLINE`/`CUTLINE`/`GRAINLINE`/`NOTCHES`/`LABELS`/`SHEETS` layers, following
    the AAMA/ASTM garment-industry convention of organizing layers by
    *purpose*, not per piece. Text is real `TEXT` entities. Seam-partner
    labels and group boxes are SVG-only.

  Both show each piece as seen from the outside (fur side) of the model.

- **`fur_colors.py`** - the 66-entry faux-fur color palette (sourced from
  a real fabric vendor's physical swatch card - see the module docstring)
  plus `nearest_swatch_name`, used both by the color-picker panel and the
  export's fabric annotation.

- **`ui/panels.py`** - the N-panel. Piece selection syncs both ways
  (clicking a piece's object in the viewport updates the Pieces list, via
  an `bpy.msgbus` subscription on the active object - `Panel.draw()` alone
  is *not* a reliable trigger for reacting to a selection change, a real
  dead end hit during development). `draw()` must stay read-only apart from
  that sync's fallback; creating or changing materials there raises.
  `ui/operators_menu.py` adds the main operators to the viewport's Object
  menu.

- **`properties.py`**, **`preferences.py`** - the data model above, and a
  preferences page that only reports whether the BFF binary was found.
  Property update callbacks import the operator modules lazily, to
  refresh a visible fur preview without a circular import.

## Notches (piece-to-piece alignment marks)

`geometry/islands.py::find_seam_partners` walks the edges of the cut and groups the ones whose two adjacent faces
belong to *different* islands into contiguous runs per piece-pair - i.e.
exactly the boundaries that get sewn together, as opposed to a piece's own
free edge or an internal dart seam. Stored as literal 3D points (not
boundary-loop indices) on each piece's `seam_partners`, because
`split_island_for_flatten` duplicates vertices along internal wedge
boundaries, so a raw index doesn't survive into either piece's own
flattened output - matching by position against each piece's own
`FlatMap` (the same 3D↔2D mapping grain direction uses) is what actually works.

At export time (`export_common.py`), a shared run shorter than 3cm is
skipped entirely; otherwise a notch is placed 1cm inset from each end
(not on the corner itself) plus a midpoint notch if the run is at least
15cm. Each point is then snapped onto the piece's real boundary. The same
runs also give the SVG its seam-partner labels ("this edge sews to piece
N").

## Tests

`tests/unit/` is plain `pytest` over the bpy-free modules. `tests/headless/`
runs inside `blender --background` against the *installed* extension, so
rebuild and reinstall before running it. Nothing automated covers the modal
paths (drawing seams, dragging grain, a background `flatten_all`) end to end;
tests drive the cutting process and the flatten stages directly.
`test_regressions.py` covers the bugs from the 2026-12-27 review.

## Known rough edges / deliberately deferred

- **A seam that joins a piece to itself** (a tube with one lengthwise seam)
  flattens, but gets no notches or seam-partner labels: `find_seam_partners`
  only looks at edges between different pieces.
- **Seams disabled in viewports** - Blender doesn't evaluate modifiers on an
  object (or in a collection) that's disabled in viewports, so a mirrored
  seam would silently cut only one side. Flattening refuses instead. The eye
  icon is fine.
- **Mirror support** - mirror snapping and grain mirroring use the first
  enabled axis of the first Mirror modifier only.
- **Units** - export supports metric or unitless scenes and refuses imperial
  ones, rather than risk a wrong-scale pattern.
- **Packing** - greedy, so good but not optimal, and it blocks Blender while
  it runs (seconds for a few dozen pieces of one fur type). It only applies to
  exports; `geometry/layout.py`'s viewport placement just avoids overlap.
- **Per-edge seam allowance** - `SeamsToFurEdgeAllowance` exists as a
  reserved, currently-unused PropertyGroup; only the simpler uniform
  per-piece `offset_mm` is wired up.
- **BFF binary** - built locally and git-ignored, dynamically linked
  against system SuiteSparse, so it isn't redistributable. The manifest
  lists four platforms and a network permission, but nothing fetches a
  binary yet; fetch-on-first-use and cross-platform CI builds are future
  work (see `backends/bff.py`).
