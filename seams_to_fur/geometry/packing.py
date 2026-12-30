"""Packs outlines into as few equal rectangles ("sheets") as it can, by
their real shape rather than their bounding box.

Each sheet is a grid of cells. A piece's footprint is every cell its outline
touches or covers, and a sheet's occupied cells are those footprints grown by
the spacing. A piece can go wherever its footprint hits no occupied cell, and
an FFT correlation answers that for every position on the sheet at once.
Rounding is always outward, so that alone leaves pieces a few mm further apart
than the spacing. On the fine grid each piece is then slid left and down, by
exact distance, until it really is the spacing away from something.

Pieces are placed one at a time, each at the best free spot over all its
allowed angles. The result depends on the order and on what "best" means, so
several combinations are tried on a coarse grid and the best few are redone on
a fine one. There is no randomness: the same pieces always pack the same way.

bpy-free, and has no idea what a pattern piece is - see
export_layout.pack_export_layout for that side.
"""

import math
from dataclasses import dataclass, field

import numpy as np

# Largest cell size (mm), and the most cells a sheet may have (a huge sheet
# gets bigger cells instead of taking forever).
COARSE_CELL_MM = 3.0
FINE_CELL_MM = 1.0
COARSE_MAX_CELLS = 120_000
FINE_MAX_CELLS = 700_000
# Kept piece spectra per grid, in bytes; more than this and they're recomputed.
_SPECTRUM_CACHE_BYTES = 300_000_000

# How much x and y count when choosing between free spots: fill from the
# left, from the bottom, or from the corner.
_DIRECTIONS = ((1.0, 0.05), (0.05, 1.0), (1.0, 0.4))
_REFINED_TRIALS = 2  # with, and as many without, the reluctant angles
_SLIDE_ROUNDS = 4
_SLIDE_STEPS = 40
_SLIDE_PRECISION_MM = 0.02


@dataclass
class Shape:
    """polygons: closed outlines; their union is what's kept clear of other
    shapes. lines: extra (start, end) segments to keep clear. angles:
    allowed rotations in radians, preferred first. reluctance: for each
    angle, how much closer (mm) it has to get the shape to be worth using."""

    polygons: list
    lines: list = field(default_factory=list)
    angles: tuple = (0.0,)
    reluctance: tuple = None


@dataclass
class Placement:
    """Rotate the shape by angle about (0, 0), then move it by (dx, dy), to
    get its position on sheet number `sheet`, whose lower left corner is
    (0, 0). sheet is None if the shape is larger than a sheet; it's then
    placed against (0, 0) at its first angle."""

    sheet: int
    angle: float
    dx: float
    dy: float


def _rotated(points, angle):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if angle == 0.0:
        return points
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def _touched_cells(starts, ends, shape):
    """Every cell the segments pass through, in cell units. Exact, not
    sampled: each segment is clipped to each row of cells it crosses."""
    ny, nx = shape
    low = np.where((starts[:, 1] <= ends[:, 1])[:, None], starts, ends)
    high = np.where((starts[:, 1] <= ends[:, 1])[:, None], ends, starts)
    first = np.floor(low[:, 1]).astype(int)
    count = np.floor(high[:, 1]).astype(int) - first + 1
    segment = np.repeat(np.arange(len(low)), count)
    row = np.arange(len(segment)) - np.repeat(np.cumsum(count) - count, count) + first[segment]
    x0, y0 = low[segment].T
    x1, y1 = high[segment].T
    rise = y1 - y0
    flat = rise < 1e-12
    safe = np.where(flat, 1.0, rise)
    enter = np.where(flat, 0.0, np.clip((row - y0) / safe, 0.0, 1.0))
    leave = np.where(flat, 1.0, np.clip((row + 1 - y0) / safe, 0.0, 1.0))
    xa, xb = x0 + (x1 - x0) * enter, x0 + (x1 - x0) * leave
    left = np.clip(np.floor(np.minimum(xa, xb) - 1e-9).astype(int), 0, nx - 1)
    right = np.clip(np.floor(np.maximum(xa, xb) + 1e-9).astype(int), 0, nx - 1)
    row = np.clip(row, 0, ny - 1)
    change = np.zeros((ny, nx + 1), dtype=int)
    np.add.at(change, (row, left), 1)
    np.add.at(change, (row, right + 1), -1)
    return np.cumsum(change, axis=1)[:, :nx] > 0


def _covered_centers(points, shape):
    """Cells whose center is inside the closed polygon (even-odd)."""
    ny, nx = shape
    a, b = points, np.roll(points, -1, axis=0)
    low = np.where((a[:, 1] <= b[:, 1])[:, None], a, b)
    high = np.where((a[:, 1] <= b[:, 1])[:, None], b, a)
    first = np.ceil(low[:, 1] - 0.5).astype(int)
    count = np.maximum(np.ceil(high[:, 1] - 0.5).astype(int) - first, 0)
    edge = np.repeat(np.arange(len(low)), count)
    row = np.arange(len(edge)) - np.repeat(np.cumsum(count) - count, count) + first[edge]
    x0, y0 = low[edge].T
    x1, y1 = high[edge].T
    x = x0 + (x1 - x0) * (row + 0.5 - y0) / (y1 - y0)
    flips = np.zeros((ny, nx + 1), dtype=int)
    np.add.at(flips, (np.clip(row, 0, ny - 1), np.clip(np.ceil(x - 0.5).astype(int), 0, nx)), 1)
    return np.cumsum(flips, axis=1)[:, :nx] % 2 == 1


def _rasterize(polygons, starts, ends, shape):
    """Cells touched or covered; everything in cell units."""
    cells = _touched_cells(starts, ends, shape)
    for points in polygons:
        cells |= _covered_centers(points, shape)
    return cells


def _nearest(starts, ends, points):
    """Smallest distance from any of the points to any of the segments."""
    edge = ends - starts
    length2 = np.maximum((edge**2).sum(axis=1), 1e-18)
    offset = points[:, None] - starts[None]
    along = np.clip((offset * edge[None]).sum(axis=2) / length2, 0.0, 1.0)
    return math.sqrt((((offset - along[..., None] * edge[None]) ** 2).sum(axis=2)).min())


def _distance(a, b):
    """Between two sets of segments that don't cross, as (starts, ends)."""
    return min(_nearest(*a, np.vstack(b)), _nearest(*b, np.vstack(a)))


class _Footprint:
    """One shape at one angle, on one grid."""

    def __init__(self, shape, angle, grid):
        polygons = [_rotated(p, angle) for p in shape.polygons]
        lines = _rotated(shape.lines, angle) if shape.lines else np.empty((0, 2))
        everything = np.vstack(polygons + [lines])
        self.angle = angle
        self.origin = everything.min(axis=0)
        size = everything.max(axis=0) - self.origin
        cell = np.array([grid.cell_x, grid.cell_y])
        nx, ny = np.maximum(np.ceil(size / cell - 1e-4).astype(int), 1)
        self.fits = nx <= grid.nx and ny <= grid.ny
        if not self.fits:
            return
        # In mm, from the lower left corner of the bounding box.
        self.polygons = [p - self.origin for p in polygons]
        self.starts = np.vstack(self.polygons + [lines[0::2] - self.origin])
        self.ends = np.vstack([np.roll(p, -1, axis=0) for p in self.polygons] + [lines[1::2] - self.origin])
        self.size = size
        self.cells = _rasterize([p / cell for p in self.polygons], self.starts / cell, self.ends / cell, (ny, nx))
        rows, columns = np.nonzero(self.cells)
        self.center = ((columns.mean() + 0.5) * grid.cell_x, (rows.mean() + 0.5) * grid.cell_y)


class _Grid:
    def __init__(self, shapes, width, height, spacing, cell, max_cells):
        cell = max(cell, math.sqrt(width * height / max_cells))
        # Whole cells exactly fill the sheet, so a piece of exactly the
        # sheet's size still fits.
        self.nx, self.ny = max(1, math.ceil(width / cell)), max(1, math.ceil(height / cell))
        self.cell_x, self.cell_y = width / self.nx, height / self.ny
        self.shapes = shapes
        self.spacing = spacing
        self._footprints = {}
        self._spectra = {}
        reach_x = math.ceil(spacing / self.cell_x) + 1
        reach_y = math.ceil(spacing / self.cell_y) + 1
        # Offsets between cells that have points closer than the spacing.
        self._near = [
            (i, j)
            for j in range(-reach_y, reach_y + 1)
            for i in range(-reach_x, reach_x + 1)
            if math.hypot(max(abs(i) - 1, 0) * self.cell_x, max(abs(j) - 1, 0) * self.cell_y) < spacing - 1e-9
        ] or [(0, 0)]

    def footprint(self, index, angle):
        key = (index, angle)
        if key not in self._footprints:
            self._footprints[key] = _Footprint(self.shapes[index], angle, self)
        return self._footprints[key]

    def spectrum(self, index, angle):
        key = (index, angle)
        found = self._spectra.get(key)
        if found is None:
            cells = self.footprint(index, angle).cells
            found = np.conj(np.fft.rfft2(cells.astype(float), s=(self.ny, self.nx)))
            if (len(self._spectra) + 1) * found.nbytes < _SPECTRUM_CACHE_BYTES:
                self._spectra[key] = found
        return found


class _Sheet:
    def __init__(self, grid):
        self.grid = grid
        self.occupied = np.zeros((grid.ny, grid.nx), dtype=bool)
        self.used = np.zeros((grid.ny, grid.nx), dtype=bool)
        self._spectrum = None
        self._placed = []  # (starts, ends) of each piece, in mm

    def best_spot(self, index, angles, direction):
        """(score, angle, column, row) of the best free spot, or None."""
        grid = self.grid
        best = None
        room = self.occupied.size - np.count_nonzero(self.occupied)
        shape = grid.shapes[index]
        reluctance = dict(zip(shape.angles, shape.reluctance or [0.0] * len(shape.angles)))
        for angle in angles:
            footprint = grid.footprint(index, angle)
            if not footprint.fits or np.count_nonzero(footprint.cells) > room:
                continue
            ny, nx = footprint.cells.shape
            rows, columns = grid.ny - ny + 1, grid.nx - nx + 1
            if self._spectrum is None:
                self._spectrum = np.fft.rfft2(self.occupied.astype(float))
            # Wrap-around only affects positions hanging off the sheet, and
            # those are sliced away.
            hits = np.fft.irfft2(self._spectrum * grid.spectrum(index, angle), s=(grid.ny, grid.nx))
            free = hits[:rows, :columns] < 0.5
            if not free.any():
                continue
            wx, wy = direction
            score = (
                wx * (np.arange(columns) * grid.cell_x + footprint.center[0])[None, :]
                + wy * (np.arange(rows) * grid.cell_y + footprint.center[1])[:, None]
            )
            score = np.where(free, score, np.inf)
            row, column = np.unravel_index(np.argmin(score), score.shape)
            value = score[row, column] + reluctance[angle]
            if best is None or value < best[0] - 1e-6:
                best = (value, angle, int(column), int(row))
        return best

    def _slide(self, footprint, position):
        """Moves a piece left and down as far as it goes without coming
        closer than the spacing to another. Each step is no longer than the
        room left, so it can't jump over anything."""
        spacing = self.grid.spacing
        boxes = [(np.minimum(a, b).min(axis=0), np.maximum(a, b).max(axis=0)) for a, b in self._placed]
        for _round in range(_SLIDE_ROUNDS):
            before = position.copy()
            for axis in (0, 1):
                for _step in range(_SLIDE_STEPS):
                    step = position[axis]
                    low, high = position, position + footprint.size
                    here = (footprint.starts + position, footprint.ends + position)
                    for other, (other_low, other_high) in zip(self._placed, boxes):
                        apart = np.maximum(np.maximum(other_low - high, low - other_high), 0.0)
                        if math.hypot(*apart) - spacing < step:
                            step = min(step, _distance(here, other) - spacing)
                    if step < _SLIDE_PRECISION_MM:
                        break
                    position[axis] -= step
            if np.abs(position - before).max() < _SLIDE_PRECISION_MM:
                break
        return position

    def add(self, index, angle, column, row, settle):
        """Returns the (x, y) the piece's lower left corner ended up at."""
        grid = self.grid
        cell = np.array([grid.cell_x, grid.cell_y])
        footprint = grid.footprint(index, angle)
        cells = footprint.cells
        position = np.array([column, row]) * cell
        if settle:
            position = self._slide(footprint, position)
            self._placed.append((footprint.starts + position, footprint.ends + position))
            column, row = np.floor(position / cell).astype(int)
            offset = position - (column, row) * cell
            shape = (min(cells.shape[0] + 1, grid.ny - row), min(cells.shape[1] + 1, grid.nx - column))
            cells = _rasterize(
                [(p + offset) / cell for p in footprint.polygons],
                (footprint.starts + offset) / cell,
                (footprint.ends + offset) / cell,
                shape,
            )
        ny, nx = cells.shape
        self.used[row : row + ny, column : column + nx] |= cells
        for i, j in self.grid._near:
            y0, x0 = row + j, column + i
            cut_y, cut_x = max(0, -y0), max(0, -x0)
            target = self.occupied[y0 + cut_y : y0 + ny, x0 + cut_x : x0 + nx]
            target |= cells[cut_y : cut_y + target.shape[0], cut_x : cut_x + target.shape[1]]
        self._spectrum = None
        return position

    def used_fraction(self):
        """How much of the sheet is taken up to the last piece, measured the
        better way round: the rest is one clean offcut."""
        rows, columns = np.nonzero(self.used)
        return min((columns.max() + 1) / self.grid.nx, (rows.max() + 1) / self.grid.ny)


def _place_in_order(grid, order, direction, angles_of, hints=None):
    """[(index, sheet number, angle, position)] and the sheets. hints: index
    -> (sheet number, angle) from an earlier run, tried first; given for the
    final run, which also slides pieces together."""
    sheets, placed = [], []
    for index in order:
        angles = angles_of[index]
        spot = number = None
        if hints:
            number, angle = hints[index]
            while len(sheets) <= number:
                sheets.append(_Sheet(grid))
            # An earlier sheet may have room now.
            for number, sheet in enumerate(sheets[: number + 1]):
                spot = sheet.best_spot(index, (angle,), direction)
                if spot is not None:
                    break
        if spot is None:
            for number, sheet in enumerate(sheets):
                spot = sheet.best_spot(index, angles, direction)
                if spot is not None:
                    break
            else:
                sheets.append(_Sheet(grid))
                number = len(sheets) - 1
                spot = sheets[number].best_spot(index, angles, direction)
        _score, angle, column, row = spot
        position = sheets[number].add(index, angle, column, row, settle=hints is not None)
        placed.append((index, number, angle, position))
    # Everything meant for a sheet may have fit on earlier ones.
    kept = [n for n, sheet in enumerate(sheets) if sheet.used.any()]
    placed = [(index, kept.index(number), angle, position) for index, number, angle, position in placed]
    return placed, [sheets[n] for n in kept]


def _cost(sheets):
    return len(sheets), sheets[-1].used_fraction()


def _bounds(shape, angle):
    points = np.vstack([_rotated(p, angle) for p in shape.polygons] + [_rotated(shape.lines, angle)])
    return points.min(axis=0), points.max(axis=0)


def pack(shapes, width, height, spacing):
    """One Placement per shape, in the same order, on sheets of width x
    height with at least `spacing` between shapes (nothing extra at the sheet
    edges). All in the same unit, assumed to be mm for the grid's sake."""
    placements = [None] * len(shapes)
    sizes, fine = {}, _Grid(shapes, width, height, spacing, FINE_CELL_MM, FINE_MAX_CELLS)
    for index, shape in enumerate(shapes):
        low, high = _bounds(shape, shape.angles[0])
        if any(np.all((high - low) <= (width + 1e-6, height + 1e-6)) for low, high in
               (_bounds(shape, angle) for angle in shape.angles)):
            sizes[index] = high - low
        else:
            placements[index] = Placement(None, shape.angles[0], -low[0], -low[1])
    if not sizes:
        return placements

    coarse = _Grid(shapes, width, height, spacing, COARSE_CELL_MM, COARSE_MAX_CELLS)
    area = {}
    for i in sizes:
        fitting = [f for f in (coarse.footprint(i, a) for a in shapes[i].angles) if f.fits]
        area[i] = np.count_nonzero(fitting[0].cells)
    orders = []
    for key in (
        lambda i: -area[i],
        lambda i: -max(sizes[i]),
        lambda i: -sizes[i][0],
        lambda i: -sizes[i][1],
    ):
        order = sorted(sizes, key=lambda i: (round(float(key(i)), 3), i))
        if order not in orders:
            orders.append(order)

    # Placing one piece at a time, more freedom isn't always better in the
    # end, so also try without the angles that shapes are reluctant to use
    # (unless a shape doesn't fit any other way).
    every_angle = {i: shapes[i].angles for i in sizes}
    willing = {
        i: tuple(
            angle
            for angle, cost in zip(shapes[i].angles, shapes[i].reluctance or [0.0] * len(shapes[i].angles))
            if cost == 0.0 and coarse.footprint(i, angle).fits
        )
        or shapes[i].angles
        for i in sizes
    }
    trials = []
    for angles_of in (every_angle, willing) if willing != every_angle else (every_angle,):
        found = []
        for order in orders:
            for direction in _DIRECTIONS:
                placed, sheets = _place_in_order(coarse, order, direction, angles_of)
                found.append((_cost(sheets), placed, order, direction, angles_of))
        trials += sorted(found, key=lambda trial: trial[0])[:_REFINED_TRIALS]
    trials.sort(key=lambda trial: trial[0])

    # Redo the best few on the fine grid, each piece starting from the sheet
    # and angle it already had. A coarse result has needlessly wide gaps, so
    # it's only used if every fine one somehow takes more sheets.
    best = (trials[0][0], trials[0][1], coarse)
    for _trial_cost, placed, order, direction, angles_of in trials:
        hints = {index: (number, angle) for index, number, angle, _position in placed}
        placed, sheets = _place_in_order(fine, order, direction, angles_of, hints)
        cost = _cost(sheets)
        if cost < best[0] or (best[2] is coarse and cost[0] <= best[0][0]):
            best = (cost, placed, fine)

    _best_cost, placed, grid = best
    for index, number, angle, position in placed:
        dx, dy = position - grid.footprint(index, angle).origin
        placements[index] = Placement(number, angle, float(dx), float(dy))
    return placements
