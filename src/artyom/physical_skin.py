"""
Skins with arbitrary (physical) scale layouts: any set of scale centres, sizes, heights, tilts and any region.

The authors' 3D example is a perfect hexagonal lattice of identical bumps. Here every scale is the Voronoi cell of its own
centre, with the bump profile of the paper stretched to the actual shape of that cell, so irregular scales are covered.
Lengths are in grid units of the authors' example (hexagon side 120, lattice spacing 206.25).
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

import drd_models as drd
import rd3d_reference as rd


def bump_coordinates(x, y, centres, neighbours=8):
    """For every pixel: own scale, distance r to its centre, distance b to the border of its cell, relative radius r / (r + b)."""
    x_grid, y_grid = np.meshgrid(x, y)
    positions = np.column_stack([x_grid.ravel(), y_grid.ravel()])
    distance, index = cKDTree(centres).query(positions, k=min(neighbours, len(centres)), workers=-1)
    own = centres[index[:, 0]]
    border = np.full(len(positions), np.inf)
    for column in range(1, index.shape[1]):
        separation = np.linalg.norm(centres[index[:, column]] - own, axis=1)
        border = np.minimum(border, (distance[:, column] ** 2 - distance[:, 0] ** 2) / (2 * separation))
    shape = x_grid.shape
    return index[:, 0].reshape(shape), distance[:, 0].reshape(shape), border.reshape(shape), positions - own


def build_surfaces(x, y, centres, centre_heights=rd.MEAN_CENTRE_HEIGHT, edge_height=rd.MEAN_EDGE_HEIGHT, tilt=None, smoothing=0.0,
                   bottom_offset=None):
    """Points array (2, ny, nx, 3): bottom and top surface of the chromatophore layer.
    centre_heights: number or one per scale. edge_height: number or a field (ny, nx). tilt: (n, 2) displacement of the summit of
    every scale in units of its radius (asymmetric, keeled scales). bottom_offset: optional field added to the bottom surface, so
    that the two surfaces need not be parallel."""
    cell, radius, border, offset = bump_coordinates(x, y, centres)
    relative = radius / np.maximum(radius + border, 1e-9)
    if tilt is not None:                                                  # move the summit, keep the border in place
        size = (radius + border).ravel()
        shifted = offset - tilt[cell.ravel()] * size[:, None] * (1 - relative.ravel()[:, None])
        relative = np.minimum(np.linalg.norm(shifted, axis=1).reshape(cell.shape) / np.maximum(size.reshape(cell.shape), 1e-9), 1.0)
    profile = rd.normalised_bump_profile(relative * rd.SCALE_SPACING / 2)
    heights = np.broadcast_to(np.asarray(centre_heights, float), (len(centres),))[cell]
    top = edge_height + (heights - edge_height) * profile
    if smoothing > 0:
        top = gaussian_filter(top, smoothing, mode="nearest")
    bottom = np.polyval(rd.BOTTOM_FROM_TOP_POLYNOMIAL, top)
    if bottom_offset is not None:
        bottom = np.minimum(bottom + bottom_offset, top - 6.0)             # at least 6 units (0.6 RD units) of layer everywhere
    x_grid, y_grid = np.meshgrid(x, y)
    return np.stack([np.stack([x_grid, y_grid, bottom], -1), np.stack([x_grid, y_grid, top], -1)]), cell


def relaxed_random_centres(width, height, spacing, disorder, rng, relaxations=0):
    """Irregular scale centres: a hexagonal lattice with Gaussian displacements (disorder x spacing), optionally relaxed (Lloyd)."""
    rows = int(height / (spacing * np.sqrt(3) / 2)) + 4
    columns = int(width / spacing) + 4
    lattice = np.array([[(i + 0.5 * (j % 2) - 1) * spacing, (j - 1) * spacing * np.sqrt(3) / 2] for j in range(rows) for i in range(columns)])
    centres = lattice + disorder * spacing * rng.standard_normal(lattice.shape)
    for _ in range(relaxations):
        samples = np.column_stack([rng.uniform(-spacing, width + spacing, 40000), rng.uniform(-spacing, height + spacing, 40000)])
        owner = cKDTree(centres).query(samples)[1]
        count = np.bincount(owner, minlength=len(centres))
        moved = np.column_stack([np.bincount(owner, weights=samples[:, axis], minlength=len(centres)) for axis in (0, 1)])
        centres = np.where(count[:, None] > 0, moved / np.maximum(count, 1)[:, None], centres)
    inside = (centres[:, 0] > 0) & (centres[:, 0] < width) & (centres[:, 1] > 0) & (centres[:, 1] < height)
    return centres[inside]


class LizardSkin:
    """The real animal on a pixel grid: every scale of the data set with its own cell, the paper's bump profile, and no-flux
    walls at the edge of the data region."""

    def __init__(self, lizard, pixel=6.0, flat=False, centre_heights=rd.MEAN_CENTRE_HEIGHT, edge_height=rd.MEAN_EDGE_HEIGHT):
        self.unit = 120.0 * np.sqrt(3) / lizard.spacing()                  # grid units per image pixel (hexagon side = 120)
        nx, ny = int(lizard.width * self.unit / pixel), int(lizard.height * self.unit / pixel)
        self.x, self.y = np.arange(nx) * pixel, np.arange(ny) * pixel
        self.centres = (lizard.centres + 0.5) * self.unit
        if flat:
            cell = bump_coordinates(self.x, self.y, self.centres)[0]
            x_grid, y_grid = np.meshgrid(self.x, self.y)
            bottom = np.zeros_like(x_grid)
            self.points = np.stack([np.stack([x_grid, y_grid, bottom], -1), np.stack([x_grid, y_grid, bottom + 33.0], -1)])
        else:
            self.points, cell = build_surfaces(self.x, self.y, self.centres, centre_heights, edge_height)
        columns = np.clip((self.x / self.unit).astype(int), 0, lizard.width - 1)
        rows = np.clip((self.y / self.unit).astype(int), 0, lizard.height - 1)
        self.inside = lizard.mask[np.ix_(rows, columns)]
        self.cells = cell.ravel()
        self.thickness = drd.thickness_map(self.points)


# =============================================================================================
# Patches of the real layout
# =============================================================================================
PATCH_WIDTH, PATCH_HEIGHT, PATCH_PIXEL = 1542.0, 1368.0, 6.0               # same size and pixel as the authors' 64-scale example


def patch_windows(lizard):
    """Lower left corners (grid units) of disjoint windows of the patch size that lie completely inside the data region, ordered from
    head to tail (by x, then y)."""
    unit = 120.0 * np.sqrt(3) / lizard.spacing()
    windows = []
    for x0 in np.arange(0, lizard.width * unit - PATCH_WIDTH, PATCH_WIDTH / 2):
        for y0 in np.arange(0, lizard.height * unit - PATCH_HEIGHT, PATCH_HEIGHT / 4):
            x, y = np.arange(x0, x0 + PATCH_WIDTH, 24.0), np.arange(y0, y0 + PATCH_HEIGHT, 24.0)
            rows, columns = (y / unit).astype(int), (x / unit).astype(int)
            if not lizard.mask[np.ix_(rows, columns)].all():
                continue
            if all(abs(x0 - a) >= PATCH_WIDTH or abs(y0 - b) >= PATCH_HEIGHT for a, b in windows):
                windows.append((x0, y0))
    return windows


def smooth_noise(shape, correlation_pixels, rng):
    """Gaussian random field with unit variance."""
    field = gaussian_filter(rng.standard_normal(shape), correlation_pixels, mode="nearest")
    return field / field.std()


class RealPatch:
    """Window of the real layout as a 3D layer: real scale centres and shapes; centre heights and border heights random with the
    spreads used for the authors' lattice; summits displaced by up to 35% of the scale radius in random directions; a smooth
    random field added to the bottom surface, so that the two surfaces are not parallel."""

    def __init__(self, lizard, window, start_states, seed, layers=6, pixel=PATCH_PIXEL):
        rng = np.random.default_rng(1000 + seed)
        unit = 120.0 * np.sqrt(3) / lizard.spacing()
        self.x, self.y = np.arange(0, PATCH_WIDTH + 1e-9, pixel), np.arange(0, PATCH_HEIGHT + 1e-9, pixel)
        centres = (lizard.centres + 0.5) * unit - np.asarray(window)
        near = np.nonzero((centres > -600).all(axis=1) & (centres[:, 0] < PATCH_WIDTH + 600) & (centres[:, 1] < PATCH_HEIGHT + 600))[0]
        centres = centres[near]
        shape = (len(self.y), len(self.x))
        heights = rd.MEAN_CENTRE_HEIGHT + rd.ESTIMATED_SIGMA_CENTRE * rng.standard_normal(len(near))
        coarse = (int(PATCH_HEIGHT / PATCH_PIXEL) + 1, int(PATCH_WIDTH / PATCH_PIXEL) + 1)       # random fields on a fixed grid
        border, bottom = (smooth_noise(coarse, 12, rng) for _ in range(2))
        if coarse != shape:
            from scipy.ndimage import zoom
            border, bottom = (zoom(field, np.array(shape) / coarse, order=3, mode="nearest", grid_mode=False) for field in (border, bottom))
        lowest = rd.top_height_for_thickness(5.0)
        edge = np.maximum(rd.MEAN_EDGE_HEIGHT + rd.ESTIMATED_SIGMA_EDGE * border, lowest)
        angle = rng.uniform(0, 2 * np.pi, len(near))
        tilt = 0.35 * np.sqrt(rng.uniform(0, 1, len(near)))[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
        surfaces, cell = build_surfaces(self.x, self.y, centres, heights, edge, tilt=tilt, smoothing=2.0 * PATCH_PIXEL / pixel, bottom_offset=5.0 * bottom)
        fraction = np.linspace(0, 1, layers)[:, None, None, None]
        self.points = surfaces[0][None] + fraction * (surfaces[1] - surfaces[0])[None]
        self.thickness = drd.thickness_map(self.points)
        present, self.cells = np.unique(cell.ravel(), return_inverse=True)
        self.n_scales = len(present)
        self.scale_ids = near[present]
        self.start = start_states[:, self.scale_ids]
        whole = np.sqrt(3) / 2 * rd.SCALE_SPACING ** 2
        self.scored = np.bincount(self.cells, minlength=self.n_scales) * pixel ** 2 > 0.5 * whole   # at least half a scale inside
