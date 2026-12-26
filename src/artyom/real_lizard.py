"""
The real ocellated lizard TL1: scale layout and colours at 25 ages, from the example folder of the authors' repository
LANEvol/Discrete-RD (Jahanbakhsh & Milinkovitch, Current Biology 2022).

    scales.png          one pixel per scale centre          mask.png   region with valid data
    time_point_k.png    colour of every scale at day time_points[k-1]

This module reads the data, converts juvenile colours into (u, v, w) following the paper's STAR Methods (Equations 24,
29, 30), re-implements the authors' published one-value-per-scale model (Equations 17-21) with their control file, and
scores a simulated pattern against the adult animal. No parameter is fitted here.
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from scipy.spatial import Voronoi, cKDTree

import drd_models as drd

EXAMPLE = Path(__file__).parent / "third_party/Discrete-RD/example"


# =============================================================================================
# Colours
# =============================================================================================
def rgb_to_lab(rgb):
    """sRGB in [0, 1] -> CIELAB (D65)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]).T
    t = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def two_clusters(values, iterations=200):
    """2-means, started from the darkest and lightest 10%. Returns (centre of light cluster, centre of dark cluster, light mask)."""
    order = np.argsort(values[:, 0])
    tenth = max(len(values) // 10, 1)
    light, dark = values[order[-tenth:]].mean(0), values[order[:tenth]].mean(0)
    for _ in range(iterations):
        is_light = np.linalg.norm(values - light, axis=1) < np.linalg.norm(values - dark, axis=1)
        new_light, new_dark = values[is_light].mean(0), values[~is_light].mean(0)
        if np.allclose(new_light, light) and np.allclose(new_dark, dark):
            break
        light, dark = new_light, new_dark
    return light, dark, is_light


# =============================================================================================
# Data
# =============================================================================================
class Lizard:
    """Scale centres (pixels of the image, y up), colours (time, scale, rgb), days, and which scales are inside the mask."""

    def __init__(self, folder=EXAMPLE):
        from matplotlib import image
        folder = Path(folder)
        self.parameters = drd.read_control_file(folder / "controlFile.txt")
        self.days = np.loadtxt(folder / "time_points.txt")
        points, mask = image.imread(folder / "scales.png"), image.imread(folder / "mask.png")
        rows, columns = np.nonzero(points > 0)
        inside = mask[rows, columns] > 0
        rows, columns = rows[inside], columns[inside]
        self.height, self.width = points.shape
        self.mask = mask[::-1] > 0
        self.centres = np.column_stack([columns, self.height - 1 - rows]).astype(float)
        self.colours = np.array([image.imread(folder / f"time_point_{k}.png")[rows, columns, :3] for k in range(1, len(self.days) + 1)])
        self.n = len(self.centres)

    def lab(self, time_index):
        return rgb_to_lab(self.colours[time_index])

    def polygons(self):
        """Areas A_i, neighbour pairs, shared edge lengths L_ij and centre distances (pixels), from the Voronoi diagram clipped to
        the mask by counting pixels of a fine raster (3 x 3 points per image pixel)."""
        oversample = 3
        ys, xs = np.mgrid[0:self.height * oversample, 0:self.width * oversample]
        positions = np.column_stack([xs.ravel(), ys.ravel()]) / oversample - 0.5 + 0.5 / oversample
        owner = cKDTree(self.centres).query(positions)[1].reshape(ys.shape)
        inside = np.kron(self.mask, np.ones((oversample, oversample), bool))
        areas = np.bincount(owner[inside], minlength=self.n) / oversample ** 2
        diagram = Voronoi(self.centres)
        pairs, lengths = [], []
        for (a, b), vertices in zip(diagram.ridge_points, diagram.ridge_vertices):
            if -1 in vertices:
                continue
            first, second = diagram.vertices[vertices[0]], diagram.vertices[vertices[1]]
            samples = first + np.linspace(0, 1, 40)[:, None] * (second - first)                   # part of the edge inside the mask
            rows = np.rint(samples).astype(int)
            valid = (rows >= 0).all(1) & (rows[:, 0] < self.width) & (rows[:, 1] < self.height)
            covered = np.zeros(40)
            covered[valid] = self.mask[rows[valid, 1], rows[valid, 0]]
            if covered.mean() > 0:
                pairs.append((min(a, b), max(a, b)))
                lengths.append(np.linalg.norm(second - first) * covered.mean())
        pairs, lengths = np.array(pairs), np.array(lengths)
        return areas, pairs, lengths, np.linalg.norm(self.centres[pairs[:, 0]] - self.centres[pairs[:, 1]], axis=1)

    def far_from_border(self, distance_in_scales=2.0):
        """Scales whose centre is at least this many mean spacings away from the outside of the mask."""
        outside = np.argwhere(~self.mask)[:, ::-1]
        edge = np.concatenate([outside, [[x, y] for x in (-1, self.width) for y in range(0, self.height, 2)],
                               [[x, y] for y in (-1, self.height) for x in range(0, self.width, 2)]])
        return cKDTree(edge).query(self.centres)[0] > distance_in_scales * self.spacing()

    def spacing(self):
        """Spacing of the hexagonal lattice with the same number of scales per area (pixels)."""
        return float(np.sqrt(self.mask.sum() / self.n * 2 / np.sqrt(3)))


# =============================================================================================
# Juvenile colours -> (u, v, w)
# =============================================================================================
def reaction_extremes(p, exchange_rate):
    """End points (green, black) of the line through the steady state along the dominant eigenvector, where the first
    production term reaches a limit (Equations 24 and 29). exchange_rate: 3 numbers added to the decay (4PD / sqrt(3) S eps)."""
    steady = drd.homogeneous_steady_state(p)
    jacobian = drd.reaction_jacobian(p) - np.diag(exchange_rate)
    values, vectors = np.linalg.eig(jacobian)
    direction = vectors[:, np.argmax(values.real)].real
    rows = np.array([[0, p["c1"], p["c2"]], [p["c4"], 0, p["c5"]], [p["c7"], p["c8"], 0]])
    constants, maxima = np.array([p["c3"], p["c6"], p["c9"]]), np.array([p["maxF"], p["maxG"], p["maxH"]])
    level, slope = rows @ steady + constants, rows @ direction
    ends = []
    for sign in (1, -1):
        with np.errstate(divide="ignore", invalid="ignore"):
            to_zero, to_max = -level / (sign * slope), (maxima - level) / (sign * slope)
        steps = np.concatenate([to_zero, to_max])
        ends.append(steady + sign * direction * steps[np.isfinite(steps) & (steps > 0)].min())
    return (ends[0], ends[1]) if ends[0][1] > ends[1][1] else (ends[1], ends[0])


def juvenile_states(lab_juvenile, lab_green, lab_black, p, exchange_rate, contraction):
    """Equation 30: project on the green-black line of colour space, map to the line of (u, v, w), contract to the steady state."""
    green, black = reaction_extremes(p, exchange_rate)
    axis = lab_green - lab_black
    position = (lab_juvenile - lab_black) @ axis / (axis @ axis)                               # 0 = black centre, 1 = green centre
    states = black + position[:, None] * (green - black)
    steady = drd.homogeneous_steady_state(p)
    return (steady + contraction * (states - steady)).T                                        # (3, n)


# =============================================================================================
# The authors' published one-value-per-scale model
# =============================================================================================
def authors_scale_model(lizard, initial, geometry=None, dt=1.0, save_days=(), side_per_pixel=None):
    """Equations 17-21 with the authors' control file: uniform border factor P, polygon areas and edge lengths of the real layout.
    Lengths are converted so that the mean hexagon side equals maxSide; eps = 1. Returns (3, n) at the final time, {day: states}."""
    p = lizard.parameters
    areas, pairs, lengths, _ = geometry or lizard.polygons()
    unit = p["maxSide"] / (lizard.spacing() / np.sqrt(3)) if side_per_pixel is None else side_per_pixel
    areas, lengths = areas * unit ** 2, lengths * unit
    n = len(areas)
    weights = sparse.coo_matrix((np.tile(lengths, 2), (pairs.T.ravel(), pairs[:, ::-1].T.ravel())), shape=(n, n)).tocsr()
    laplacian = (sparse.diags(np.asarray(weights.sum(1)).ravel()) - weights)
    diffusion = drd.diffusion_coefficients(p) * p["P"]
    return integrate_network(laplacian, areas, initial, p, diffusion, dt, save_days)


def integrate_network(laplacian, volumes, initial, p, diffusion, dt=1.0, save_days=()):
    """Per-scale balance V dU/dt = q [V (P(U) - c U) - s(t) d L U], semi-implicit (production explicit)."""
    import fast_rd
    import scipy.sparse.linalg as sparse_linalg
    start, end, q = p["initTime"], p["finalTime"], p["gdt"]
    n_steps = int(round((end - start) / dt)); dt = (end - start) / n_steps
    decay = np.array([p["cu"], p["cv"], p["cw"]])
    states, saved, factors = np.array(initial, float), {}, {}
    save_steps = {int(round((day - start) / dt)): day for day in save_days}
    mass = sparse.diags(volumes).tocsc()
    for step in range(n_steps):
        growth = float(drd.coupling_growth_factor(start + (step + 1) * dt, p))
        produced = fast_rd.production(np, states.T[:, :, None], p)[:, :, 0].T
        new = np.empty_like(states)
        for k in range(3):
            a = dt * q * growth * diffusion[k] / (1 + dt * q * decay[k])
            level = int(round(np.log(a) / 0.005))
            if level not in factors:
                if len(factors) > 12:
                    factors.clear()
                factors[level] = sparse_linalg.splu((mass + np.exp(level * 0.005) * laplacian).tocsc(), permc_spec="MMD_AT_PLUS_A")
            new[k] = factors[level].solve(volumes * (states[k] + dt * q * produced[k]) / (1 + dt * q * decay[k]))
        states = new
        if step + 1 in save_steps:
            saved[save_steps[step + 1]] = states.copy()
    return states, saved


# =============================================================================================
# Scores against the animal
# =============================================================================================
def to_colour_space(states, lab):
    """Equation 31: affine map that takes the mean and principal axes of the simulated states to those of the observed colours."""
    x, c = states.T, lab
    values_x, axes_x = np.linalg.eigh(np.cov(x.T)); values_c, axes_c = np.linalg.eigh(np.cov(c.T))
    for axis in range(3):                                                                     # orient: largest axis points to green / light
        if axis == 2 and axes_x[1, axis] < 0: axes_x[:, axis] *= -1
        if axis == 2 and axes_c[0, axis] < 0: axes_c[:, axis] *= -1
    matrix = axes_c @ np.diag(np.sqrt(values_c)) @ np.linalg.inv(axes_x @ np.diag(np.sqrt(np.maximum(values_x, 1e-12))))
    return c.mean(0) + (x - x.mean(0)) @ matrix.T


def scores(states, lizard, time_index=-1, use=None):
    """(E_sbs in colour space, fraction of scales with the wrong colour) against the observed pattern."""
    use = np.ones(lizard.n, bool) if use is None else use
    lab = lizard.lab(time_index)[use]
    light, dark, observed_green = two_clusters(lab)
    simulated = to_colour_space(states[:, use], lab)
    error = np.mean(np.linalg.norm(simulated - lab, axis=1)) / np.linalg.norm(light - dark)
    return float(error), float(np.mean((states[1, use] > states[0, use]) != observed_green))
