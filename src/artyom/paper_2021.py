"""
Figure 4 of Fofonjka & Milinkovitch, Nat. Commun. 12, 2433 (2021), rebuilt: "Dimensionality-reduction is accurate and computationally efficient".

A layer with a flat bottom and one Gaussian bump per scale (264 scales, 450 x 417 elements) is simulated in 3D and with 2D reductions, all from the same
start. Lengths are in grid elements, time in the units of the paper. Everything needed to repeat it comes from the paper and from the authors' public code
(github.com/LANEvol/RD-3D): parameters, bump formula, 3D voxels, both 2D schemes, green intensity, stopping rule.

3D references
  voxels      7-point stencil. The network script in the authors' repository keeps floor(height) + 1 voxels per column, a layer 6% thicker than the smooth
              surface used in 2D. The 3D pattern printed in Figure 4 fits a layer with rounded heights better, so both versions are run.
  smooth      our trilinear finite elements between the bottom and the smooth surface itself (fem3d.py)
2D models, one value per element
  fick_jacobs, bradley                          the authors' schemes, rewritten from their source (kernel.cu), non-conservative form
  fick_jacobs_c, bradley_c, tensor              our conservative finite elements: no correction, Bradley per axis, full tensor (thin_layer_theory.py)
Network       9, 15 or 34 values per scale, built from the tensor model without any fitted number (subscale_network.py)
"""
import time as clock

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.spatial import cKDTree

import explicit_rd as er
import fem3d
import subscale_network as sn
import thin_layer_theory as tl

PARAMETERS = dict(c1=-0.04, c2=-0.056, c3=0.382, c4=-0.05, c5=0.0, c6=0.25, c7=0.016, c8=-0.03, c9=0.24,
                  cu=0.02, cv=0.025, cw=0.06, maxF=0.5, maxG=0.5, maxH=0.5)
DIFFUSION = np.array([11.25, 11.25, 135.0]) / 3.0 ** 2                                               # Du, Dv, Dw / epsilon^2, Figure 4
GREEN, BLACK = np.array([1.2, 6.6, 2.3]), np.array([5.3, 0.92, 4.0])                                 # Methods: start states of green and black scales
RATIOS = np.arange(1, 10) / 16                                                                       # hp / h = 0.06 ... 0.56
KIND = {"fick_jacobs": "fick_jacobs", "bradley": "bradley_diagonal", "tensor": "wedge"}


def uniform_steady_state(p=PARAMETERS):
    """The uniform steady state inside the linear range of the production terms."""
    matrix = np.array([[-p["cu"], p["c1"], p["c2"]], [p["c4"], -p["cv"], p["c5"]], [p["c7"], p["c8"], -p["cw"]]])
    return np.linalg.solve(matrix, -np.array([p["c3"], p["c6"], p["c9"]]))


# =============================================================================================
# Domain and start
# =============================================================================================
class Bumps:
    """Gaussian bumps on a hexagonal lattice. border, top: thickness hp at the borders and h at the summits. fine: grid points per element.

    The authors give one value to every element (pixel), so their domain reaches half an element beyond the outermost centres. Finite elements put values
    on nodes: ours sit at the same centres, except that the outermost nodes are moved to the true edge, so all models cover exactly the same domain."""

    def __init__(self, border=5.0, top=16.0, sigma=8.0, spacing=30.0, shape=(417, 450), fine=1):
        self.border, self.top, self.sigma, self.spacing, self.fine, self.elements = border, top, sigma, spacing, fine, shape
        self.y, self.x = ((np.arange(n * fine) + 0.5) / fine - 0.5 for n in shape)
        self.shape = (len(self.y), len(self.x))
        row = spacing * np.sqrt(3) / 2
        self.centres = np.array([(i * spacing + (spacing / 2 if r % 2 else 0), r * row) for r in range(int((shape[0] - 1) / row + 1e-9) + 1)
                                 for i in range(int((shape[1] - (spacing / 2 if r % 2 else 0)) / spacing + 1e-9) + 1)])
        self.n_scales = len(self.centres)
        self.height, self.scale = self.surface(self.x, self.y)
        self.node_x, self.node_y = self.x.copy(), self.y.copy()
        self.node_x[[0, -1]], self.node_y[[0, -1]] = (-0.5, shape[1] - 0.5), (-0.5, shape[0] - 0.5)
        self.node_height = self.surface(self.node_x, self.node_y)[0]

    def surface(self, x, y):
        """Height (ny, nx) and the scale every point belongs to."""
        distance, scale = cKDTree(self.centres).query(np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2))
        amplitude = (self.top - self.border) / (1 - np.exp(-self.spacing ** 2 / (8 * self.sigma ** 2)))     # the authors fit hp at the middle of an edge
        height = self.top - amplitude * (1 - np.exp(-distance ** 2 / (2 * self.sigma ** 2)))
        return np.maximum(height, self.border + 1e-5).reshape(len(y), len(x)), scale                 # and clip the corners, which would be thinner

    def points(self, layers=2):
        """Finite-element nodes (layers, ny, nx, 3) between the flat bottom and the surface."""
        grid = np.stack(np.meshgrid(self.node_x, self.node_y), axis=-1)
        return np.stack([np.concatenate([grid, (f * self.node_height)[..., None]], axis=-1) for f in np.linspace(0, 1, layers)])

    def start(self, kind, seed, noise=0.01):
        """(pixels, 3) start, the same for every model. 'uniform': uniform steady state; 'random': every scale green or black at random (30% black, as in
        Figure 5); both with +-1% noise per element. On a finer grid all points of an element get its value."""
        rng = np.random.default_rng([seed, {"uniform": 0, "random": 1}[kind]])
        coarse = self if self.fine == 1 else Bumps(self.border, self.top, self.sigma, self.spacing, self.elements)
        black = rng.random(self.n_scales) < 0.3
        scales = np.where(black[:, None], BLACK, GREEN) if kind == "random" else np.tile(uniform_steady_state(), (self.n_scales, 1))
        field = scales[coarse.scale] * (1 + rng.uniform(-noise, noise, (len(coarse.scale), 3)))
        if self.fine == 1:
            return field
        return field.reshape(coarse.shape + (3,)).repeat(self.fine, axis=0).repeat(self.fine, axis=1).reshape(-1, 3)


# =============================================================================================
# Models: every class offers .operator (exchange rates), .lift (2D start -> nodes) and .column_mean (nodes -> 2D)
# =============================================================================================
class Flat2D:
    """One value per element."""
    lift = staticmethod(lambda field: field)
    column_mean = staticmethod(lambda values: values)


class Authors2D(Flat2D):
    """The authors' 2D scheme: z (Dx d2c/dx2 + Dy d2c/dy2) + d(z Dx)/dx dc/dx + d(z Dy)/dy dc/dy, divided by z, central differences, copied edge values."""

    def __init__(self, bumps, kind):
        z, spacing = bumps.height, 1 / bumps.fine
        ny, nx = z.shape
        index = np.arange(ny * nx).reshape(ny, nx)
        rows, columns, rates = [], [], []
        for axis in (1, 0):
            slope = np.gradient(z, spacing, axis=axis)
            d = np.ones_like(z) if kind == "fick_jacobs" else 1 / (1 + (slope / 2) ** 2 + slope ** 2 / 12)     # flat bottom: middle surface = z / 2
            drift = np.gradient(z * d, spacing, axis=axis) / z
            for step in (1, -1):
                here = [slice(None)] * 2
                here[axis] = slice(None, -1) if step == 1 else slice(1, None)
                here = tuple(here)
                rows.append(index[here].ravel())
                columns.append(np.roll(index, -step, axis)[here].ravel())
                rates.append((d / spacing ** 2 + step * drift / (2 * spacing))[here].ravel())
        self.operator = er.Operator(sparse.coo_matrix((np.concatenate(rates), (np.concatenate(rows), np.concatenate(columns))), shape=(z.size, z.size)))
        self.volumes = z.ravel() * spacing ** 2                                                       # only used to measure averages and mass


class Tensor2D(Flat2D):
    """Our finite elements for div(h T grad c)."""

    def __init__(self, bumps, kind="wedge"):
        self.stiffness, self.volumes = tl.thin_layer_operator(bumps.points(2), kind)
        self.operator = er.from_stiffness(self.stiffness, self.volumes)


def authors_voxel_count(bumps):
    """The authors' 3D domain: voxel k of a column exists if k <= height, counted from 0."""
    return np.floor(bumps.height).astype(int) + 1


class Voxels:
    """3D domain made of voxels, 7-point stencil. count (ny, nx): voxels per column (0 = no skin there). Accepts a Bumps object as well."""

    def __init__(self, count, periodic=False):
        count = np.asarray(count if isinstance(count, np.ndarray) else authors_voxel_count(count))
        nz, (ny, nx) = int(count.max()), count.shape
        self.active = np.arange(nz)[:, None, None] < count[None]
        index = np.full(self.active.shape, -1)
        index[self.active] = np.arange(self.active.sum())
        rows, columns = [], []
        for axis in range(3):
            neighbour = np.roll(index, -1, axis)
            if axis == 0 or not periodic:
                last = [slice(None)] * 3
                last[axis] = -1
                neighbour[tuple(last)] = -1
            both = (index >= 0) & (neighbour >= 0)
            rows += [index[both], neighbour[both]]
            columns += [neighbour[both], index[both]]
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        self.operator = er.Operator(sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(index.max() + 1,) * 2))
        self.count, self.pixel = count, np.nonzero(self.active.reshape(nz, -1))[1]

    def lift(self, field):
        return field[self.pixel]

    def column_mean(self, values):
        values = values.reshape(len(values), -1)
        total = np.stack([np.bincount(self.pixel, weights=v, minlength=self.count.size) for v in values.T], axis=1)
        return total / np.maximum(self.count.ravel(), 1)[:, None]


class Smooth3D:
    """Trilinear finite elements between the flat bottom and the smooth surface, `layers` nodes over the thickness."""

    def __init__(self, bumps, layers=6):
        self.layers = layers
        self.stiffness, self.mass = fem3d.assemble(bumps.points(layers))
        self.operator = er.from_stiffness(self.stiffness, self.mass)
        weights = np.ones(layers)
        weights[[0, -1]] = 0.5
        self.weights = weights / weights.sum()

    def lift(self, field):
        return np.tile(field, (self.layers,) + (1,) * (field.ndim - 1))

    def column_mean(self, values):
        return np.tensordot(self.weights, values.reshape((self.layers, -1) + values.shape[1:]), 1)


def steady_state(model, field, diffusion=DIFFUSION, parameters=PARAMETERS, **options):
    """Runs one of the models above from a (pixels, 3) or (pixels, 3, members) start to its steady state."""
    c, info = er.steady_state(model.operator, diffusion, parameters, model.lift(field), **options)
    return (c if field.ndim == 3 else c[:, :, 0]), info


# =============================================================================================
# Network with a few values per scale (CPU)
# =============================================================================================
def network(bumps, tensor, nodes_across=6, block=2):
    """Finite-element network with (nodes_across)^2 nodes per scale on top of the tensor model. The geometry is integrated on every element, the reaction on
    blocks of block x block elements. .pixels: values on all elements = net.pixels @ nodal values."""
    make = lambda size: sn.galerkin_network(tensor.stiffness, tensor.volumes, bumps.node_x, bumps.node_y, bumps.scale, bumps.n_scales, bumps.spacing / nodes_across, block=size)
    net = make(1)
    pixels = net.quadrature
    if block > 1:
        net = make(block)
    net.pixels, net.volumes = pixels, tensor.volumes
    return net


def network_steady_state(net, field, diffusion=DIFFUSION, parameters=PARAMETERS, steps=(1.0, 4.0, 16.0), switch=(1000.0, 2000.0), stop_rate=1e-5, t_max=60000.0, balanced=True):
    """Second-order time stepping (SBDF2: diffusion and decay implicit, production extrapolated) with one sparse LU per component and step size; the step
    grows at the times `switch`. field (pixels, 3) is projected on the network (least squares). One CPU core.

    balanced: the production is written as its value in the uniform steady state, integrated exactly, plus the deviation from it, integrated on the blocks.
    Without this the uniform state is no longer an exact equilibrium, and the quadrature error acts like a fixed noise that selects another pattern.
    Returns nodal values (nodes, 3) and a dictionary."""
    p, begin = parameters, clock.perf_counter()
    decay = np.array([p["cu"], p["cv"], p["cw"]])
    limits = np.array([p["maxF"], p["maxG"], p["maxH"]])
    back = (net.quadrature.T @ sparse.diags(net.quadrature_volumes)).tocsr()
    rest = uniform_steady_state(p) * decay if balanced else np.zeros(3)                               # production in the uniform steady state
    constant = np.asarray(net.pixels.T @ net.volumes)[:, None] * rest

    def source(c):
        u, v, w = (net.quadrature @ c).T
        produced = np.stack([p["c1"] * v + p["c2"] * w + p["c3"], p["c4"] * u + p["c5"] * w + p["c6"], p["c7"] * u + p["c8"] * v + p["c9"]], axis=1)
        return constant + back @ (np.clip(produced, 0, limits) - rest)
    solvers = {}

    def implicit(right, lead, step):
        """(lead + step (decay + D K)) c = right for the three components."""
        out = np.empty_like(right)
        for k in range(3):
            key = (lead, step, diffusion[k], decay[k])
            if key not in solvers:
                solvers[key] = sparse_linalg.splu(((lead + step * decay[k]) * net.mass + step * diffusion[k] * net.stiffness).tocsc(),
                                                  permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            out[:, k] = solvers[key].solve(right[:, k])
        return out
    c = sparse_linalg.splu(net.mass.tocsc()).solve(np.asarray(net.pixels.T @ (net.volumes[:, None] * field)))
    t, rate, count = 0.0, np.inf, 0
    for dt, end in zip(steps, switch + (t_max,)):
        old, old_source = c, source(c)
        for _ in range(10):                                                                           # every step size starts with ten small first-order steps
            c = implicit(net.mass @ c + dt / 10 * source(c), 1.0, dt / 10)
        t, now, count = t + dt, source(c), count + 10
        while t < end and rate >= stop_rate:
            new = implicit(net.mass @ (2 * c - 0.5 * old) + dt * (2 * now - old_source), 1.5, dt)
            t, count = t + dt, count + 1
            old, old_source, c = c, now, new
            now = source(c)
            if count % 10 == 0:
                rate = float(np.abs(c - old).sum(1).max() / dt)
        if rate < stop_rate:
            break
    return c, dict(time=t, rate=rate, stages=count, seconds=clock.perf_counter() - begin)


# =============================================================================================
# The papers' measures
# =============================================================================================
def green_intensity(c):
    """2021, Methods: 0.5 + (v - u) / (v + u), clipped to [0, 1]. c (n, 3) or (n, 3, members)."""
    return np.clip((c[:, 1] - c[:, 0]) / (c[:, 1] + c[:, 0]) + 0.5, 0, 1)


def scale_green(green, bumps):
    """Mean green intensity of every scale; above 0.5 the scale is green."""
    return np.bincount(bumps.scale, weights=green, minlength=bumps.n_scales) / np.bincount(bumps.scale, minlength=bumps.n_scales)


def compare(green, reference, bumps):
    """The two numbers of Figure 4: percentage of scales with the wrong colour, mean colour difference per element in percent."""
    wrong = (scale_green(green, bumps) > 0.5) != (scale_green(reference, bumps) > 0.5)
    return 100 * wrong.mean(), 100 * np.abs(green - reference).mean()


def homogeneity_error(green, scale):
    """2021, Eq. 18 and Supplementary Figure 1: mean over the scales of min(green, 1 - green), in percent."""
    mean = np.bincount(scale, weights=green) / np.bincount(scale)
    return 100 * np.minimum(mean, 1 - mean).mean()
