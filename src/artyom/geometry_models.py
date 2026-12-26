"""
All candidate models of geometry-induced diffusion (PLAN_geometry_models.md) behind one interface.

Every reduced model is a linear diffusion system on m unknowns a (per species k),
        Mass da/dt = -q s(t) sigma D_k / l^2 K_k a + reactions,
with  aggregate (64, m): mass in each scale = aggregate @ a
      readout   (64, m): value of each scale's core = readout @ a        (what is compared with the 3D runs)
      lift      (m, 64): unknowns for a field that is constant on every scale cell (initial states, tracers)
and, for models with internal structure (Galerkin), a quadrature basis on which the reactions are evaluated.
sigma is the model's single free scalar. All lengths in grid units, l = RD length per grid unit.
Time stepping is the authors' splitting: production explicit, decay and diffusion implicit, dt = 1 day.

Run with the GPU environment (CuPy).
"""
import cupy as cp
import numpy as np
import scipy.linalg as dense_linalg
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.spatial import cKDTree

import drd_models as drd
import fem3d
import rd3d_reference as rd

N = 64
CORE_FRACTION = 0.3
CORE_RADIUS = rd.SCALE_SPACING * np.sqrt(CORE_FRACTION * (np.sqrt(3) / 2) / np.pi)
HEXAGON_AREA = np.sqrt(3) / 2 * rd.SCALE_SPACING ** 2


# =============================================================================================
# Skin: everything the models may know about one geometry
# =============================================================================================
class Skin:
    """Geometry of one skin and its 2D operators (lazily computed)."""

    def __init__(self, points):
        self.points = points
        self.x, self.y = drd.grid_axes(points)
        self.centres = rd.scales_inside_domain(points)
        self.cells = drd.cell_labels(self.x, self.y, self.centres).ravel()
        self.cores = rd.scale_core_labels(points, self.centres, CORE_FRACTION).ravel()
        self.thickness = drd.thickness_map(points)
        self.pixel_volumes = (self.thickness * drd.control_volume_areas(self.x, self.y)).ravel()
        self.volumes = np.bincount(self.cells, weights=self.pixel_volumes, minlength=N)
        self.neighbours = drd.neighbour_conductances(self.centres) > 0
        self._cache = {}

    def cached(self, name, function):
        if name not in self._cache:
            self._cache[name] = function()
        return self._cache[name]

    @property
    def flat(self):
        """Thin-layer operator without any slope correction."""
        return self.cached("flat", lambda: drd.thickness_weighted_laplacian(self.thickness, self.x, self.y).tocsr())

    @property
    def tilted(self):
        """Model 1 operator: generalised Fick-Jacobs."""
        return self.cached("tilted", lambda: generalised_fick_jacobs(self.points))

    @property
    def operators_3d(self):
        return self.cached("3d", lambda: fem3d.assemble(self.points))

    def core_average(self):
        """(64, pixels): thickness-weighted mean over each scale core (same as rd.scale_states)."""
        inside = np.nonzero(self.cores >= 0)[0]
        weights = self.thickness.ravel()[inside]
        totals = np.bincount(self.cores[inside], weights=weights, minlength=N)
        return sparse.csr_matrix((weights / totals[self.cores[inside]], (self.cores[inside], inside)),
                                 shape=(N, len(self.cores)))

    def cell_indicator(self):
        """(pixels, 64): 1 where the pixel belongs to the scale."""
        return sparse.csr_matrix((np.ones(len(self.cells)), (np.arange(len(self.cells)), self.cells)), shape=(len(self.cells), N))


def generalised_fick_jacobs(points):
    """Thin-layer operator div(h D grad c) with the Kalinay-Percus / Dagdug-Pineda local diffusivity.
    Along the slope direction D = (arctan t' - arctan b') / (t' - b') with t', b' the slopes of the top and bottom
    surfaces; across it D = 1. Linear triangles, D and h constant per triangle."""
    ny, nx = points.shape[1:3]
    index = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel()
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    xy = points[0, ..., :2].reshape(-1, 2)[triangles]
    edges = np.stack([xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]], axis=1)                # rows: edge vectors
    area = np.abs(np.linalg.det(edges)) / 2
    inverse = np.linalg.inv(edges)                                                      # columns: grad of barycentrics 1, 2
    gradients = np.stack([-inverse.sum(axis=2), inverse[..., 0], inverse[..., 1]], axis=1)   # (n, 3 vertices, 2)
    top, bottom = (points[layer, ..., 2].ravel()[triangles] for layer in (-1, 0))
    grad_top, grad_bottom = (np.einsum("nv,nvx->nx", z, gradients) for z in (top, bottom))
    slope = np.linalg.norm(grad_top, axis=1)
    direction = grad_top / np.maximum(slope, 1e-12)[:, None]
    slope_bottom = np.einsum("nx,nx->n", grad_bottom, direction)
    difference = slope - slope_bottom
    along = np.where(np.abs(difference) > 1e-6, (np.arctan(slope) - np.arctan(slope_bottom)) / np.where(difference == 0, 1, difference),
                     1 / (1 + slope ** 2))
    tensor = np.eye(2)[None] + (along - 1)[:, None, None] * direction[:, :, None] * direction[:, None, :]
    local = np.einsum("nax,nxy,nby,n->nab", gradients, tensor, gradients, area * (top - bottom).mean(axis=1))
    rows, columns = np.repeat(triangles, 3, axis=1).ravel(), np.tile(triangles, (1, 3)).ravel()
    return sparse.coo_matrix((local.ravel(), (rows, columns)), shape=(nx * ny,) * 2).tocsr()


# =============================================================================================
# Reduced system and its integrator
# =============================================================================================
class Reduced:
    """Reduced diffusion system; stiffness (m, m) or a function (species, growth) -> (m, m)."""

    def __init__(self, stiffness, mass, aggregate, readout, lift, basis=None, layers=None, node_mass=None):
        self.stiffness, self.mass = stiffness, np.asarray(mass)
        self.aggregate, self.readout, self.lift = (np.asarray(value) for value in (aggregate, readout, lift))
        self.basis, self.layers, self.node_mass = basis, layers, node_mass          # quadrature (Galerkin models)

    def spectrum(self, stiffness):
        """Generalised eigenproblem K v = lambda Mass v: returns lambda, v, v^T Mass."""
        mass = np.diag(self.mass) if self.mass.ndim == 1 else self.mass
        values, vectors = dense_linalg.eigh((stiffness + stiffness.T) / 2, mass)
        return np.clip(values, 0, None), vectors, vectors.T @ mass

    def spectra(self, growth_levels):
        if callable(self.stiffness):
            return [[self.spectrum(self.stiffness(species, growth)) for growth in growth_levels] for species in range(3)]
        single = self.spectrum(self.stiffness)
        return [[single] * len(growth_levels)] * 3

    def tracer_fractions(self, source_sets, rates, n_steps):
        """Pure diffusion: mass fraction per scale for tracers starting on the given scales.
        rates: array of D dt / l^2 sigma values. Returns (n_rates, n_steps + 1, n_tracers, 64)."""
        values, vectors, left = self.spectrum(self.without_reactions if callable(self.stiffness) else self.stiffness)
        start = left @ self.lift @ np.stack([np.isin(np.arange(N), s).astype(float) for s in source_sets], axis=1)
        out = self.aggregate @ vectors
        steps = np.arange(n_steps + 1)
        result = np.stack([np.einsum("sm,mt,nm->nts", out, start, (1 + rate * values[None]) ** (-steps[:, None].astype(float)))
                           for rate in np.atleast_1d(rates)])
        return result / result.sum(axis=-1, keepdims=True)

    def simulate(self, initial_scales, parameters, sigmas, dt=1.0):
        """Full RD for several sigmas. initial_scales: (3, 64) value on each scale cell.
        Returns final core values (n_sigma, 64, 3)."""
        p = parameters
        q, start, end = p["gdt"], p["initTime"], p["finalTime"]
        n_steps = int(round((end - start) / dt))
        times = start + dt * np.arange(1, n_steps + 1)
        growth = drd.coupling_growth_factor(times, p)
        levels = np.geomspace(growth.min(), growth.max(), 6) if callable(self.stiffness) else np.array([1.0])
        nearest = np.abs(np.log(growth[:, None] / levels[None])).argmin(axis=1)
        spectra = self.spectra(levels)
        xp = cp if self.basis is not None else np
        decay = np.array([p["cu"], p["cv"], p["cw"]])
        diffusion = drd.diffusion_coefficients(p) / drd.rd_length_per_grid_unit(p) ** 2
        move = lambda array: xp.asarray(array)
        spectra = [[tuple(map(move, level)) for level in species] for species in spectra]
        damping = [1.0 / (1 + dt * q * decay[k]) for k in range(3)]
        scale = move(np.asarray(sigmas, float))[:, None]
        a = [xp.tile(move(self.lift @ initial_scales[k])[None], (len(sigmas), 1)) for k in range(3)]       # (n_sigma, m)
        if self.basis is not None:
            basis = cp.asarray(self.basis, dtype=cp.float32)                  # (L_b, pixels, modes) or (pixels, m)
            weights = cp.asarray(self.node_mass, dtype=cp.float32)
            solve_mass = cp.asarray(np.linalg.inv(self.mass))
        for step in range(n_steps):
            if self.basis is None:
                source = self._production(xp, a, p)
            else:
                nodal = cp.split(self._to_nodes(basis, cp.concatenate(a)), 3)                     # all species in one product
                projected = self._from_nodes(basis, cp.concatenate([weights * value for value in self._production(xp, nodal, p)]))
                source = cp.split(projected @ solve_mass, 3)
            new = []
            for k in range(3):
                values, vectors, left = spectra[k][nearest[step]]
                right = (a[k] + dt * q * source[k]) * damping[k]
                rate = dt * q * growth[step] * diffusion[k] * damping[k] * scale
                new.append(((right @ left.T) / (1 + rate * values[None])) @ vectors.T)
            a = new
        result = np.stack([np.asarray(cp.asnumpy(value) if xp is cp else value) @ self.readout.T for value in a], axis=2)
        return result

    @staticmethod
    def _production(xp, state, p):
        u, v, w = state
        return [xp.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"]),
                xp.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"]),
                xp.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"])]

    def _to_nodes(self, basis, a):
        """(n_sigma, m) -> nodal values (n_sigma, layers, pixels) (or (n_sigma, 1, pixels) in 2D)."""
        if basis.ndim == 3:                                                   # one basis per layer
            flat = basis.reshape(-1, basis.shape[2])
            return (a.astype(cp.float32) @ flat.T).reshape(a.shape[0], basis.shape[0], basis.shape[1])
        if self.layers is None:
            return (a.astype(cp.float32) @ basis.T)[:, None, :]
        parts = a.reshape(a.shape[0], len(self.layers), -1).astype(cp.float32) @ basis.T          # (s, vertical, pixels)
        return cp.einsum("bl,sbp->slp", cp.asarray(self.layers, dtype=cp.float32), parts)

    def _from_nodes(self, basis, values):
        if basis.ndim == 3:
            return (values.reshape(values.shape[0], -1) @ basis.reshape(-1, basis.shape[2])).astype(cp.float64)
        if self.layers is None:
            return (values[:, 0] @ basis).astype(cp.float64)
        parts = cp.einsum("bl,slp->sbp", cp.asarray(self.layers, dtype=cp.float32), values)
        return (parts @ basis).reshape(values.shape[0], -1).astype(cp.float64)


def from_conductances(conductances, volumes):
    """One-value-per-scale model."""
    return Reduced(laplacian_of(conductances), volumes, np.diag(volumes), np.eye(N), np.eye(N))


def laplacian_of(conductances):
    return np.diag(conductances.sum(axis=1)) - conductances


def kron_reduction(stiffness, labels, n_labels):
    """Conductances between clamped node sets for any symmetric operator (drd.conductance_matrix)."""
    return drd.conductance_matrix(stiffness, labels, n_labels)[0]


# =============================================================================================
# One-value-per-scale models
# =============================================================================================
def whole_volumes(skin):
    """Mean thickness x whole hexagon area (rule chosen on Run A in notebook 02), same for all per-scale models."""
    areas = np.bincount(skin.cells, weights=drd.control_volume_areas(skin.x, skin.y).ravel(), minlength=N)
    return skin.volumes / areas * HEXAGON_AREA


def model_u(skin, context):
    """Control: uniform coupling, uniform volumes (no geometry)."""
    return from_conductances(skin.neighbours * 25.0, np.full(N, HEXAGON_AREA * 33.0))


def model_flat(skin, context):
    """Model G of notebook 02 on the 1x grid."""
    return from_conductances(kron_reduction(skin.flat, skin.cores, N), whole_volumes(skin))


def model_fick_jacobs(skin, context):
    """1. Generalised Fick-Jacobs conductances."""
    return from_conductances(skin.cached("kron_tilted", lambda: kron_reduction(skin.tilted, skin.cores, N)), whole_volumes(skin))


def model_reactive(skin, context):
    """2. Conductances of the screened problem D div(h grad c) = decay h c, per species and growth level."""
    p = context["parameters"]
    diffusion = drd.diffusion_coefficients(p) / drd.rd_length_per_grid_unit(p) ** 2 * context["sigma_2d"]
    decay = [p["cu"], p["cv"], p["cw"]]
    table = {}

    def stiffness(species, growth):
        key = (round(diffusion[species] * growth / decay[species], 9))
        if key not in table:
            screened = skin.tilted + sparse.diags(decay[species] / (diffusion[species] * growth) * skin.pixel_volumes)
            table[key] = laplacian_of(np.clip(kron_reduction(screened.tocsr(), skin.cores, N), 0, None))
        return table[key]
    volumes = whole_volumes(skin)
    reduced = Reduced(stiffness, volumes, np.diag(volumes), np.eye(N), np.eye(N))
    reduced.without_reactions = laplacian_of(skin.cached("kron_tilted", lambda: kron_reduction(skin.tilted, skin.cores, N)))
    return reduced


def model_escape(skin, context):
    """6. Narrow-escape / dumbbell rates: slowest relaxation rate lambda of the isolated pair (i, j) with no-flux
    walls, G_ij = lambda / (1/V_i + 1/V_j)."""
    adjacency = -skin.tilted.copy()
    adjacency.setdiag(0); adjacency.eliminate_zeros()
    conductances = np.zeros((N, N))
    for first, second in np.argwhere(np.triu(skin.neighbours)):
        nodes = np.nonzero((skin.cells == first) | (skin.cells == second))[0]
        block = adjacency[nodes][:, nodes]
        laplacian = sparse.diags(np.asarray(block.sum(axis=1)).ravel()) - block
        mass = sparse.diags(skin.pixel_volumes[nodes])
        values = sparse_linalg.eigsh(laplacian.tocsc(), k=2, M=mass, sigma=-1e-6, which="LM", return_eigenvectors=False)
        conductances[first, second] = conductances[second, first] = values.max() / (1 / skin.volumes[first] + 1 / skin.volumes[second])
    return from_conductances(conductances, whole_volumes(skin))


def model_landscape(skin, context):
    """7. Localisation landscape u of the thickness-weighted operator (Liouville form): coupling of two scales
    proportional to the height of the pass (largest u) on their common border."""
    p = context["parameters"]
    screening = p["cv"] / (p["Dv"] * context["sigma_2d"]) * drd.rd_length_per_grid_unit(p) ** 2
    root = np.sqrt(skin.thickness.ravel())
    solution = sparse_linalg.spsolve((skin.tilted + screening * sparse.diags(skin.pixel_volumes)).tocsc(), skin.pixel_volumes / root)
    landscape = (root * solution).reshape(skin.thickness.shape)
    cells = skin.cells.reshape(skin.thickness.shape)
    passes = np.zeros((N, N))
    for a, b, la, lb in ((cells[:, :-1], cells[:, 1:], landscape[:, :-1], landscape[:, 1:]),
                         (cells[:-1], cells[1:], landscape[:-1], landscape[1:])):
        border = a != b
        np.maximum.at(passes, (a[border], b[border]), np.minimum(la, lb)[border])
    passes = np.maximum(passes, passes.T) * skin.neighbours
    return from_conductances(passes * context["landscape_unit"], whole_volumes(skin))


def solve_clamped_3d(skin, tolerance=1e-7):
    """Harmonic functions of the 3D operator (cores clamped through the whole thickness): (nodes, 64) on the GPU."""
    stiffness, _ = skin.operators_3d
    n_layers = skin.points.shape[0]
    labels = np.tile(skin.cores, n_layers)
    gpu = cp.sparse if hasattr(cp, "sparse") else None
    import cupyx.scipy.sparse as gpu_sparse
    k = gpu_sparse.csr_matrix(stiffness)
    free = cp.asarray(labels < 0)[:, None]
    phi = cp.zeros((len(labels), N))
    clamped = np.nonzero(labels >= 0)[0]
    phi[cp.asarray(clamped), cp.asarray(labels[clamped])] = 1.0
    inverse = 1.0 / cp.asarray(stiffness.diagonal())[:, None]
    residual = -(k @ phi) * free
    z = inverse * residual
    direction = z.copy()
    rho = (residual * z).sum(0)
    limit = tolerance ** 2 * rho
    for iteration in range(5000):
        image = (k @ direction) * free
        step = rho / (direction * image).sum(0)
        phi += step * direction
        residual -= step * image
        z = inverse * residual
        new = (residual * z).sum(0)
        if iteration % 20 == 0 and bool((new <= limit).all()):
            break
        direction = z + (new / rho) * direction
        rho = new
    effective = cp.asnumpy(phi.T @ (k @ phi))
    return phi, (effective + effective.T) / 2


def model_kron_3d(skin, context):
    """3D version of the conductances: same clamped-core definition, full 3D operator, no thin-layer assumption."""
    def build():
        _, effective = solve_clamped_3d(skin)
        conductances = -effective
        np.fill_diagonal(conductances, 0)
        return np.clip(conductances, 0, None)
    return from_conductances(skin.cached("kron_3d", build), whole_volumes(skin))


def model_inferred(skin, context):
    """C1. Couplings inferred from 3D diffusion: matrix logarithm of the 64 x 64 transfer matrix between scales,
    at the lag where a scale has kept a fraction of about 1/e of its material. Best static one-value-per-scale couplings."""
    def build():
        stiffness, mass = skin.operators_3d
        cells = np.tile(skin.cells, skin.points.shape[0])
        initial = (cells[:, None] == np.arange(N)[None]).astype(float)
        volumes = np.bincount(cells, weights=mass, minlength=N)
        rate = context["lag_rate"]
        last = fem3d.simulate_tracers((stiffness, mass), initial, rate, context["lag_steps"], context["lag_steps"],
                                      skin.points.shape[0], harmonic_basis(skin), 1e-6)[-1]
        transferred = np.stack([np.bincount(cells, weights=mass * last[:, j], minlength=N) for j in range(N)], axis=1)
        transferred = (transferred + transferred.T) / 2                      # V_i T_ij, symmetric up to solver tolerance
        root = np.sqrt(volumes)
        values, vectors = np.linalg.eigh(transferred / np.outer(root, root))
        # backward Euler: transfer = (1 + rate lambda)^(-steps)
        rates = (np.clip(values, 1e-12, 1) ** (-1 / context["lag_steps"]) - 1) / rate
        generator = (vectors * rates) @ vectors.T * np.outer(root, root)     # equals the effective stiffness
        conductances = -generator
        np.fill_diagonal(conductances, 0)
        return conductances * 1.0, volumes, np.exp(np.mean(np.log(np.diag(transferred) / volumes)))
    conductances, volumes, kept = skin.cached("inferred", build)
    skin.kept_fraction = kept
    return from_conductances(conductances, whole_volumes(skin))


# =============================================================================================
# Models with structure inside the scales
# =============================================================================================
def model_shells(skin, context):
    """4. Nested shells (MINC): inner core, outer core, ring, border; exchange from a Kron reduction onto
    a thin representative band in the middle of every shell."""
    xy = np.stack(np.meshgrid(skin.x, skin.y), axis=-1).reshape(-1, 2)
    distances, nearest = cKDTree(rd.lattice_centres()).query(xy, k=2)
    to_border = (distances[:, 1] ** 2 - distances[:, 0] ** 2) / (2 * rd.SCALE_SPACING)
    d = distances[:, 0]
    split = CORE_RADIUS / np.sqrt(2)
    outer = np.clip((d - CORE_RADIUS) / np.maximum(d - CORE_RADIUS + to_border, 1e-9), 0, 1)   # 0 at the core, 1 at the border
    shell = np.where(d < split, 0, np.where(d < CORE_RADIUS, 1, np.where(outer < 0.5, 2, 3)))
    representative = np.select([shell == 0, shell == 1, shell == 2], [d < split / 2, np.abs(d - (split + CORE_RADIUS) / 2) < 5.0,
                                                                      np.abs(outer - 0.25) < 0.07], np.abs(outer - 0.75) < 0.07)
    compartment = 4 * skin.cells + shell
    labels = np.where(representative, compartment, -1)
    conductances = np.clip(kron_reduction(skin.tilted, labels, 4 * N), 0, None)
    volumes = np.bincount(compartment, weights=skin.pixel_volumes, minlength=4 * N)
    membership = np.repeat(np.eye(N), 4, axis=1)                                                 # (64, 256)
    is_core = np.tile([1, 1, 0, 0], N)
    readout = membership * volumes * is_core
    return Reduced(laplacian_of(conductances), volumes, membership * volumes, readout / readout.sum(axis=1, keepdims=True), membership.T)


def galerkin_2d(skin, basis):
    """Galerkin reduction of the 2D operator on an arbitrary pixel basis (pixels, m)."""
    mass = basis.T @ (skin.pixel_volumes[:, None] * basis)
    stiffness = basis.T @ (skin.tilted @ basis)
    cells = skin.cell_indicator()
    weighted = skin.pixel_volumes[:, None] * basis
    lift = np.linalg.solve(mass, weighted.T @ cells.toarray())
    return Reduced(stiffness, mass, cells.T @ weighted, skin.core_average() @ basis, lift, basis=basis,
                   node_mass=skin.pixel_volumes[None, None])


def harmonic_basis(skin):
    return skin.cached("harmonic", lambda: drd.conductance_matrix(skin.tilted, skin.cores, N, return_basis=True)[3])


def model_memory(skin, context):
    """5. Couplings with memory: harmonic functions plus the 192 slowest modes of the region between the cores
    (Craig-Bampton; equivalent to a Dirichlet-to-Neumann map with 192 exponential memory terms)."""
    free = np.nonzero(skin.cores < 0)[0]
    _, modes = sparse_linalg.eigsh(skin.tilted[free][:, free].tocsc(), k=192, M=sparse.diags(skin.pixel_volumes[free]).tocsc(),
                                   sigma=0, which="LM")
    basis = np.zeros((len(skin.cores), N + modes.shape[1]))
    basis[:, :N] = harmonic_basis(skin)
    basis[free, N:] = modes / np.abs(modes).max(axis=0)
    return galerkin_2d(skin, basis)


def local_lateral_modes(skin, n_modes):
    """For every scale: harmonic function x the n slowest no-flux diffusion modes of its neighbourhood."""
    phi = harmonic_basis(skin)
    adjacency = -skin.tilted.copy()
    adjacency.setdiag(0); adjacency.eliminate_zeros()
    basis = np.zeros((phi.shape[0], N * n_modes))
    for scale in range(N):
        nodes = np.nonzero(phi[:, scale] > 1e-3)[0]
        block = adjacency[nodes][:, nodes]
        laplacian = (sparse.diags(np.asarray(block.sum(axis=1)).ravel()) - block).tocsc()
        _, modes = sparse_linalg.eigsh(laplacian, k=n_modes, M=sparse.diags(skin.pixel_volumes[nodes]).tocsc(), sigma=-1e-6, which="LM")
        basis[nodes, scale * n_modes:(scale + 1) * n_modes] = phi[nodes, scale][:, None] * modes / np.abs(modes).max(axis=0)
    return basis


def galerkin_3d(skin, layer_bases, vertical=None, pixel_basis=None):
    """Galerkin reduction of the 3D operator. layer_bases: (layers, pixels, m) float32 array."""
    stiffness, mass = skin.operators_3d
    import cupyx.scipy.sparse as gpu_sparse
    n_layers, n_pixels, m = layer_bases.shape
    flat = layer_bases.reshape(-1, m)
    k = gpu_sparse.csr_matrix(stiffness)
    weights = cp.asarray(mass)[:, None]
    reduced_k, reduced_m = np.zeros((m, m)), np.zeros((m, m))
    block = 128
    full = cp.asarray(flat, dtype=cp.float32)
    for start in range(0, m, block):
        piece = cp.asarray(flat[:, start:start + block], dtype=cp.float64)
        image, weighted = (k @ piece).astype(cp.float32), (weights * piece).astype(cp.float32)
        reduced_k[:, start:start + block] = cp.asnumpy(full.T @ image)
        reduced_m[:, start:start + block] = cp.asnumpy(full.T @ weighted)
    reduced_k, reduced_m = (reduced_k + reduced_k.T) / 2, (reduced_m + reduced_m.T) / 2
    reduced_m += 1e-5 * np.diag(np.diag(reduced_m))                                             # nearly dependent functions
    cells = np.tile(skin.cells, n_layers)
    aggregate = cp.zeros((N, m))
    for scale in range(N):
        rows = cp.asarray(np.nonzero(cells == scale)[0])
        aggregate[scale] = (full[rows].astype(cp.float64) * weights[rows]).sum(0)
    aggregate = cp.asnumpy(aggregate)
    readout = skin.core_average() @ layer_bases.mean(axis=0).astype(float)
    lift = np.linalg.solve(reduced_m, aggregate.T)
    node_mass = mass.reshape(1, n_layers, n_pixels)
    del full
    cp.get_default_memory_pool().free_all_blocks()
    return Reduced(reduced_k, reduced_m, aggregate, readout, lift, basis=pixel_basis if vertical is not None else layer_bases,
                   layers=vertical, node_mass=node_mass)


def model_spectral(skin, context):
    """8. Spectral multiscale basis (GMsFEM): 10 lateral modes per scale x {constant, linear} in depth, 3D operator."""
    lateral = local_lateral_modes(skin, 10).astype(np.float32)
    n_layers = skin.points.shape[0]
    vertical = np.stack([np.ones(n_layers), np.linspace(-1, 1, n_layers)])
    layer_bases = np.concatenate([vertical[0][:, None, None] * lateral[None], vertical[1][:, None, None] * lateral[None]], axis=2).astype(np.float32)
    return galerkin_3d(skin, layer_bases, vertical=vertical, pixel_basis=lateral)


PATCH = np.linspace(-0.75, 0.75, 37) * rd.SCALE_SPACING


def extract_snapshot_modes(skin, snapshots, n_modes=12):
    """9. Pooled POD of patches around all whole scales. snapshots: list of (3, layers, ny, nx) fields.
    Returns modes (n_modes, layers, 37, 37) as functions of position relative to the scale centre."""
    from scipy.interpolate import RegularGridInterpolator
    inside = [c for c in skin.centres if skin.x[0] - PATCH[0] <= c[0] <= skin.x[-1] - PATCH[-1] and skin.y[0] - PATCH[0] <= c[1] <= skin.y[-1] - PATCH[-1]]
    offsets_y, offsets_x = np.meshgrid(PATCH, PATCH, indexing="ij")
    rows = []
    for fields in snapshots:
        for k in range(3):
            values = np.moveaxis(fields[k], 0, -1) / fields[k].std()
            interpolate = RegularGridInterpolator((skin.y, skin.x), values)
            rows += [np.moveaxis(interpolate(np.stack([c[1] + offsets_y, c[0] + offsets_x], axis=-1)), -1, 0).ravel() for c in inside]
    rows = np.array(rows, dtype=np.float32)
    rows -= rows.mean(axis=1, keepdims=True)                                                     # the constant is always kept
    _, singular, modes = dense_linalg.svd(rows, full_matrices=False)
    energy = (singular[:n_modes - 1] ** 2).sum() / (singular ** 2).sum()
    modes = np.concatenate([np.ones((1, modes.shape[1])), modes[:n_modes - 1] / np.abs(modes[:n_modes - 1]).max(axis=1, keepdims=True)])
    return modes.reshape(n_modes, -1, len(PATCH), len(PATCH)), energy


def model_snapshots(skin, context):
    """9. Snapshot modes (POD) learned on Run A, localised by the harmonic functions, 3D operator."""
    from scipy.interpolate import RegularGridInterpolator
    modes = context["pod_modes"]
    n_modes, n_layers = modes.shape[:2]
    phi = harmonic_basis(skin)
    xy = np.stack(np.meshgrid(skin.x, skin.y), axis=-1).reshape(-1, 2)
    bases = np.zeros((n_layers, len(xy), N * n_modes), dtype=np.float32)
    interpolate = RegularGridInterpolator((PATCH, PATCH), np.moveaxis(modes, (2, 3), (0, 1)), bounds_error=False, fill_value=None)
    for scale in range(N):
        nodes = np.nonzero(phi[:, scale] > 1e-3)[0]
        relative = np.clip(xy[nodes] - skin.centres[scale], PATCH[0], PATCH[-1])
        values = interpolate(relative[:, ::-1])                                                   # (nodes, modes, layers)
        bases[:, nodes, scale * n_modes:(scale + 1) * n_modes] = np.moveaxis(values, 2, 0) * phi[nodes, scale][None, :, None]
    return galerkin_3d(skin, bases)


# =============================================================================================
# Full-field models (solved on the grid, no reduction to scales)
# =============================================================================================
class FullField:
    """Adapter for simulations on the pixel grid (2D) or the node grid (3D)."""

    def __init__(self, skin, operators, n_layers):
        self.skin, self.operators, self.n_layers = skin, operators, n_layers

    def tracer_fractions(self, source_sets, rates, n_steps):
        cells = np.tile(self.skin.cells, self.n_layers)
        mass = self.operators[1]
        initial = np.stack([np.isin(cells, s).astype(float) for s in source_sets], axis=1)
        results = []
        for rate in np.atleast_1d(rates):
            states = fem3d.simulate_tracers(self.operators, initial, rate, n_steps, 1, self.n_layers, harmonic_basis(self.skin), 1e-6)
            masses = np.array([[np.bincount(cells, weights=mass * state[:, t], minlength=N) for t in range(len(source_sets))] for state in states])
            results.append(masses / masses.sum(axis=-1, keepdims=True))
        return np.array(results)

    def simulate(self, initial_scales, parameters, sigmas, dt=1.0, save_times=()):
        """initial_scales: (3, 64) value on each scale cell (the same start as the reduced models)."""
        shape = (self.n_layers,) + self.skin.thickness.shape
        fields = {name: np.tile(initial_scales[k][self.skin.cells], self.n_layers).reshape(shape) for k, name in enumerate(drd.COMPONENTS)}
        average = self.skin.core_average()
        results = []
        for sigma in sigmas:
            final, self.snapshots = fem3d.simulate_rd(np.empty(shape + (3,)), fields, parameters, sigma, dt, save_times, self.operators,
                                                           coarse=harmonic_basis(self.skin))
            self.final = final
            results.append(np.stack([average @ final[k].mean(axis=0).ravel() for k in range(3)], axis=1))
        return np.array(results)


def field_thin_layer(skin, context):
    """1b. Thin-layer RD on the pixel grid with the generalised Fick-Jacobs diffusivity."""
    return FullField(skin, (skin.tilted, skin.pixel_volumes), 1)


def field_two_layers(skin, context):
    """3. Two-layer film: 3D finite elements with one element (two node layers) across the thickness."""
    return FullField(skin, skin.cached("two", lambda: fem3d.assemble(fem3d.with_layers(skin.points, 2))), 2)


def field_3d(skin, context):
    """C2. Our own conservative 3D solver."""
    return FullField(skin, skin.operators_3d, skin.points.shape[0])


MODELS = {
    "U: uniform (no geometry)": model_u,
    "G: flat conductances (nb 02)": model_flat,
    "1a: Fick-Jacobs, per scale": model_fick_jacobs,
    "1b: Fick-Jacobs, pixel grid": field_thin_layer,
    "2: reactive conductances": model_reactive,
    "3: two-layer film": field_two_layers,
    "4: nested shells": model_shells,
    "5: memory": model_memory,
    "6: escape rates": model_escape,
    "7: landscape": model_landscape,
    "8: spectral basis": model_spectral,
    "9: snapshot modes": model_snapshots,
    "K3: 3D conductances": model_kron_3d,
    "C1: inferred from 3D": model_inferred,
    "C2: own 3D solver": field_3d,
}


# =============================================================================================
# 10 and 11: predictors that start from the Run A result
# =============================================================================================
def adjoint_prediction(reduced_a, reduced_skins, initial_scales, parameters, sigma, step=0.01):
    """10. Linear response: derivative of Model 1a's final Run A state with respect to every border conductance and
    scale volume (finite differences), applied to each skin's actual changes."""
    stiffness, volumes = reduced_a.stiffness, reduced_a.mass
    pairs = np.argwhere(np.triu(-stiffness * (stiffness < 0)) > 1e-3 * np.abs(stiffness).max())
    run = lambda g, v: from_conductances(g, v).simulate(initial_scales, parameters, [sigma])[0]
    conductances = -stiffness.copy(); np.fill_diagonal(conductances, 0)
    base = run(conductances, volumes)
    derivatives_g, derivatives_v = [], []
    for i, j in pairs:
        changed = conductances.copy(); changed[i, j] *= 1 + step; changed[j, i] = changed[i, j]
        derivatives_g.append((run(changed, volumes) - base) / step)
    for i in range(N):
        changed = volumes.copy(); changed[i] *= 1 + step
        derivatives_v.append((run(conductances, changed) - base) / step)
    derivatives_g, derivatives_v = np.array(derivatives_g), np.array(derivatives_v)
    predictions = []
    for reduced in reduced_skins:
        change_g = np.array([-reduced.stiffness[i, j] / conductances[i, j] - 1 for i, j in pairs])
        predictions.append(base + np.tensordot(change_g, derivatives_g, 1) + np.tensordot(reduced.mass / volumes - 1, derivatives_v, 1))
    return base, predictions


def ising_run(bonds, field, b, j, h, beta=4.0, n_iterations=400):
    """Mean-field relaxation of the Lenz-Ising model of Ibrahimi et al. 2025: E = -B sum s - J1 sum g_ij s_i s_j, plus
    a memory term -H sum z_i s_i of the juvenile state z."""
    spins = np.tanh(field)
    for _ in range(n_iterations):
        spins = 0.8 * spins + 0.2 * np.tanh(beta * (b + j * (bonds @ spins) + h * field))
    return spins


def ising_prediction(conductances_a, conductances_skins, initial_scales, states_a, volumes_a, volumes_skins):
    """11. Spins with bonds proportional to coupling rates G_ij / sqrt(V_i V_j). (B, J1, H) fitted on Run A only."""
    bond = lambda g, v: g / np.sqrt(np.outer(v, v))
    unit = bond(conductances_a, volumes_a)[conductances_a > 0.1 * conductances_a.max()].mean()
    field = initial_scales[1] - initial_scales[0]
    field = (field - field.mean()) / field.std()
    target = np.where(rd.is_green(states_a), 1.0, -1.0)
    best = min(((np.mean(np.sign(ising_run(bond(conductances_a, volumes_a) / unit, field, b, -j, h)) != target), b, -j, h)
                for b in np.linspace(-1, 0.5, 13) for j in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0) for h in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)))
    green, black = states_a[target > 0].mean(axis=0), states_a[target < 0].mean(axis=0)
    to_states = lambda s: black + (s[:, None] + 1) / 2 * (green - black)
    run = lambda g, v: to_states(ising_run(bond(g, v) / unit, field, *best[1:]))
    return run(conductances_a, volumes_a), [run(g, v) for g, v in zip(conductances_skins, volumes_skins)], best
