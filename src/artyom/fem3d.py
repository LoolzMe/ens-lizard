"""
Our own 3D diffusion and reaction-diffusion solver on the curved skin grid (control C2 of PLAN_geometry_models.md).

Trilinear hexahedral finite elements on the nodes of grid_input.vtk, with lumped mass:
        M dc/dt = M R(c) - q s(t) tau D / l^2 K c
K is symmetric with zero row sums, so diffusion conserves mass exactly and the no-flux condition holds on the true
(slanted) surfaces. Units and time follow drd_models (q = gdt, s = growth factor, l = RD length per grid unit);
tau is the single unit factor, calibrated on pure-diffusion probes, never on colour patterns.
Needs CuPy for the GPU parts (run with the PAX GPU environment); assembly uses only numpy/scipy.
"""
import itertools

import numpy as np
import scipy.sparse as sparse

import drd_models as drd


def with_layers(points, n_layers):
    """Same skin with n_layers evenly spaced node layers between bottom and top (2 = two-layer film)."""
    fraction = np.linspace(0, 1, n_layers)[:, None, None, None]
    return points[0][None] + fraction * (points[-1] - points[0])[None]


def assemble(points, chunk=60000):
    """Stiffness matrix K (csr, grid units: length) and lumped mass M (volume per node) of trilinear hexahedra."""
    nz, ny, nx, _ = points.shape
    index = np.arange(nz * ny * nx).reshape(nz, ny, nx)
    corners = list(itertools.product((0, 1), repeat=3))                       # (k, j, i) offsets
    elements = np.stack([index[k:nz - 1 + k, j:ny - 1 + j, i:nx - 1 + i].ravel() for k, j, i in corners], axis=1)
    signs = 2.0 * np.array(corners) - 1.0
    gauss = np.array(list(itertools.product((-1, 1), repeat=3))) / np.sqrt(3)
    flat = points.reshape(-1, 3)
    n_nodes = len(flat)
    stiffness = sparse.csr_matrix((n_nodes, n_nodes))
    mass = np.zeros(n_nodes)
    for start in range(0, len(elements), chunk):
        element = elements[start:start + chunk]
        vertices = flat[element]                                              # (n, 8, 3)
        local = np.zeros((len(element), 8, 8))
        for point in gauss:
            terms = 1 + signs * point                                         # (8, 3)
            shape = terms.prod(axis=1) / 8
            gradient = np.stack([signs[:, a] * np.delete(terms, a, axis=1).prod(axis=1) / 8 for a in range(3)], axis=1)
            jacobian = np.einsum("va,nvx->nax", gradient, vertices)           # d x / d reference
            determinant = np.abs(np.linalg.det(jacobian))
            physical = np.linalg.solve(jacobian, np.broadcast_to(gradient.T, (len(element), 3, 8)))   # (n, 3, 8)
            local += np.einsum("nxa,nxb,n->nab", physical, physical, determinant)
            np.add.at(mass, element, shape[None] * determinant[:, None])
        rows, columns = np.repeat(element, 8, axis=1).ravel(), np.tile(element, (1, 8)).ravel()
        stiffness = stiffness + sparse.coo_matrix((local.ravel(), (rows, columns)), shape=(n_nodes, n_nodes)).tocsr()
    return stiffness, mass


class GpuDiffusion:
    """Implicit diffusion solves (M + a_k K) x_k = M b_k for several columns at once by preconditioned CG.

    Preconditioner (affects speed only): exact solve along every vertical column of nodes plus, if coarse (pixels, n)
    is given, a correction in the space spanned by those functions (constant in depth), which removes the slow modes."""

    def __init__(self, stiffness, mass, n_layers=1, coarse=None):
        import cupy as cp
        import cupyx.scipy.sparse as gpu_sparse
        self.cp, self.n_layers = cp, n_layers
        self.stiffness = gpu_sparse.csr_matrix(stiffness.astype(np.float64))
        self.mass = cp.asarray(mass)[:, None]
        pixels = len(mass) // n_layers
        self.column_stiffness = np.zeros((pixels, n_layers, n_layers))
        for offset in range(n_layers):
            diagonal = stiffness.diagonal(offset * pixels).reshape(-1, pixels)
            for layer in range(n_layers - offset):
                self.column_stiffness[:, layer, layer + offset] = self.column_stiffness[:, layer + offset, layer] = diagonal[layer]
        self.column_stiffness = cp.asarray(self.column_stiffness)
        self.column_mass = cp.asarray(mass).reshape(n_layers, pixels).T
        self.coarse = None
        if coarse is not None:
            self.coarse = cp.asarray(coarse)
            full = cp.tile(self.coarse, (n_layers, 1))
            self.coarse_stiffness, self.coarse_mass = full.T @ (self.stiffness @ full), full.T @ (self.mass * full)
        self.cache, self.iterations = {}, 0

    def preconditioner(self, coefficient):
        """Column inverses (pixels, layers, layers) and coarse inverse, reused while the coefficient is within 5%."""
        key = int(round(np.log(coefficient) / 0.05))
        if key not in self.cache:
            cp = self.cp
            if len(self.cache) > 12:
                self.cache.clear()
            a = np.exp(key * 0.05)
            columns = a * self.column_stiffness
            layers = cp.arange(self.n_layers)
            columns[:, layers, layers] += self.column_mass
            coarse = None if self.coarse is None else cp.linalg.inv(self.coarse_mass + a * self.coarse_stiffness)
            self.cache[key] = (cp.linalg.inv(columns), coarse)
        return self.cache[key]

    def solve(self, coefficients, values, guess, tolerance=1e-8):
        """values, guess: (n_nodes, n_columns); coefficients: a_k per column."""
        cp = self.cp
        coefficients = np.asarray(coefficients, float)
        a = cp.asarray(coefficients)[None]
        groups = [(np.nonzero(coefficients == value)[0], self.preconditioner(value)) for value in np.unique(coefficients)]
        apply = lambda vector: self.mass * vector + a * (self.stiffness @ vector)

        def precondition(residual):
            by_layer = residual.reshape(self.n_layers, -1, residual.shape[1])
            result = cp.empty_like(by_layer)
            for columns, (inverse, coarse_inverse) in groups:
                whole = len(columns) == residual.shape[1]
                part = by_layer if whole else by_layer[:, :, columns]
                solved = cp.matmul(inverse, part.transpose(1, 0, 2)).transpose(1, 0, 2)
                if coarse_inverse is not None:
                    solved = solved + (self.coarse @ (coarse_inverse @ (self.coarse.T @ part.sum(0))))[None]
                if whole:
                    result = solved
                else:
                    result[:, :, columns] = solved
            return result.reshape(residual.shape)
        right = self.mass * values
        x = guess.copy()
        residual = right - apply(x)
        z = precondition(residual)
        direction = z.copy()
        rho = (residual * z).sum(0)
        limit = tolerance ** 2 * (right * precondition(right)).sum(0)
        for iteration in range(2000):
            if iteration % 3 == 0 and bool((rho <= limit).all()):
                break
            image = apply(direction)
            step = rho / cp.maximum((direction * image).sum(0), 1e-300)
            x += step * direction
            residual -= step * image
            z = precondition(residual)
            rho_new = (residual * z).sum(0)
            direction = z + (rho_new / cp.maximum(rho, 1e-300)) * direction
            rho = rho_new
        self.iterations += iteration
        return x


def gpu_reactions(cp, c, p):
    """Same piecewise-linear reactions as drd_models.reaction_rates, for columns (u, v, w)."""
    u, v, w = c[:, 0], c[:, 1], c[:, 2]
    return cp.stack([cp.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"]) - p["cu"] * u,
                     cp.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"]) - p["cv"] * v,
                     cp.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"]) - p["cw"] * w], axis=1)


def simulate_rd(points, initial_fields, parameters, tau, dt=1.0, save_times=(), operators=None, tolerance=1e-6, coarse=None):
    """Full reaction-diffusion run (diffusion and decay backward Euler, production explicit).
    Returns (final (3, nz, ny, nx), {time: fields})."""
    stiffness, mass = operators or assemble(points)
    solver = GpuDiffusion(stiffness, mass, points.shape[0], coarse)
    cp = solver.cp
    c = cp.asarray(np.stack([initial_fields[name].ravel() for name in drd.COMPONENTS], axis=1))
    diffusion = drd.diffusion_coefficients(parameters) * tau / drd.rd_length_per_grid_unit(parameters) ** 2
    decay_rates = np.array([parameters["cu"], parameters["cv"], parameters["cw"]])
    decay = cp.asarray(decay_rates)[None]
    q, start, end = parameters["gdt"], parameters["initTime"], parameters["finalTime"]
    n_steps = int(round((end - start) / dt)); dt = (end - start) / n_steps
    save_steps = {int(round((time - start) / dt)): time for time in save_times}
    shape = (3,) + points.shape[:3]
    snapshots = {}
    previous = c
    for step in range(n_steps):
        growth = float(drd.coupling_growth_factor(start + (step + 1) * dt, parameters))
        # same splitting as the authors' solver: production explicit, decay and diffusion implicit
        explicit = (c + dt * q * (gpu_reactions(cp, c, parameters) + decay * c)) / (1 + dt * q * decay)
        rates = dt * q * growth * diffusion / (1 + dt * q * decay_rates)
        guess = 2 * c - previous
        new = cp.concatenate([solver.solve(rates[group], explicit[:, group], guess[:, group], tolerance)
                              for group in (slice(0, 2), slice(2, 3))], axis=1)     # u, v need far fewer iterations than w
        previous, c = c, new
        if step + 1 in save_steps:
            snapshots[save_steps[step + 1]] = cp.asnumpy(c).T.reshape(shape)
    return cp.asnumpy(c).T.reshape(shape), snapshots


def simulate_tracers(operators, initial, rate_per_step, n_steps, save_every, n_layers=1, coarse=None, tolerance=1e-8):
    """Pure diffusion of many tracers: (M + rate K) c_new = M c. initial: (n_nodes, n_tracers).
    Returns the list of saved states as numpy arrays (including the initial one)."""
    solver = GpuDiffusion(*operators, n_layers, coarse)
    cp = solver.cp
    c = cp.asarray(initial, dtype=float)
    saved = [cp.asnumpy(c)]
    for step in range(n_steps):
        c = solver.solve(np.full(c.shape[1], rate_per_step), c, c, tolerance)
        if (step + 1) % save_every == 0:
            saved.append(cp.asnumpy(c))
    return saved
