"""
Fast batched reaction-diffusion solver on structured skins (GPU, CuPy), 2D thin layer or full 3D.

Same equations and the same time splitting as fem3d.simulate_rd:
        M (1 + dt q decay) c_new + dt q s(t) sigma D / l^2 K c_new = M (c + dt q production(c))
but with two additions:
  * many simulations on the same skin run at once (last axis = member of the batch),
  * a preconditioner that inverts the constant-thickness operator exactly with a fast cosine transform (after the
    scaling c -> sqrt(h) c), plus, in 3D, an exact solve along every vertical column. It changes the number of
    iterations only: the equations are still solved to the requested tolerance with the true operator.

sigma = 0.727 is the diffusion strength of the authors' executable measured on FLAT slabs, where the exact solution is
known and where it does not depend on the grid (notebook 04, section 1). It is not fitted to any pattern.
"""
import numpy as np

import drd_models as drd

SIGMA_FLAT = 0.727


class Solver:
    """Preconditioned CG for (M + a_k K) x_k = M b_k, several columns at once."""

    def __init__(self, stiffness, mass, shape, spacing, thickness, mean_diffusivity=0.8):
        """shape = (layers, ny, nx); spacing = (dy, dx); thickness (ny, nx) of the layer (any positive scaling field)."""
        import cupy as cp
        import cupyx.scipy.fft as gpu_fft
        import cupyx.scipy.sparse as gpu_sparse
        self.cp, self.fft = cp, gpu_fft
        self.layers, self.ny, self.nx = shape
        pixels = self.ny * self.nx
        self.K = gpu_sparse.csr_matrix(stiffness.astype(np.float64))
        self.M = cp.asarray(mass)[:, None]
        area = spacing[0] * spacing[1]
        kx = 2 * (1 - np.cos(np.pi * np.arange(self.nx) / self.nx)) / spacing[1] ** 2
        ky = 2 * (1 - np.cos(np.pi * np.arange(self.ny) / self.ny)) / spacing[0] ** 2
        self.symbol = cp.asarray(mean_diffusivity * (ky[:, None] + kx[None]))[:, :, None]
        self.scale = cp.asarray(1.0 / np.sqrt(thickness * area))[:, :, None]
        self.columns = None
        if self.layers > 1:
            blocks = np.zeros((pixels, self.layers, self.layers))
            for offset in range(self.layers):
                diagonal = stiffness.diagonal(offset * pixels).reshape(-1, pixels)
                for layer in range(self.layers - offset):
                    blocks[:, layer, layer + offset] = blocks[:, layer + offset, layer] = diagonal[layer]
            self.columns = cp.asarray(blocks)
            self.column_mass = cp.asarray(mass).reshape(self.layers, pixels).T
        self.cache, self.iterations = {}, 0

    def _column_inverse(self, a):
        key = int(round(np.log(a) / 0.05))
        if key not in self.cache:
            if len(self.cache) > 12:
                self.cache.clear()
            matrix = np.exp(key * 0.05) * self.columns
            index = self.cp.arange(self.layers)
            matrix[:, index, index] += self.column_mass
            self.cache[key] = self.cp.linalg.inv(matrix)
        return self.cache[key]

    def _precondition(self, residual, a, a_first):
        cp = self.cp
        columns = residual.shape[1]
        stacked = residual.reshape(self.layers, self.ny * self.nx, columns)
        lateral = stacked.sum(0).reshape(self.ny, self.nx, columns) * self.scale
        transform = self.fft.dctn(lateral, axes=(0, 1), norm="ortho") / (1.0 + a[None, None] * self.symbol)
        lateral = (self.fft.idctn(transform, axes=(0, 1), norm="ortho") * self.scale).reshape(1, -1, columns)
        if self.layers == 1:
            return lateral.reshape(residual.shape)
        local = cp.matmul(self._column_inverse(a_first), stacked.transpose(1, 0, 2)).transpose(1, 0, 2)
        return (local + lateral).reshape(residual.shape)

    def solve(self, coefficients, values, guess, tolerance=1e-7, max_iterations=500):
        """One coefficient per column; for 3D all coefficients of one call must be equal within 5%."""
        cp = self.cp
        coefficients = np.broadcast_to(np.asarray(coefficients, float), (values.shape[1],))
        a, a_first = cp.asarray(coefficients), float(coefficients[0])
        apply = lambda vector: self.M * vector + a[None] * (self.K @ vector)
        right = self.M * values
        x = guess.copy()
        residual = right - apply(x)
        z = self._precondition(residual, a, a_first)
        direction = z.copy()
        rho = (residual * z).sum(0)
        limit = tolerance ** 2 * cp.maximum((right * self._precondition(right, a, a_first)).sum(0), 1e-300)
        for iteration in range(max_iterations):
            if iteration % 2 == 0 and bool((rho <= limit).all()):
                break
            image = apply(direction)
            step = rho / cp.maximum((direction * image).sum(0), 1e-300)
            x += step * direction
            residual -= step * image
            z = self._precondition(residual, a, a_first)
            rho_new = (residual * z).sum(0)
            direction = z + (rho_new / cp.maximum(rho, 1e-300)) * direction
            rho = rho_new
        self.iterations += iteration
        return x


def production(xp, c, p):
    """Piecewise-linear production terms for c = (u, v, w) along axis 1 (nodes, 3, batch)."""
    u, v, w = c[:, 0], c[:, 1], c[:, 2]
    return xp.stack([xp.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"]),
                     xp.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"]),
                     xp.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"])], axis=1)


def time_grid(p, dt=1.0, start=None):
    """Number of steps, exact dt and start time."""
    start = p["initTime"] if start is None else start
    n_steps = int(round((p["finalTime"] - start) / dt))
    return n_steps, (p["finalTime"] - start) / n_steps, start


def simulate(solver, initial, p, sigma=SIGMA_FLAT, dt=1.0, start=None, hook=None, tolerance=1e-7, closure=None, modify=None):
    """Run a batch. closure(c, produced) -> produced may replace the production terms (mechanism-denial tests);
    modify(step, time, new) -> new may change the state after a step (interventions). initial: (nodes, 3) or (nodes, 3, batch). hook(step, time, old, produced, new) is called after every
    step with GPU arrays (nodes, 3, batch). Returns the final state as a GPU array (nodes, 3, batch)."""
    cp = solver.cp
    c = cp.asarray(initial, dtype=cp.float64)
    if c.ndim == 2:
        c = c[:, :, None]
    nodes, _, batch = c.shape
    q = p["gdt"]
    decay = np.array([p["cu"], p["cv"], p["cw"]])
    diffusion = drd.diffusion_coefficients(p) * sigma / drd.rd_length_per_grid_unit(p) ** 2
    n_steps, dt, start = time_grid(p, dt, start)
    damping = 1.0 / (1.0 + dt * q * decay)
    gpu_damping = cp.asarray(damping)[None, :, None]
    previous = c
    for step in range(n_steps):
        time = start + (step + 1) * dt
        growth = float(drd.coupling_growth_factor(time, p))
        produced = production(cp, c, p)
        if closure is not None:
            produced = closure(c, produced)
        explicit = (c + dt * q * produced) * gpu_damping
        rates = dt * q * growth * diffusion * damping
        guess = 2 * c - previous
        new = cp.empty_like(c)
        for group in ((0, 1), (2,)):                                      # u and v have nearly equal coefficients
            group = list(group)
            coefficients = np.repeat(rates[group], batch)
            solved = solver.solve(coefficients, explicit[:, group].reshape(nodes, -1), guess[:, group].reshape(nodes, -1), tolerance)
            new[:, group] = solved.reshape(nodes, len(group), batch)
        if modify is not None:
            new = modify(step, time, new)
        if hook is not None:
            hook(step, time, c, produced, new)
        previous, c = c, new
    return c


def skin_solver_2d(stiffness, pixel_volumes, x, y, thickness):
    """Solver for a thin-layer operator on the pixel grid."""
    return Solver(stiffness, pixel_volumes, (1, len(y), len(x)), (np.diff(y).mean(), np.diff(x).mean()), thickness)


def skin_solver_3d(stiffness, mass, points):
    """Solver for the 3D finite-element operator."""
    layers, ny, nx, _ = points.shape
    x, y = drd.grid_axes(points)
    return Solver(stiffness, mass, (layers, ny, nx), (np.diff(y).mean(), np.diff(x).mean()), drd.thickness_map(points))


def constant_per_cell(cells, values, layers=1):
    """Field that is constant on every cell: values (3, n_cells) -> (nodes, 3)."""
    return np.tile(values[:, cells].T, (layers, 1))
