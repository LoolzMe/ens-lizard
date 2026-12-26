"""
Fast implicit solver for a 3D layer (GPU, CuPy). Several starts on the same skin run at once.

        M dc/dt = -D s(t) K c + M (production(c) - decay c)            c = (u, v, w),  M: volumes of the nodes,  K: finite-element stiffness

Time      second order (BDF2, variable steps), w, then u, then v with the newest values: the scheme of skin_to_model.simulate.
Systems   (M + a K) x = M b by conjugate gradients. The residual is computed in double precision, the correction in single precision, until the residual is
          `tolerance` times the right-hand side. K is applied to differences x_j - x_i, so a constant field stays exactly constant.
Preconditioner   an exact solve along every vertical column, plus the exact solution for a layer of constant thickness. The second part works on the sum over
          the layers; its eigenvectors are products of one matrix in x and one in y.
"""
import itertools

import numpy as np
import scipy.linalg

import drd_models as drd
import fast_rd

KERNELS = """
extern "C" __global__ void apply(const REAL* x, const float* k, const double* mass, REAL a, REAL* y) {        // y = mass x + a K x
  int n = blockIdx.x * blockDim.x + threadIdx.x; if (n >= LAYERS * PIXELS) return;
  const int offset[WIDTH] = {OFFSETS};
  const REAL* here = x + (long)n * STARTS; REAL sum[STARTS];
  for (int m = 0; m < STARTS; m++) sum[m] = 0;
  for (int o = 0; o < WIDTH; o++) { REAL rate = k[(long)o * LAYERS * PIXELS + n]; if (rate == 0) continue;
    const REAL* there = x + (long)(n + offset[o]) * STARTS;
    for (int m = 0; m < STARTS; m++) sum[m] += rate * (there[m] - here[m]); }
  for (int m = 0; m < STARTS; m++) y[(long)n * STARTS + m] = (REAL)mass[n] * here[m] + a * sum[m]; }

extern "C" __global__ void columns(const float* r, const float* inverse, const float* flat, float* z) {      // z = flat + inverse r in every column
  int p = blockIdx.x * blockDim.x + threadIdx.x; if (p >= PIXELS) return;
  for (int i = 0; i < LAYERS; i++) for (int m = 0; m < STARTS; m++) {
    float sum = flat[(long)m * PIXELS + p];
    for (int j = 0; j < LAYERS; j++) sum += inverse[(long)(i * LAYERS + j) * PIXELS + p] * r[((long)j * PIXELS + p) * STARTS + m];
    z[((long)i * PIXELS + p) * STARTS + m] = sum; } }
"""


def add(x, y, factor):
    """x + factor y. Fused by CuPy into one GPU call instead of two."""
    return x + factor * y


def waves(n, spacing):
    """Eigenvalues and eigenvectors of -d2/dx2 on n nodes with no flux at the ends (linear elements, lumped mass)."""
    mass = np.full(n, spacing)
    mass[[0, -1]] /= 2
    stiffness = (np.diag(np.r_[1, np.full(n - 2, 2), 1]) - np.eye(n, k=1) - np.eye(n, k=-1)) / spacing
    return scipy.linalg.eigh(stiffness, np.diag(mass))


class Layer3D:
    """points (layers, ny, nx, 3): the grid; stiffness, mass: fem3d.assemble(points); starts: number of simulations that run side by side.
    diffusivity: typical value of the slope correction. It is used in the preconditioner only, so it changes the speed, not the result."""

    def __init__(self, points, stiffness, mass, starts=1, diffusivity=0.8):
        import cupy as cp
        (layers, ny, nx, _), (x, y) = points.shape, drd.grid_axes(points)
        self.cp, self.layers, self.ny, self.nx, self.starts, self.n, self.iterations = cp, layers, ny, nx, starts, stiffness.shape[0], 0
        self.add = cp.fuse(add)
        pixels, stiffness = ny * nx, stiffness.tocsr()
        offsets = [i * pixels + j * nx + k for i, j, k in itertools.product((-1, 0, 1), repeat=3) if (i, j, k) != (0, 0, 0)]
        table = np.zeros((len(offsets), self.n))
        for row, offset in zip(table, offsets):
            row[max(-offset, 0):self.n - max(offset, 0)] = stiffness.diagonal(offset)
        if not np.isclose(np.abs(table).sum() + stiffness.diagonal().sum(), abs(stiffness).sum()):
            raise ValueError("the operator couples nodes that are not neighbours on the grid")
        self.table, self.mass = cp.asarray(table, dtype=cp.float32), cp.asarray(mass, dtype=cp.float64)
        source = KERNELS
        for name, value in dict(OFFSETS=", ".join(map(str, offsets)), WIDTH=len(offsets), LAYERS=layers, PIXELS=pixels, STARTS=starts).items():
            source = source.replace(name, str(value))
        self.apply_kernel = {real: cp.RawKernel(source.replace("REAL", name), "apply") for real, name in ((cp.float32, "float"), (cp.float64, "double"))}
        self.column_kernel = cp.RawKernel(source.replace("REAL", "float"), "columns")
        values_x, x_waves = waves(nx, x[1] - x[0])
        values_y, y_waves = waves(ny, y[1] - y[0])
        self.x_waves, self.y_waves = cp.asarray(x_waves, dtype=cp.float32), cp.asarray(y_waves, dtype=cp.float32)
        self.symbol = cp.asarray(diffusivity * (values_y[:, None] + values_x), dtype=cp.float32)
        self.scale = cp.asarray(1 / np.sqrt(drd.thickness_map(points)), dtype=cp.float32)
        blocks = np.zeros((pixels, layers, layers))                                                  # couplings inside every vertical column
        for distance in range(layers):
            for layer, value in enumerate(stiffness.diagonal(distance * pixels).reshape(-1, pixels)):
                blocks[:, layer, layer + distance] = blocks[:, layer + distance, layer] = value
        self.blocks, self.block_mass, self.inverses = cp.asarray(blocks), self.mass.reshape(layers, pixels).T, {}

    def apply(self, x, a):
        y = self.cp.empty_like(x)
        self.apply_kernel[x.dtype.type]((self.n // 128 + 1,), (128,), (x, self.table, self.mass, x.dtype.type(a), y))
        return y

    def precondition(self, r, a):
        """Approximate solution of (M + a K) z = r. The inverses are computed for the nearest a on a grid with steps of 5% and kept."""
        cp, level = self.cp, int(round(np.log(a) / 0.05))
        if level not in self.inverses:
            if len(self.inverses) > 12:
                self.inverses.clear()
            near, index = np.exp(level * 0.05), cp.arange(self.layers)
            matrix = near * self.blocks
            matrix[:, index, index] += self.block_mass
            self.inverses[level] = cp.ascontiguousarray(cp.linalg.inv(matrix).astype(cp.float32).transpose(1, 2, 0)), 1 / (1 + cp.float32(near) * self.symbol)
        inverse, flat_inverse = self.inverses[level]
        flat = r.reshape(self.layers, -1, self.starts).sum(0).T.reshape(self.starts, self.ny, self.nx) * self.scale
        flat = self.y_waves @ ((self.y_waves.T @ flat @ self.x_waves) * flat_inverse) @ self.x_waves.T
        z = cp.empty_like(r)
        self.column_kernel((self.ny * self.nx // 128 + 1,), (128,), (r, inverse, cp.ascontiguousarray(flat * self.scale), z))
        return z

    def solve(self, b, a, x, tolerance):
        """(M + a K) x = M b, x: first guess, all (nodes, starts)."""
        cp = self.cp
        right = self.mass[:, None] * b
        goal = tolerance ** 2 * float(cp.vdot(right, b))
        for _ in range(4):                                                                            # normally one round of corrections; the next one confirms it
            r = (right - self.apply(x, a)).astype(cp.float32)
            z = self.precondition(r, a)
            rho = cp.vdot(r, z)
            if float(rho) <= goal:
                return x
            change, direction = cp.zeros_like(r), z
            for k in range(1, 401):
                image = self.apply(direction, a)
                step = rho / cp.vdot(direction, image)
                change, r = self.add(change, direction, step), self.add(r, image, -step)
                z = self.precondition(r, a)
                rho, before = cp.vdot(r, z), rho
                if k % 2 == 0 and float(rho) <= 0.25 * goal:
                    break
                direction = self.add(z, direction, rho / before)
            self.iterations += k
            x = x + change
        raise RuntimeError("the linear solver did not converge")

    def simulate(self, start, parameters, steps, sigma=fast_rd.SIGMA_FLAT, tolerance=1e-6):
        """start (nodes, 3, starts), or (nodes, 3) for a single one; steps in days, for example skin_to_model.time_steps(parameters).
        Returns the state on the last day, (nodes, 3, starts)."""
        cp, p, day = self.cp, parameters, parameters["gdt"]
        decay, diffusion = (p["cu"], p["cv"], p["cw"]), drd.diffusion_coefficients(p) * sigma / drd.rd_length_per_grid_unit(p) ** 2

        def system(k, history, produced, lead, dt, time, guess):
            damping = lead + dt * decay[k]
            return self.solve((history[k] + dt * produced) / damping, dt * diffusion[k] * float(drd.coupling_growth_factor(time, p)) / damping, guess[k], tolerance)

        def advance(history, expected, lead, dt, time):
            u, v, _ = expected
            w = system(2, history, cp.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"]), lead, dt, time, expected)
            u = system(0, history, cp.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"]), lead, dt, time, expected)
            v = system(1, history, cp.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"]), lead, dt, time, expected)
            return [u, v, w]
        start = np.asarray(start, float).reshape(self.n, 3, self.starts)
        c = [cp.asarray(np.ascontiguousarray(start[:, k])) for k in range(3)]
        time, small, old = p["initTime"], steps[0] / 8, c
        for _ in range(8):                                                                            # first step: eight small first-order steps
            time += small
            c = advance(c, c, 1.0, small * day, time)
        for last, step in zip(steps[:-1], steps[1:]):
            r, time = step / last, time + step
            history = [(1 + r) * new - r * r / (1 + r) * before for new, before in zip(c, old)]
            expected = [(1 + r) * new - r * before for new, before in zip(c, old)]
            old, c = c, advance(history, expected, (1 + 2 * r) / (1 + r), step * day, time)
        return np.stack([cp.asnumpy(x) for x in c], axis=1)
