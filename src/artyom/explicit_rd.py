"""
One time stepper for every pixel, voxel and finite-element model of notebook 06 (GPU, CuPy).

        dc_i/dt = D s(t) sum_j a_ij (c_j - c_i) + production(c_i) - decay c_i          c = (u, v, w)

Method: Runge-Kutta-Legendre of order 2, RKL2 (Meyer, Balsara & Aslam, J. Comput. Phys. 257, 594, 2014). It is explicit, so there is no linear system
and no solver tolerance, and the operator a_ij may be non-symmetric (the authors' 2D scheme is). Explicit Euler is stable for dt < 2 / rho, where rho is
the largest diffusion rate on the grid; RKL2 with s stages is stable for dt < (s^2 + s - 2) / (2 rho), so its cost per unit time falls like 1 / s.

Two details against rounding errors: diffusion is computed from differences (c_j - c_i), so a constant field stays exactly constant, and the stages store
the change since the start of the step, not the field itself.
"""
import time as clock

import numpy as np
import scipy.sparse as sparse

NAMES = ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "cu", "cv", "cw", "maxF", "maxG", "maxH")
KERNEL = """
// change_new = mu change_1 + nu change_2 + dt f(c + change_1) + dt0 f(c);  the first stage only computes f(c) and dt f(c)
extern "C" __global__ void stage(const REAL* c, const REAL* change1, const REAL* change2, REAL* rate, REAL* out, const int* index, const REAL* a,
                                 const REAL* p, REAL mu, REAL nu, REAL dt, REAL dt0, REAL growth, int N, int W, int first) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
  REAL here[MM], base[MM], t[MM];
  for (int m = 0; m < MM; m++) { long at = (long)m * N + i; base[m] = c[at]; here[m] = first ? 0 : change1[at]; t[m] = 0; }
  for (int j = 0; j < W; j++) { long at = (long)j * N + i; int n = index[at]; if (n == i) break; REAL rate_ij = a[at];
    for (int m = 0; m < MM; m++) { long there = (long)m * N + n;
      REAL difference = c[there] - base[m]; if (!first) difference += change1[there] - here[m];
      t[m] += rate_ij * difference; } }
  for (int b = 0; b < MM; b += 3) {
    REAL u = base[b] + here[b], v = base[b + 1] + here[b + 1], w = base[b + 2] + here[b + 2];
    REAL F = p[0] * v + p[1] * w + p[2], G = p[3] * u + p[4] * w + p[5], H = p[6] * u + p[7] * v + p[8], f[3];
    F = F < 0 ? 0 : (F > p[12] ? p[12] : F); G = G < 0 ? 0 : (G > p[13] ? p[13] : G); H = H < 0 ? 0 : (H > p[14] ? p[14] : H);
    f[0] = p[15] * growth * t[b] + F - p[9] * u; f[1] = p[16] * growth * t[b + 1] + G - p[10] * v; f[2] = p[17] * growth * t[b + 2] + H - p[11] * w;
    for (int q = 0; q < 3; q++) { long at = (long)(b + q) * N + i;
      if (first) { rate[at] = f[q]; out[at] = dt * f[q]; }
      else out[at] = mu * here[b + q] + nu * change2[at] + dt * f[q] + dt0 * rate[at]; } } }
"""


def legendre_coefficients(s):
    """Rows (mu, nu, mu~, gamma~) and times c_j of the stages 1..s."""
    j = np.arange(2, s + 1)
    b = np.full(s + 1, 1 / 3)
    b[2:] = (j ** 2 + j - 2) / (2 * j * (j + 1))
    w1 = 4 / (s ** 2 + s - 2)
    rows, times = np.zeros((s + 1, 4)), np.zeros(s + 1)
    rows[1, 2] = b[1] * w1
    rows[j, 0], rows[j, 1] = (2 * j - 1) / j * b[j] / b[j - 1], -(j - 1) / j * b[j] / b[j - 2]
    rows[j, 2] = rows[j, 0] * w1
    rows[j, 3] = -(1 - b[j - 1]) * rows[j, 2]
    times[1], times[j] = b[1] * w1, (j ** 2 + j - 2) / (s ** 2 + s - 2)
    return rows, times


def stages_needed(dt_times_radius):
    """Smallest odd number of stages that is stable (odd: strongest damping at the end of the interval)."""
    s = int(np.ceil((np.sqrt(9 + 8 * dt_times_radius) - 1) / 2))
    return max(3, s + 1 - s % 2)


class Operator:
    """Exchange rates a_ij per unit diffusion constant, stored as fixed-width neighbour lists. matrix: any sparse matrix; its diagonal is ignored."""

    def __init__(self, matrix):
        matrix = sparse.csr_matrix(matrix, copy=True)
        matrix.setdiag(0)
        matrix.eliminate_zeros()
        self.n = matrix.shape[0]
        count = np.diff(matrix.indptr)
        self.width = max(int(count.max()), 1)
        row = np.repeat(np.arange(self.n), count)
        slot = np.arange(matrix.nnz) - matrix.indptr[row]
        self.index = np.tile(np.arange(self.n, dtype=np.int32), (self.width, 1))
        self.rates = np.zeros((self.width, self.n))
        self.index[slot, row], self.rates[slot, row] = matrix.indices, matrix.data
        self.largest_rate = float((self.rates.sum(0) + np.abs(self.rates).sum(0)).max())             # Gershgorin bound on the spectrum


def from_stiffness(stiffness, volumes):
    """Finite elements or finite volumes, M dc/dt = -K c with lumped M: a_ij = -K_ij / M_i."""
    return Operator(-sparse.diags(1 / volumes) @ stiffness)


class Stepper:
    def __init__(self, operator, diffusion, parameters, members=1, precision="double"):
        import cupy as cp
        self.cp, self.n, self.width, self.members = cp, operator.n, operator.width, members
        self.real = {"double": np.float64, "single": np.float32}[precision]
        source = KERNEL.replace("MM", str(3 * members)).replace("REAL", {"double": "double", "single": "float"}[precision])
        self.kernel = cp.RawKernel(source, "stage")
        self.index, self.rates = cp.asarray(operator.index), cp.asarray(operator.rates, dtype=self.real)
        self.parameters = cp.asarray([parameters[name] for name in NAMES] + list(np.asarray(diffusion, float)), dtype=self.real)
        self.radius = operator.largest_rate * float(np.max(diffusion)) + 0.2                        # 0.2: more than the fastest reaction rate
        self.table, self.stages = {}, 0

    def _stage(self, c, change1, change2, rate, out, coefficients, first=0):
        self.kernel((self.n // 256 + 1,), (256,), (c, change1, change2, rate, out, self.index, self.rates, self.parameters, *map(self.real, coefficients),
                                                   np.int32(self.n), np.int32(self.width), np.int32(first)))

    def evaluate(self, c, t, rate, spare, growth):
        """rate = dc/dt at time t."""
        self._stage(c, c, c, rate, spare, (0, 0, 0, 0, growth(t)), 1)
        self.stages += 1

    def step(self, c, t, dt, work, growth, known_rate=False):
        """One RKL2 step; work = (rate, three buffers). Returns the change of c; work[0] holds dc/dt at time t (computed here unless known_rate)."""
        s = stages_needed(dt * self.radius * max(growth(t), growth(t + dt)))
        if s not in self.table:
            self.table[s] = legendre_coefficients(s)
        rows, times = self.table[s]
        rate, buffers = work[0], work[1:]
        if known_rate:
            self.cp.multiply(rate, self.real(dt * rows[1, 2]), out=buffers[0])
        else:
            self._stage(c, c, c, rate, buffers[0], (0, 0, dt * rows[1, 2], 0, growth(t)), 1)
        buffers[2].fill(0)
        for j in range(2, s + 1):                                                                   # change_j from change_(j-1) and change_(j-2)
            self._stage(c, buffers[(j - 2) % 3], buffers[j % 3], rate, buffers[(j - 1) % 3],
                        (rows[j, 0], rows[j, 1], dt * rows[j, 2], dt * rows[j, 3], growth(t + times[j - 1] * dt)))
        self.stages += s - known_rate
        return buffers[(s - 1) % 3]

    def load(self, c0):
        c0 = np.asarray(c0, float)
        c0 = c0[:, :, None] if c0.ndim == 2 else c0
        return self.cp.asarray(np.ascontiguousarray(c0.transpose(2, 1, 0).reshape(3 * self.members, self.n)), dtype=self.real)   # the kernel reads C order

    def host(self, c):
        return self.cp.asnumpy(c).astype(float).reshape(self.members, 3, self.n).transpose(2, 1, 0)

    def largest_rate_of_change(self, rate):
        """max over nodes and members of |du/dt| + |dv/dt| + |dw/dt|, the quantity in the authors' stopping rule."""
        return float(self.cp.abs(rate).reshape(self.members, 3, self.n).sum(1).max())

    def run(self, c0, dt, t_end, start=0.0, growth=None, stop_rate=None, check=10, hook=None):
        """c0: (nodes, 3) or (nodes, 3, members). Stops at t_end, or as soon as the largest rate of change is below stop_rate.
        Returns (final state (nodes, 3, members) as numpy, time reached, last rate)."""
        cp, growth = self.cp, growth or (lambda t: 1.0)
        c = self.load(c0)
        n_steps = int(round((t_end - start) / dt))
        dt = (t_end - start) / n_steps
        work = [cp.empty_like(c) for _ in range(4)]
        last, t = np.inf, start
        for k in range(n_steps):
            change = self.step(c, t, dt, work, growth)
            if (k + 1) % check == 0:
                last = self.largest_rate_of_change(work[0])                                         # exact rate at the start of this step
                if not np.isfinite(last):
                    raise FloatingPointError("the run became unstable")
                if stop_rate is not None and last < stop_rate:
                    break
            c += change
            t += dt
            if hook is not None:
                hook(k + 1, t, c)
        return self.host(c), t, last


    def run_adaptive(self, c0, tolerance, t_end, dt=0.5, dt_max=100.0, stop_rate=None):
        """The same method with automatic steps: the local error of every step, estimated as max |0.4 dt (f_old + f_new) - 0.8 change| (Sommeijer, Shampine
        & Verwer 1997), is kept below `tolerance` (concentration units); a step with a larger error is repeated. No growth.
        Returns (final state, time, last rate, next dt)."""
        cp, growth = self.cp, lambda t: 1.0
        c = self.load(c0)
        rate, new_rate, *buffers = [cp.empty_like(c) for _ in range(5)]
        t, last = 0.0, np.inf
        self.evaluate(c, t, rate, buffers[0], growth)
        self.steps, self.rejected = 0, 0
        while t < t_end:
            change = self.step(c, t, dt, [rate] + buffers, growth, known_rate=True)
            c += change
            self.evaluate(c, t + dt, new_rate, buffers[0] if change is not buffers[0] else buffers[1], growth)
            error = float(cp.abs(self.real(0.4 * dt) * (rate + new_rate) - self.real(0.8) * change).max())
            if not np.isfinite(error):
                raise FloatingPointError("the run became unstable")
            factor = min(3.0, max(0.2, 0.8 * (tolerance / max(error, 1e-30)) ** (1 / 3)))
            if error > tolerance:
                c -= change
                self.rejected += 1
                dt *= min(factor, 0.8)
                continue
            t += dt
            self.steps += 1
            rate, new_rate = new_rate, rate
            dt = min(dt * factor, dt_max)
            last = self.largest_rate_of_change(rate)
            if stop_rate is not None and last < stop_rate:
                break
        return self.host(c), t, last, dt


def explicit_euler(operator, diffusion, parameters, c0, dt, steps, check=1000):
    """The authors' 2021 time stepping on any operator (single member). Returns the final state and the largest rate of change at the end."""
    stepper = Stepper(operator, diffusion, parameters)
    c = stepper.load(c0)
    change, rate = stepper.cp.empty_like(c), stepper.cp.empty_like(c)
    for step in range(steps):
        stepper._stage(c, c, c, rate, change, (0, 0, dt, 0, 1.0), 1)
        c += change
        if (step + 1) % check == 0 and not np.isfinite(stepper.largest_rate_of_change(rate)):
            return stepper.host(c)[:, :, 0], np.inf
    return stepper.host(c)[:, :, 0], stepper.largest_rate_of_change(rate)


def steady_state(operator, diffusion, parameters, c0, stop_rate=1e-5, tolerance=5e-3, t_max=60000.0, precision="mixed", switch=2e-4):
    """Marches to a steady state with automatic steps until the largest rate of change is below stop_rate (the paper's rule, 1e-7 per step of 0.01).
    precision 'mixed': single precision down to a rate of `switch`, then double precision to the end; 'double': double throughout. Rounding errors of the
    diffusion term keep the rate of a single precision run above a floor that grows with the largest rate of the grid, so on fine grids it switches earlier.
    Returns (state (nodes, 3, members), dictionary with time, rate, stages, seconds, steps, rejected)."""
    c = np.asarray(c0, float)
    members = 1 if c.ndim == 2 else c.shape[2]
    begin, stages, steps, rejected, t, last, dt = clock.perf_counter(), 0, 0, 0, 0.0, np.inf, 0.5
    floor = np.finfo(np.float32).eps * operator.largest_rate * max(diffusion) * np.abs(c).max()       # measured stall on the published grid: 0.3 times this
    switch = max(switch, 1.5 * floor)
    for name, limit in ([("single", switch), ("double", stop_rate)] if precision == "mixed" else [("double", stop_rate)]):
        if t < t_max:
            stepper = Stepper(operator, diffusion, parameters, members, name)
            c, passed, last, dt = stepper.run_adaptive(c, tolerance, t_max - t, dt, stop_rate=limit)
            t, stages, steps, rejected = t + passed, stages + stepper.stages, steps + stepper.steps, rejected + stepper.rejected
            del stepper
    return c.reshape(operator.n, 3, members), dict(time=t, rate=last, stages=stages, seconds=clock.perf_counter() - begin, steps=steps, rejected=rejected)
