"""
Time integrators for the scale network (notebook 09). They all solve

        M dc/dt = L(t) c + N(c)            c = (u, v, w), one column of nodal values per species
        L(t) c = -day (s(t) D K c + decay M c)      diffusion and decay: linear and stiff, always implicit
        N(c)   =  day P' V production(P c)          production, cut off between 0 and a maximum: explicit unless stated otherwise

A step function gets the last states (newest first), their times and the new time, and returns the new state. It only talks to a `System`, so the same code runs
on a real skin (System), on a skin linearised around a state (Linearised) and on a single wave (Wave); the last two give the stability.
"""
import numpy as np
import scipy.linalg
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import drd_models as drd


# =============================================================================================
# Problems
# =============================================================================================
def reactions(p):
    """Coupling matrix, constants and maxima of the production terms, decay rates."""
    couplings = np.array([[0, p["c1"], p["c2"]], [p["c4"], 0, p["c5"]], [p["c7"], p["c8"], 0]])
    return couplings, np.array([p["c3"], p["c6"], p["c9"]]), np.array([p["maxF"], p["maxG"], p["maxH"]]), np.array([p["cu"], p["cv"], p["cw"]])


class System:
    """A network (subscale_network.Network) with the growing skin. Counts linear systems, triangular solves and factorisations."""

    def __init__(self, network, parameters, sigma, tolerance=1e-7, level_width=0.2):
        self.network, self.p, self.day, self.tolerance, self.level_width = network, parameters, parameters["gdt"], tolerance, level_width
        self.couplings, self.constants, self.maxima, self.decay = reactions(parameters)
        self.diffusion = drd.diffusion_coefficients(parameters) * sigma / drd.rd_length_per_grid_unit(parameters) ** 2
        self.points = network.quadrature.tocsr()
        self.back = (self.points.T @ sparse.diags(network.quadrature_volumes)).tocsr()
        self.factors, self.systems, self.triangular, self.factorised, self.mass_factor = {}, 0, 0, 0, None

    def growth(self, time):
        return float(drd.coupling_growth_factor(time, self.p))

    def mass(self, c):
        return (self.network.mass @ c.T).T

    def at_points(self, c):
        return self.points @ c

    def source(self, k, values):
        """N for species k; values (3, points): u, v, w where the production is evaluated."""
        return self.day * (self.back @ np.clip(self.couplings[k] @ values + self.constants[k], 0, self.maxima[k]))

    def sources(self, c):
        values = (self.points @ c.T).T
        return np.stack([self.source(k, values) for k in range(3)])

    def stiff(self, c, time):
        """L(time) c"""
        return -self.day * (self.growth(time) * self.diffusion[:, None] * (self.network.stiffness @ c.T).T + self.decay[:, None] * self.mass(c))

    def implicit(self, k, right, lead, time, guess):
        """Solves (lead M - L(time)) c = right for species k: conjugate gradients with the sparse LU of a neighbouring growth factor. Stops when the energy of the
        error is `tolerance` times that of the solution; the energy is taken from the first guess, so the test costs no extra solve."""
        damping = lead + self.day * self.decay[k]
        a = self.day * self.diffusion[k] * self.growth(time) / damping
        level = int(round(np.log(a) / self.level_width))
        if level not in self.factors:
            if len(self.factors) > 24:
                self.factors.clear()
            self.factors[level] = sparse_linalg.splu((self.network.mass + np.exp(level * self.level_width) * self.network.stiffness).tocsc(), permc_spec="MMD_AT_PLUS_A",
                                                     diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            self.factorised += 1
        factor, mass, stiffness = self.factors[level], self.network.mass, self.network.stiffness
        apply = lambda z: mass @ z + a * (stiffness @ z)
        b, x = right / damping, guess
        r = b - apply(x)
        z = factor.solve(r)
        rho, direction, goal = r @ z, z, self.tolerance ** 2 * abs(b @ x)
        self.systems, self.triangular = self.systems + 1, self.triangular + 1
        for _ in range(200):
            if rho <= goal:
                break
            image = apply(direction)
            step = rho / (direction @ image)
            x, r = x + step * direction, r - step * image
            z = factor.solve(r)
            self.triangular += 1
            rho, before = r @ z, rho
            direction = z + rho / before * direction
        return x

    def relative_error(self, difference, c):
        """Size of an error relative to the contrast of the pattern (standard deviation over the skin), largest of the three species. Relative to the contrast and
        not to the concentrations, because a nearly uniform start has a tiny pattern that must be followed just as accurately."""
        volumes = np.asarray(self.network.mass.sum(0)).ravel()
        volumes = volumes / volumes.sum()
        spread = np.sqrt(((c - (c @ volumes)[:, None]) ** 2) @ volumes)
        return float((np.sqrt(difference ** 2 @ volumes) / np.maximum(spread, 1e-12)).max())

    def without_mass(self, right):
        """M^-1 right"""
        if self.mass_factor is None:
            self.mass_factor = sparse_linalg.splu(self.network.mass.tocsc())
        self.triangular += len(right)
        return np.stack([self.mass_factor.solve(r) for r in right])


class Skin3D(System):
    """The 3D simulation on the graphics card (implicit_rd.Layer3D), several starts at once: c has the shape (3, nodes, starts). Volumes and production are nodal."""

    def __init__(self, layer, parameters, sigma, tolerance=1e-6):
        self.layer, self.p, self.day, self.tolerance, self.systems = layer, parameters, parameters["gdt"], tolerance, 0
        self.couplings, self.constants, self.maxima, self.decay = reactions(parameters)
        self.diffusion = drd.diffusion_coefficients(parameters) * sigma / drd.rd_length_per_grid_unit(parameters) ** 2
        self.volumes = layer.mass[:, None]

    def mass(self, c):
        return self.volumes * c

    def at_points(self, c):
        return c

    def source(self, k, values):
        level = sum(float(coupling) * v for coupling, v in zip(self.couplings[k], values)) + float(self.constants[k])
        return self.day * self.volumes * level.clip(0, float(self.maxima[k]))

    def implicit(self, k, right, lead, time, guess):
        damping = lead + self.day * self.decay[k]
        self.systems += 1
        return self.layer.solve(right / (self.volumes * damping), float(self.day * self.diffusion[k] * self.growth(time) / damping), guess, self.tolerance)

    def relative_error(self, difference, c):
        share = self.volumes / self.volumes.sum()
        spread = ((c - (c * share).sum(1, keepdims=True)) ** 2 * share).sum(1)
        return float(((difference ** 2 * share).sum(1) / spread.clip(1e-24)).max()) ** 0.5


class Linearised(System):
    """The same skin, linearised around a state: at every point a production term answers to changes only where it is between its limits. Frozen at one day."""

    def __init__(self, network, parameters, sigma, state, time, tolerance=1e-10):
        super().__init__(network, parameters, sigma, tolerance)
        level = self.couplings @ (self.points @ state.T).T + self.constants[:, None]
        self.open, self.frozen_growth = (level > 0) & (level < self.maxima[:, None]), super().growth(time)

    def growth(self, time):
        return self.frozen_growth

    def source(self, k, values):
        return self.day * (self.back @ (self.open[k] * (self.couplings[k] @ values)))


class Wave:
    """One wave on a uniform skin: three numbers. eigenvalue: of the diffusion operator (grid units^-2); open: which production terms are between their limits."""

    def __init__(self, parameters, sigma, eigenvalue, open=(1, 1, 1), growth=1.0):
        couplings, _, _, self.decay = reactions(parameters)
        self.day, self.couplings = parameters["gdt"], parameters["gdt"] * np.diag(open) @ couplings
        self.spreading = growth * eigenvalue * drd.diffusion_coefficients(parameters) * sigma / drd.rd_length_per_grid_unit(parameters) ** 2

    mass = without_mass = at_points = staticmethod(lambda c: c)

    def source(self, k, values):
        return self.couplings[k] @ values

    def sources(self, c):
        return self.couplings @ c

    def stiff(self, c, time):
        return -self.day * (self.decay + self.spreading)[:, None] * c

    def implicit(self, k, right, lead, time, guess):
        return right / (lead + self.day * (self.decay[k] + self.spreading[k]))

    def exact(self):
        """Matrix of the exact differential equation."""
        return self.couplings - self.day * np.diag(self.decay + self.spreading)


# =============================================================================================
# Integrators
# =============================================================================================
def weights(times, t, derivative=False):
    """Weights of the values at `times` in the interpolating polynomial (or its derivative) at t."""
    x, n = np.asarray(times, float) - t, len(times)
    return np.linalg.solve(np.vander(x, n, increasing=True).T, np.eye(n)[int(derivative)])


def combine(factors, states):
    return sum(f * c for f, c in zip(factors, states))


def bdf(order, newest=True, sweeps=1):
    """Backward differentiation (variable steps). The production is evaluated at values extrapolated from the last `order` states.
    newest: w, u and v are solved one after the other and use the values already computed (order 2 with newest is the scheme of skin_to_model.py).
    sweeps: repeating the round makes the production implicit as well."""

    def step(system, history, times, new):
        n = min(order, len(history))
        lead, *old = weights([new, *times[:n]], new, derivative=True)
        ahead = combine(weights(times[:n], new), history[:n])
        right, c = -system.mass(combine(old, history[:n])), ahead.copy()
        values = np.stack([system.at_points(x) for x in ahead])
        for _ in range(sweeps):
            used = values if newest else values.copy()
            for k in (2, 0, 1):
                c[k] = system.implicit(k, right[k] + system.source(k, used), lead, new, c[k])
                values[k] = system.at_points(c[k])
        return c
    step.memory, step.solves, step.newest = order, 3 * sweeps, newest
    return step


def crank_nicolson(newest=True):
    """Trapezoidal rule for diffusion and decay, production at the middle of the step, extrapolated (CNAB)."""

    def step(system, history, times, new):
        c, h, middle = history[0], new - times[0], (new + times[0]) / 2
        ahead = combine(weights(times[:2], new), history[:2]) if len(history) > 1 else c
        right = system.mass(c) * 2 / h + system.stiff(c, times[0])
        now, out = np.stack([system.at_points(x) for x in c]), ahead.copy()
        values = (now + np.stack([system.at_points(x) for x in ahead])) / 2
        used = values if newest else values.copy()
        for k in (2, 0, 1):
            out[k] = system.implicit(k, right[k] + 2 * system.source(k, used), 2 / h, new, ahead[k])
            values[k] = (now[k] + system.at_points(out[k])) / 2
        return out
    step.memory, step.solves, step.newest = 2, 3, newest
    return step


def runge_kutta(explicit, implicit, nodes):
    """Implicit-explicit Runge-Kutta method; first stage explicit, last stage = new state (Ascher, Ruuth & Spiteri 1997)."""

    def step(system, history, times, new):
        c, t, h = history[0], times[0], new - times[0]
        base, x, sources, stiff = system.mass(c), c, [system.sources(c)], [0]
        for i in range(1, len(nodes)):
            gamma = h * implicit[i][i]
            right = base + h * sum(explicit[i][j] * sources[j] + implicit[i][j] * stiff[j] for j in range(i))
            x = np.stack([system.implicit(k, right[k] / gamma, 1 / gamma, t + nodes[i] * h, x[k]) for k in range(3)])
            stiff.append((system.mass(x) - right) / gamma)
            if i < len(nodes) - 1:
                sources.append(system.sources(x))
        return x
    step.memory, step.solves = 1, 3 * (len(nodes) - 1)
    return step


G = 1 - 1 / np.sqrt(2)
D = 1 - 1 / (2 * G)
ARS222 = runge_kutta([[0], [G], [D, 1 - D]], [[0], [0, G], [0, 1 - G, G]], [0, G, 1])
ARS443 = runge_kutta([[0], [1 / 2], [11 / 18, 1 / 18], [5 / 6, -5 / 6, 1 / 2], [1 / 4, 7 / 4, 3 / 4, -7 / 4]],
                     [[0], [0, 1 / 2], [0, 1 / 6, 1 / 2], [0, -1 / 2, 1 / 2, 1 / 2], [0, 3 / 2, -3 / 2, 1 / 2, 1 / 2]], [0, 1 / 2, 2 / 3, 1 / 2, 1])


def strang(system, history, times, new):
    """Splitting: half a step of reaction (Runge-Kutta 4), a full step of diffusion (two L-stable stages), half a step of reaction."""
    h, t, decay = new - times[0], times[0], system.decay

    def react(c, h):
        rate = lambda x: system.without_mass(system.sources(x)) - system.day * decay[:, None] * x
        a = rate(c); b = rate(c + h / 2 * a); d = rate(c + h / 2 * b); e = rate(c + h * d)
        return c + h / 6 * (a + 2 * b + 2 * d + e)
    c = react(history[0], h / 2)
    system.decay = np.zeros(3)                                                                        # the decay belongs to the reaction here
    base, gamma = system.mass(c), G * h
    x = np.stack([system.implicit(k, base[k] / gamma, 1 / gamma, t + G * h, c[k]) for k in range(3)])
    right = base + (1 - G) * h * (system.mass(x) - base) / gamma
    x = np.stack([system.implicit(k, right[k] / gamma, 1 / gamma, new, x[k]) for k in range(3)])
    system.decay = decay
    return react(x, h / 2)


strang.memory, strang.solves = 1, 6 + 24                                                              # 6 systems and 24 cheap ones with the mass matrix alone

INTEGRATORS = {"Euler": bdf(1), "SBDF2": bdf(2, newest=False), "BDF2": bdf(2), "BDF2 implicit": bdf(2, sweeps=4), "BDF3": bdf(3), "SBDF3": bdf(3, newest=False),
               "Crank-Nicolson": crank_nicolson(), "ARS222": ARS222, "ARS443": ARS443, "Strang": strang}


def run(system, start, steps, step, first=225.0, keep=()):
    """start (3, nodes), steps in days. Methods with memory make their first step in eight small first-order parts, like skin_to_model.simulate; those that
    remember three states make the first two steps with ARS443 instead.
    keep: days at which the state is stored. Returns the state on the last day and {day: state}."""
    c, stored = np.array(start, float), {}
    history, times = [c], [first]
    for number, h in enumerate(steps):
        new = times[0] + h
        if step.memory == 3 and number < 2:
            c = ARS443(system, history, times, new)
        elif number == 0 and step.memory > 1:
            euler = bdf(1, step.newest)
            for i in range(8):
                c = euler(system, [c], [first + i * h / 8], first + (i + 1) * h / 8)
        else:
            c = step(system, history, times, new)
        history, times = [c, *history][:step.memory], [new, *times][:step.memory]
        stored.update({day: c for day in keep if abs(new - day) <= h / 2 and day not in stored})
    return c, stored


# =============================================================================================
# Stability
# =============================================================================================
def amplification(system, step, h, size=1, first=1000.0):
    """Function that applies one step of length h to all states a method remembers (flat vector of memory x 3 x size numbers). The problem has to be linear."""
    times = [first - i * h for i in range(step.memory)]

    def apply(flat):
        history = list(np.asarray(flat, float).reshape(step.memory, 3, size))
        return np.concatenate([np.ravel(x) for x in (step(system, history, times, first + h), *history[:-1])])
    return apply, step.memory * 3 * size


def growth_per_step(system, step, h, size=1):
    """Largest factor by which any disturbance grows in one step (spectral radius)."""
    apply, n = amplification(system, step, h, size)
    if n < 200:
        return np.abs(np.linalg.eigvals(np.stack([apply(e) for e in np.eye(n)], axis=1))).max()
    operator = sparse_linalg.LinearOperator((n, n), matvec=apply, dtype=float)
    start = np.random.default_rng(0).standard_normal(n)
    return np.abs(sparse_linalg.eigs(operator, k=4, which="LM", v0=start, tol=1e-4, ncv=24, return_eigenvectors=False)).max()


# =============================================================================================
# Steps that adapt to the solution
# =============================================================================================
def run_adaptive(system, start, tolerance=1e-3, method="BDF3", first=225.0, last=1693.0, shortest=0.05, longest=None, largest_change=1.4):
    """Steps of variable length for BDF2, BDF3 or Crank-Nicolson, all with the newest values. The local error is estimated from the distance between the new state
    and the extrapolation through the last states (Milne); a step whose error exceeds twice the tolerance (relative to the contrast) is repeated with half the
    length. The first three steps are first-order steps of the shortest length. longest: default 16 days, or four times the relaxation time of the fastest reaction
    where that is shorter (it is 4.1 days with the published constants). Returns the last state and the accepted step lengths."""
    if longest is None:
        longest = min(16.0, 4 / (system.day * np.abs(np.linalg.eigvals(drd.reaction_jacobian(system.p)).real).max()))
    order, step, h = 3 if method == "BDF3" else 2, INTEGRATORS[method], shortest
    history, times, lengths, rejected = [1.0 * start], [first], [], 0
    while times[0] < last - 1e-9:
        h = min(h, last - times[0])
        new, m = times[0] + h, len(history)
        c = (step if m > 3 else bdf(1))(system, history[:step.memory], times[:step.memory], new)
        factor = 1.0
        if m > 3:
            distance = c - combine(weights(times[:order + 1], new), history[:order + 1])
            if method == "Crank-Nicolson":
                share = h ** 2 / (h ** 2 + 2 * (new - times[1]) * (new - times[2]))
            else:
                share = 1 / (1 + weights([new, *times[:order]], new, derivative=True)[0] * (new - times[order]))
            error = share * system.relative_error(distance, c)
            if error > 2 * tolerance and h > 1.01 * shortest:
                h, rejected = max(h / 2, shortest), rejected + 1
                continue
            factor = 0.85 * (tolerance / max(error, 1e-14)) ** (1 / (order + 1))
        lengths.append(h)
        history, times = [c, *history][:4], [new, *times][:4]
        if factor > largest_change:
            h = min(largest_change * h, longest)
        elif factor < 0.9:
            h = max(factor * h, shortest)
    system.rejected = rejected
    return history[0], np.array(lengths)
