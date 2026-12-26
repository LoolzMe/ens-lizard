"""
From a physical skin surface to a small reaction-diffusion model, in five steps (notebooks 05, 07 and 08). CPU only, no fitted numbers.

    model = SkinModel(x, y, bottom, top, parameters)            # any two surfaces on a pixel grid
    result = model.run(start)                                   # start: (u, v, w) of every scale
    result = model.run_with_error_estimate(start)               # the same, plus an error estimate from a finer network

1. scales          every pixel climbs the surface to a summit; one summit = one scale (or give your own labels)
2. thin layer      3D -> 2D with the full diffusion tensor (thin_layer_theory, kind 'wedge')
3. network size    node spacing = 1.25 x front width (about 60 values per scale; 1.75, about 30 values, until notebook 08), the front width
                   sqrt(sigma Du / omega) following from the kinetics
4. network         finite elements with the geometry integrated pixel by pixel and the reaction averaged inside the cells
5. time            second-order steps of 4 days after 100 days of 1-day steps, with w, u and v solved one after the other
"""
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.ndimage import gaussian_filter

import drd_models as drd
import fast_rd
import scale_closure as sc
import subscale_network as sn
import thin_layer_theory as tl


def find_scales(top, smoothing=4.0, smallest=0.15):
    """Labels of the scales of a height map: steepest ascent to the local summit. smoothing in pixels; summits whose area is below
    `smallest` x the median area are merged into the neighbour they share the longest border with."""
    surface = gaussian_filter(np.asarray(top, float), smoothing, mode="nearest")
    ny, nx = surface.shape
    padded = np.pad(surface, 1, constant_values=-np.inf)
    index = np.arange(ny * nx).reshape(ny, nx)
    best, target = surface.copy(), index.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbour = padded[1 + dy:ny + 1 + dy, 1 + dx:nx + 1 + dx]
            better = neighbour > best
            best = np.where(better, neighbour, best)
            target = np.where(better, index + dy * nx + dx, target)
    target = target.ravel()
    while True:                                                                  # follow the pointers to the summit
        further = target[target]
        if np.array_equal(further, target):
            break
        target = further
    labels = np.unique(target, return_inverse=True)[1].reshape(ny, nx)
    while True:
        area = np.bincount(labels.ravel())
        small = int(np.argmin(np.where(area > 0, area, np.inf)))
        if area[small] >= smallest * np.median(area[area > 0]):
            break
        sides = np.concatenate([labels[:, 1:][(labels[:, :-1] == small) & (labels[:, 1:] != small)], labels[:, :-1][(labels[:, 1:] == small) & (labels[:, :-1] != small)],
                                labels[1:][(labels[:-1] == small) & (labels[1:] != small)], labels[:-1][(labels[1:] == small) & (labels[:-1] != small)]])
        labels[labels == small] = np.bincount(sides).argmax()
    return np.unique(labels, return_inverse=True)[1].reshape(ny, nx)


def front_width(parameters, sigma=fast_rd.SIGMA_FLAT):
    """Width sqrt(sigma Du / omega) of the green-black front at the adult stage, in grid units. omega is the growth rate of the u-v switch
    (largest eigenvalue of the u, v part of the reaction Jacobian)."""
    switch = drd.reaction_jacobian(parameters)[:2, :2]
    omega = np.linalg.eigvals(switch).real.max()
    return np.sqrt(sigma * parameters["Du"] / omega) / drd.rd_length_per_grid_unit(parameters)


def time_steps(parameters, days=None):
    """Lengths of all time steps in days. Long steps: 4 days, or the relaxation time of the fastest reaction where that is shorter (it is 4.1 days with the
    published constants). A start pattern is not in balance, so the time of the first 25 long steps, 100 days, is covered by steps a quarter as long.
    days: another length for the long steps."""
    total = parameters["finalTime"] - parameters["initTime"]
    fastest = parameters["gdt"] * np.abs(np.linalg.eigvals(drd.reaction_jacobian(parameters)).real).max()
    unit = min(4.0, 1 / fastest)
    longest, phase = unit if days is None else days, min(25 * unit, total)
    count = int(np.ceil(4 * phase / longest - 1e-9))
    steps, rest = np.full(count, phase / count), total - phase
    if rest > 1e-9:
        count = int(np.ceil(rest / longest - 1e-9))
        steps = np.concatenate([steps[:-2], [steps[-2:].sum()], np.full(count, rest / count)])        # step lengths may only double: BDF2 needs a ratio below 2.41
    return steps


def simulate(network, start, parameters, sigma, steps, level_width=0.05, tolerance=1e-7):
    """Network from the first to the last day, second order in time (BDF2 with variable steps), one CPU core. Diffusion and decay are implicit.
    The species are solved one after the other, first w, then u, then v, and every production term uses the newest values. At the scale of the pattern w
    follows u and v in less than a day; with w taken from the previous steps every change would push u and v by a wrong amount (notebook 07).
    start (3, scales), steps in days. Returns the averages (3, scales) and the nodal fields (3, nodes)."""
    p, day = parameters, parameters["gdt"]                                                            # day: internal time units per day
    decay = np.array([p["cu"], p["cv"], p["cw"]])
    diffusion = drd.diffusion_coefficients(p) * np.broadcast_to(sigma, (3,)) / drd.rd_length_per_grid_unit(p) ** 2
    mass, stiffness, quadrature, factors = network.mass, network.stiffness, network.quadrature.tocsr(), {}
    back = (quadrature.T @ sparse.diags(network.quadrature_volumes)).tocsr()

    def solve(k, history, produced, lead, dt, time, guess):
        """(lead + dt decay) M c + dt growth D K c = M history + dt production, by CG with the sparse LU of a neighbouring growth factor"""
        damping = lead + dt * decay[k]
        a = dt * diffusion[k] * float(drd.coupling_growth_factor(time, p)) / damping
        level = int(round(np.log(a) / level_width))
        if level not in factors:
            if len(factors) > 10:
                factors.clear()
            factors[level] = sparse_linalg.splu((mass + np.exp(level * level_width) * stiffness).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                                options={"SymmetricMode": True})
        return sn.conjugate_gradients(lambda z: mass @ z + a * (stiffness @ z), factors[level].solve, (mass @ history + dt * (back @ produced)) / damping, guess, tolerance)

    def advance(history, u, v, lead, dt, time, guess):
        """u, v: the values expected at the new time, at the quadrature points"""
        new = np.empty_like(history)
        new[2] = solve(2, history[2], np.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"]), lead, dt, time, guess[2])
        w = quadrature @ new[2]
        new[0] = solve(0, history[0], np.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"]), lead, dt, time, guess[0])
        u = quadrature @ new[0]
        new[1] = solve(1, history[1], np.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"]), lead, dt, time, guess[1])
        return new, np.stack([u, quadrature @ new[1]])

    time, small = p["initTime"], steps[0] / 8
    c = network.start(start)
    points = np.stack([quadrature @ c[0], quadrature @ c[1]])
    old, old_points = c, points
    for _ in range(8):                                                                                # first step: eight small first-order steps
        time += small
        c, points = advance(c, *points, 1.0, small * day, time, c)
    for last, step in zip(steps[:-1], steps[1:]):
        r, time = step / last, time + step
        new, new_points = advance((1 + r) * c - r * r / (1 + r) * old, *((1 + r) * points - r * old_points), (1 + 2 * r) / (1 + r), step * day, time, c + r * (c - old))
        old, old_points, c, points = c, points, new, new_points
    return np.stack([network.to_scales @ c[k] for k in range(3)]), c


class SkinModel:
    def __init__(self, x, y, bottom, top, parameters, scales=None, sigma=fast_rd.SIGMA_FLAT, spacing=None, kind="wedge"):
        x_grid, y_grid = np.meshgrid(x, y)
        self.x, self.y, self.parameters, self.sigma = np.asarray(x), np.asarray(y), parameters, sigma
        self.points = np.stack([np.stack([x_grid, y_grid, bottom], axis=-1), np.stack([x_grid, y_grid, top], axis=-1)])
        self.scales = (find_scales(top) if scales is None else np.asarray(scales)).ravel()
        self.n_scales = int(self.scales.max()) + 1
        self.stiffness, self.volumes = tl.thin_layer_operator(self.points, kind)
        self.spacing = 1.25 * front_width(parameters, sigma) if spacing is None else spacing
        self.network = self._network(self.spacing)

    def _network(self, spacing):
        return sn.galerkin_network(self.stiffness, self.volumes, self.x, self.y, self.scales, self.n_scales, spacing)

    def run(self, start, network=None, days=None):
        """start (3, scales); days: long time step, default 4. Returns a dict: 'scales' (3, scales) adult averages, 'green' per scale, 'field' (3, ny, nx) on
        the pixels."""
        network = self.network if network is None else network
        averages, nodal = simulate(network, start, self.parameters, self.sigma, time_steps(self.parameters, days))
        field = (network.quadrature @ nodal.T).T.reshape(3, len(self.y), len(self.x))
        return {"scales": averages, "green": sc.green(averages), "field": field}

    def run_with_error_estimate(self, start, refinement=1.4):
        """Also runs a network with a node spacing `refinement` times smaller and time steps half as long. The difference estimates the error of the coarser
        run; the finer result is returned."""
        coarse = self.run(start)
        fine = self.run(start, self._network(self.spacing / refinement), days=time_steps(self.parameters)[-1] / 2)
        fine["estimated_error"] = sc.pattern_error(coarse["scales"], fine["scales"])
        fine["uncertain"] = coarse["green"] != fine["green"]                                  # scales whose colour depends on the resolution
        return fine
