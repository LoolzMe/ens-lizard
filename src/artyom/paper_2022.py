"""
Growing skins with the parameters and the error measures of the 2022 paper (Jahanbakhsh et al., Curr. Biol. 32, 5069), for notebook 06.

3D reference and 2D reductions: explicit_rd.py (second order in time). Network: subscale_network.py with a second-order time stepper that allows steps
of several days. Skins: the authors' lattice with random heights (new seeds) and windows of the real scale layout (the unused ones).
"""
import time as clock

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import drd_models as drd
import explicit_rd as er
import fast_rd
import fem3d
import subscale_network as sn
import thin_layer_theory as tl

SIGMA = fast_rd.SIGMA_FLAT


def day_growth(p):
    """Growth factor as a function of the internal time gdt (day - first day)."""
    return lambda t: float(drd.coupling_growth_factor(p["initTime"] + t / p["gdt"], p))


def run_pixels(operator, start, p, dt_days=1.0, precision="double"):
    """Full or 2D model from the first to the last day. start (nodes, 3). Returns the final state and the seconds."""
    diffusion = drd.diffusion_coefficients(p) * SIGMA / drd.rd_length_per_grid_unit(p) ** 2
    stepper = er.Stepper(operator, diffusion, p, 1, precision)
    begin = clock.perf_counter()
    c, _, _ = stepper.run(start, p["gdt"] * dt_days, p["gdt"] * (p["finalTime"] - p["initTime"]), growth=day_growth(p), check=100)
    return c[:, :, 0], clock.perf_counter() - begin


def run_network(net, scale_values, p, dt_days=4.0, level_width=0.05, tolerance=1e-7):
    """Network from the first to the last day with SBDF2: diffusion and decay implicit, production extrapolated, second order. Every system is solved by CG
    with a sparse LU of a neighbouring growth factor as preconditioner. One CPU core. Returns (3, scales) averages and the seconds."""
    begin, q = clock.perf_counter(), p["gdt"]
    steps = int(round((p["finalTime"] - p["initTime"]) / dt_days))
    dt = q * (p["finalTime"] - p["initTime"]) / steps
    decay, maxima = np.array([p["cu"], p["cv"], p["cw"]]), np.array([p["maxF"], p["maxG"], p["maxH"]])[:, None]
    diffusion = drd.diffusion_coefficients(p) * SIGMA / drd.rd_length_per_grid_unit(p) ** 2
    growth, factors = day_growth(p), {}
    back = (net.quadrature.T @ sparse.diags(net.quadrature_volumes)).tocsr()

    def source(c):
        u, v, w = (net.quadrature @ c.T).T
        return (back @ np.clip(np.stack([p["c1"] * v + p["c2"] * w + p["c3"], p["c4"] * u + p["c5"] * w + p["c6"], p["c7"] * u + p["c8"] * v + p["c9"]]), 0, maxima).T).T

    def implicit(right, lead, step, t, guess):
        out = np.empty_like(right)
        for k in range(3):
            shift = lead + step * decay[k]
            a = step * diffusion[k] * growth(t) / shift                                               # (M + a K) c = right / shift
            level = int(round(np.log(a) / level_width))
            if level not in factors:
                if len(factors) > 10:
                    factors.clear()
                factors[level] = sparse_linalg.splu((net.mass + np.exp(level * level_width) * net.stiffness).tocsc(), permc_spec="MMD_AT_PLUS_A",
                                                    diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            out[k] = sn.conjugate_gradients(lambda z: net.mass @ z + a * (net.stiffness @ z), factors[level].solve, right[k] / shift, guess[k], tolerance)
        return out
    mass = lambda c: (net.mass @ c.T).T
    c = net.start(scale_values)
    old, old_source, small = c, source(c), dt / 8
    for i in range(8):                                                                                # first step: eight small first-order steps
        c = implicit(mass(c) + small * source(c), 1.0, small, (i + 1) * small, c)
    now = source(c)
    for i in range(1, steps):
        new = implicit(mass(2 * c - 0.5 * old) + dt * (2 * now - old_source), 1.5, dt, (i + 1) * dt, 2 * c - old)
        old, old_source, c = c, now, new
        now = source(c)
    return np.stack([net.to_scales @ c[k] for k in range(3)]), clock.perf_counter() - begin


# =============================================================================================
# Error measures of the paper; states (3, scales), pairs (n, 2) neighbouring scales
# =============================================================================================
def neighbour_pairs(cells, shape, smallest=2):
    """Pairs of scales that touch along at least `smallest` pixel sides."""
    grid = np.asarray(cells).reshape(shape)
    sides = np.concatenate([np.stack([grid[:, :-1].ravel(), grid[:, 1:].ravel()], 1), np.stack([grid[:-1].ravel(), grid[1:].ravel()], 1)])
    sides = np.sort(sides[sides[:, 0] != sides[:, 1]], axis=1)
    pairs, count = np.unique(sides, axis=0, return_counts=True)
    return pairs[count >= smallest]


def neighbour_histogram(states, pairs, scored):
    """(2, 8): number of green and of black scales that have i = 0 ... 7 neighbours of their own colour."""
    is_green = states[1] > states[0]
    same = is_green[pairs[:, 0]] == is_green[pairs[:, 1]]
    count = np.minimum(np.bincount(pairs[same].ravel(), minlength=len(is_green)), 7)
    return np.stack([np.bincount(count[scored & is_green], minlength=8), np.bincount(count[scored & ~is_green], minlength=8)])


def measures(states, reference, pairs, scored):
    """Wrong colours, E_sbs, E_16D and E_pattern of the 2022 paper (fractions)."""
    use = np.asarray(scored, bool)
    green, truth = states[1] > states[0], reference[1] > reference[0]
    distance = np.linalg.norm(reference[:, use & truth].mean(1) - reference[:, use & ~truth].mean(1))
    difference = neighbour_histogram(states, pairs, use) - neighbour_histogram(reference, pairs, use)
    return np.array([(green != truth)[use].mean(), np.linalg.norm(states - reference, axis=0)[use].mean() / distance,
                     np.sqrt((difference ** 2).sum()) / use.sum(), np.abs(difference).sum() / use.sum()])


MEASURES = ("wrong colours", "E_sbs", "E_16D", "E_pattern")


def average_over_scales(values, cells, volumes, n_scales):
    """(nodes, 3) -> (3, scales) volume averages."""
    total = np.bincount(cells, weights=volumes, minlength=n_scales)
    return np.stack([np.bincount(cells, weights=volumes * values[:, k], minlength=n_scales) for k in range(3)]) / total
