"""A control for notebook 04, section 8 that went differently than planned: wrong colours fell as expected, E_sbs rose, because finer patterns
appeared inside the scales. The controls with a clear reading are run_border_thickness.py and run_control_animal.py. The plan was:

Assumption A fails because the green-black front is wide enough to spread through a scale. Its width is proportional to sqrt(Du), so with weaker
short-range diffusion (Du and Dv multiplied by f) the error of A, and of the one-value model, should shrink. Nothing else is changed.
The 20 test skins, f = 1, 1/2, 1/4, 1/8. Full model: sub-scale network with ceil(8 / sqrt(f)) nodes across a scale, so that the front is always equally
well resolved. 'only A': the same network with the reaction computed from the scale averages. Added after the test runs (not in the protocol).
CPU only, about 15 minutes. Result: runs/final/weak_short_range.npz"""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse.linalg as sparse_linalg

import drd_models as drd
import fast_rd
import final_scores as fs
import rd3d_reference as rd
import run_04_05 as run
import scale_closure as sc
import subscale_network as sn
import thin_layer_theory as tl

FACTORS = (1.0, 0.5, 0.25, 0.125)
PARAMETERS = run.PARAMETERS


def reaction_from_averages(network, start, sigma, tolerance=1e-6):
    """Network.simulate with one change: every point of a scale reacts with the averages of that scale."""
    p = PARAMETERS
    n_steps, dt, begin = fast_rd.time_grid(p)
    q, decay = p["gdt"], np.array([p["cu"], p["cv"], p["cw"]])
    diffusion = drd.diffusion_coefficients(p) * sigma / drd.rd_length_per_grid_unit(p) ** 2
    c = network.start(start)
    previous, factors = c.copy(), {}
    for step in range(n_steps):
        growth = float(drd.coupling_growth_factor(begin + (step + 1) * dt, p))
        means = np.stack([network.to_scales @ c[k] for k in range(3)])
        produced = fast_rd.production(np, means.T[:, :, None], p)[:, :, 0]                          # (scales, 3)
        source, old, new = (network.start_matrix @ produced).T, (network.mass @ c.T).T, np.empty_like(c)
        for k in range(3):
            damping = 1 + dt * q * decay[k]
            a = dt * q * growth * diffusion[k] / damping
            level = int(round(np.log(a) / 0.03))
            if level not in factors:
                if len(factors) > 8:
                    factors.clear()
                factors[level] = sparse_linalg.splu((network.mass + np.exp(level * 0.03) * network.stiffness).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                                    options={"SymmetricMode": True})
            new[k] = sn.conjugate_gradients(lambda z: network.mass @ z + a * (network.stiffness @ z), factors[level].solve, (old[k] + dt * q * source[k]) / damping,
                                            2 * c[k] - previous[k], tolerance)
        previous, c = c, new
    return np.stack([network.to_scales @ c[k] for k in range(3)])


def one(arguments):
    seed, factor = arguments
    skin = run.LatticeSkin(seed)
    stored = np.load(f"runs/final/skin_{seed:03d}.npz")
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge")
    across = int(np.ceil(8 / np.sqrt(factor)))
    network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, skin.cells, skin.n_scales, rd.SCALE_SPACING / across)
    sigma = fast_rd.SIGMA_FLAT * np.array([factor, factor, 1.0])
    full = network.simulate(skin.start, PARAMETERS, sigma, tolerance=1e-6)[0]
    model = sc.ScaleModel(PARAMETERS, stored["budget_volumes"], stored["budget_pairs"])
    couplings = stored["geometry_couplings"]
    lumped = model.run(stored["budget_U"][0], np.stack([couplings * factor, couplings * factor, couplings]))
    return full, reaction_from_averages(network, skin.start, sigma), lumped


if __name__ == "__main__":
    begin, seeds = time.time(), list(fs.TEST_SKINS)
    jobs = [(seed, factor) for factor in sorted(FACTORS) for seed in seeds]                         # slowest first
    with ProcessPoolExecutor(14, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(zip(jobs, pool.map(one, jobs)))
    out = {name: np.array([[results[(seed, factor)][k] for seed in seeds] for factor in FACTORS]) for k, name in enumerate(("full", "only_A", "one_value"))}
    np.savez("runs/final/weak_short_range.npz", factors=FACTORS, seeds=seeds, **out)                # (factors, skins, 3, scales)
    print(f"{time.time() - begin:.0f} s")
    for i, factor in enumerate(FACTORS):
        print(factor, {name: round(100 * np.mean([sc.wrong_colour(a, b) for a, b in zip(out[name][i], out["full"][i])]), 1) for name in ("only_A", "one_value")})
