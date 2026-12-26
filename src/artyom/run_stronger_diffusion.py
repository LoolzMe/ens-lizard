"""Positive control for notebook 04, section 8: where does one value per scale become right?

The authors justify the one-value model by diffusion that is fast enough to make every scale uniform, i.e. scales that are small compared with the
pattern. Section 7 turns this into a number: averages over one scale determine the solution in the adult stage if s * mu_1 > mu*, so all diffusion
constants would have to be mu* / mu_1 = 8 times larger. Here all three are multiplied by F = 1, 2, 4, 8, 16 (the same as scales sqrt(F) times
smaller); nothing else changes. Same 20 test skins, same full model and same 'only A' test as in run_weak_short_range.py.
'one_value_corrected': geometry couplings divided by 1.39, the factor by which the clamped-core recipe is too fast for long waves on the regular
skin (runs/final/theory.npz). It is computed, not fitted to patterns. Added after the test runs (not in the protocol).
CPU only, a few minutes. Result: runs/final/stronger_diffusion.npz"""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fast_rd
import final_scores as fs
import rd3d_reference as rd
import run_04_05 as run
import run_weak_short_range as weak
import scale_closure as sc
import subscale_network as sn
import thin_layer_theory as tl

FACTORS = (1.0, 2.0, 4.0, 8.0, 16.0)
PARAMETERS = run.PARAMETERS


def too_fast():
    """Speed of long waves (modes 2 to 5) with clamped cores relative to the exact operator, regular skin."""
    numbers = np.load("runs/final/theory.npz")
    return float((numbers["clamped_1_regular"][1:5] / numbers["skin_regular"][1:5]).mean())


def one(arguments):
    seed, factor = arguments
    skin = run.LatticeSkin(seed)
    stored = np.load(f"runs/final/skin_{seed:03d}.npz")
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge")
    network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, skin.cells, skin.n_scales, rd.SCALE_SPACING / 8)
    sigma = fast_rd.SIGMA_FLAT * factor * np.ones(3)
    full, nodal, _ = network.simulate(skin.start, PARAMETERS, sigma, tolerance=1e-6)
    model = sc.ScaleModel(PARAMETERS, stored["budget_volumes"], stored["budget_pairs"])
    couplings, start = stored["geometry_couplings"] * factor, stored["budget_U"][0]
    u, v, _ = (network.quadrature @ nodal.T).T
    share = np.bincount(skin.cells, weights=(v > u).astype(float), minlength=skin.n_scales) / np.bincount(skin.cells, minlength=skin.n_scales)
    return (full, weak.reaction_from_averages(network, skin.start, sigma), model.run(start, couplings), model.run(start, couplings / too_fast()),
            np.minimum(share, 1 - share))


if __name__ == "__main__":
    begin, seeds = time.time(), list(fs.TEST_SKINS)
    jobs = [(seed, factor) for factor in FACTORS for seed in seeds]
    with ProcessPoolExecutor(16, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(zip(jobs, pool.map(one, jobs)))
    names = ("full", "only_A", "one_value", "one_value_corrected", "other_colour")                  # other_colour: share of a scale in its minority colour
    out = {name: np.array([[results[(seed, factor)][k] for seed in seeds] for factor in FACTORS]) for k, name in enumerate(names)}
    np.savez("runs/final/stronger_diffusion.npz", factors=FACTORS, seeds=seeds, too_fast=too_fast(), **out)
    print(f"{time.time() - begin:.0f} s, recipe too fast by {too_fast():.3f}")
    for i, factor in enumerate(FACTORS):
        pairs = {name: list(zip(out[name][i], out["full"][i])) for name in names[1:4]}
        print(factor, {name: (round(100 * np.mean([sc.wrong_colour(a, b) for a, b in p]), 1), round(100 * np.mean([sc.pattern_error(a, b) for a, b in p]), 1)) for name, p in pairs.items()},
              "two-coloured", round(100 * np.mean(out["other_colour"][i] > 0.1)), "% green", round(np.mean([sc.green(a).mean() for a in out["full"][i]]), 2))
