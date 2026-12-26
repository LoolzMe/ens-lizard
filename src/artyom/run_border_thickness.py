"""Second control for notebook 04, section 8: thinner borders between the scales.

The one-value model was introduced for skins whose borders are strong barriers, so that a scale keeps one colour. Here the published diffusion constants
are kept and only the thickness of the layer at the borders is changed (published: 0.32 of the thickness at the summits). The 20 real-layout patches with
their own start patterns, identical relief parameters for all scales. For every border thickness:
  full        network with 94 values per scale; also the share of every scale that has the other colour
  only A      the same network with the reaction computed from the scale averages
  one_value   geometry couplings as computed (clamped cores), and the best of 13 common coupling strengths
Added after the test runs (not in the protocol). CPU only, about 15 minutes. Result: runs/final/border_thickness.npz"""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import drd_models as drd
import fast_rd
import final_scores as fs
import physical_skin as ps
import rd3d_reference as rd
import run_replication as rep
import run_weak_short_range as weak
import scale_closure as sc
import subscale_network as sn

SUMMIT = 51.29                                                                                  # thickness at the summits, grid units
RATIOS = (0.6, 0.45, 0.32, 0.2, 0.12, 0.07)                                                     # border thickness / summit thickness
STRENGTHS = 2.0 ** np.arange(-3, 3.01, 0.5)


def surfaces(patch, centres, ratio):
    near = np.nonzero((centres > -600).all(axis=1) & (centres[:, 0] < ps.PATCH_WIDTH + 600) & (centres[:, 1] < ps.PATCH_HEIGHT + 600))[0]
    return ps.build_surfaces(patch.x, patch.y, centres[near], edge_height=rd.top_height_for_thickness(ratio * SUMMIT))[0]


def one(arguments):
    case, ratio, fine = arguments
    patch, centres = rep.patch_of(case)
    stiffness, volumes, pairs, g = rep.couplings(surfaces(patch, centres, ratio), patch, rep.cores(patch, centres))
    network = sn.galerkin_network(stiffness, volumes, patch.x, patch.y, patch.cells, patch.n_scales, rd.SCALE_SPACING / (14 if fine else 10))
    full, nodal, _ = network.simulate(patch.start, rep.PARAMETERS, tolerance=1e-6)
    if fine:
        return {"fine": full}
    u, v, _ = (network.quadrature @ nodal.T).T
    share = np.bincount(patch.cells, weights=(v > u).astype(float), minlength=patch.n_scales) / np.bincount(patch.cells, minlength=patch.n_scales)
    model = sc.ScaleModel(rep.PARAMETERS, np.bincount(patch.cells, weights=volumes, minlength=patch.n_scales), pairs)
    return {"full": full, "only_A": weak.reaction_from_averages(network, patch.start, fast_rd.SIGMA_FLAT * np.ones(3)), "one_value": model.run(patch.start, g),
            "strengths": np.array([model.run(patch.start, g * k) for k in STRENGTHS]), "other_colour": np.minimum(share, 1 - share)}


if __name__ == "__main__":
    begin, cases = time.time(), list(fs.TEST_PATCHES)
    jobs = [(case, ratio, False) for ratio in RATIOS for case in cases] + [(case, RATIOS[-1], True) for case in cases[:6]]
    with ProcessPoolExecutor(14, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(zip(jobs, pool.map(one, jobs)))
    np.savez("runs/final/border_thickness.npz", ratios=RATIOS, strength_factors=STRENGTHS,
             **{f"{name}_{ratio}_{case}": value for (case, ratio, _), result in results.items() for name, value in result.items()})
    print(f"{time.time() - begin:.0f} s")
    use = {case: p["scored"].astype(bool) for case, p in zip(cases, fs.load("patch"))}
    wrong = lambda a, b, case: np.mean(sc.green(a)[..., use[case]] != sc.green(b)[use[case]], axis=-1)
    for ratio in RATIOS:
        r = {case: results[(case, ratio, False)] for case in cases}
        print(f"{ratio:4.2f}: only A {100 * np.mean([wrong(r[c]['only_A'], r[c]['full'], c) for c in cases]):.1f}% | one value {100 * np.mean([wrong(r[c]['one_value'], r[c]['full'], c) for c in cases]):.1f}% | "
              f"best common strength {100 * np.mean([wrong(r[c]['strengths'], r[c]['full'], c) for c in cases], axis=0).min():.1f}% | E_sbs one value {100 * np.mean([sc.pattern_error(r[c]['one_value'][:, use[c]], r[c]['full'][:, use[c]]) for c in cases]):.1f}% | "
              f"two-coloured {100 * np.mean(np.concatenate([r[c]['other_colour'][use[c]] for c in cases]) > 0.1):.0f}% | green {np.mean([sc.green(r[c]['full'])[use[c]].mean() for c in cases]):.2f}")
    print("network check at the thinnest borders, 14 against 10 nodes:", f"{100 * np.mean([wrong(results[(c, RATIOS[-1], True)]['fine'], results[(c, RATIOS[-1], False)]['full'], c) for c in cases[:6]]):.1f}% of the colours differ")
