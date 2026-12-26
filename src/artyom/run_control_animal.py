"""Positive control for notebook 04, section 8: where does one value per scale become right? On the layout of the whole animal (2,439 scales).

The authors justify the one-value model by diffusion that is fast enough to make every scale uniform, i.e. scales that are small compared with the
pattern. Section 7 of the notebook turns this into a number: averages over one scale determine the solution in the adult stage if all diffusion
constants are mu* / mu_1 = 8 times larger than published (outcome: the error falls only slowly, and 10% are still wrong at F = 8). Here all three are multiplied by F = 1/4 ... 16 (the same as scales sqrt(F) times smaller);
nothing else changes. The 64-scale patches are too small for this test, because only one or two stripes fit in them when F is large
(run_stronger_diffusion.py shows the resulting scatter).

  full       resolved skin with the average relief, start from the juvenile colours
  only_A     the same, but every point of a scale reacts with the averages of that scale
  one_value  the authors' model with the same factor F and one common coupling strength kappa, for a range of kappa
Added after the test runs (not in the protocol). Needs the GPU environment. Result: runs/real_lizard/control.npz"""
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import drd_models as drd
import fast_rd
import real_lizard as rl
import run_real_lizard as rr
import run_real_lizard_limit as limit
import subscale_network as sn

FACTORS = 2.0 ** np.arange(-2, 5)
STRENGTHS = 2.0 ** np.arange(-3, 3.01, 0.5)


def reaction_from_averages(network, start, p, sigmas, tolerance=1e-6):
    """Network.simulate_batch with one change: every point of a scale reacts with the averages of that scale. (settings, 3, scales)"""
    import cupy as cp
    import cupyx.scipy.sparse as gpu_sparse
    batch = len(sigmas)
    c = [cp.repeat(cp.asarray(values)[:, None], batch, axis=1) for values in network.start(start)]
    matrix = lambda m: gpu_sparse.csr_matrix(m.tocsr())
    mass, stiffness, average, back = (matrix(m) for m in (network.mass, network.stiffness, network.to_scales, network.start_matrix))
    mass_diagonal, stiffness_diagonal = (cp.asarray(m.diagonal())[:, None] for m in (network.mass, network.stiffness))
    n_steps, dt, begin = fast_rd.time_grid(p)
    q, decay = p["gdt"], np.array([p["cu"], p["cv"], p["cw"]])
    diffusion = drd.diffusion_coefficients(p)[None] * sigmas / drd.rd_length_per_grid_unit(p) ** 2
    previous = [x.copy() for x in c]
    for step in range(n_steps):
        growth = float(drd.coupling_growth_factor(begin + (step + 1) * dt, p))
        produced = fast_rd.production(cp, cp.stack([average @ x for x in c], axis=1), p)                # (scales, 3, settings)
        new = []
        for k in range(3):
            damping = 1 + dt * q * decay[k]
            a = cp.asarray(dt * q * growth * diffusion[:, k] / damping)[None]
            right = (mass @ c[k] + dt * q * (back @ produced[:, k])) / damping
            new.append(sn.batched_cg(cp, mass, stiffness, a, right, 2 * c[k] - previous[k], mass_diagonal + a * stiffness_diagonal, tolerance))
        previous, c = c, new
    return np.stack([cp.asnumpy(average @ x).T for x in c], axis=1)


if __name__ == "__main__":
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start, p, out = rr.start_states(lizard, lizard.parameters), drd.read_control_file("runs/A_authors_example/controlFile.txt"), {}
    begin = time.time()
    for group in (FACTORS[FACTORS < 1], FACTORS[FACTORS >= 1]):
        across = int(np.ceil(6 / np.sqrt(min(group.min(), 1.0))))
        network = limit.build(lizard, False, across, 8.0)[0]
        sigmas = rr.SIGMA * np.repeat(group[:, None], 3, axis=1)
        for name, states in (("full", network.simulate_batch(start, p, sigmas)), ("only_A", reaction_from_averages(network, start, p, sigmas))):
            out.setdefault(name, []).append(states)
        print(f"factors {group.tolist()}: {network.n} nodes, {time.time() - begin:.0f} s", flush=True)
    out = {name: np.concatenate(parts) for name, parts in out.items()}
    geometry = lizard.polygons()
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        states = list(pool.map(rr.one_value_job, [(lizard, geometry, start, f * k, f * k) for f in FACTORS for k in STRENGTHS]))
    out["one_value"] = np.array(states).reshape(len(FACTORS), len(STRENGTHS), 3, lizard.n)
    np.savez("runs/real_lizard/control.npz", factors=FACTORS, strengths=STRENGTHS, **out)
    use, green = lizard.far_from_border(2.0), lambda s: s[..., 1, :] > s[..., 0, :]
    for i, factor in enumerate(FACTORS):
        truth = green(out["full"][i])[use]
        errors = np.mean(green(out["one_value"][i])[:, use] != truth, axis=1)
        print(f"F = {factor:5.2f}: only A {100 * np.mean(green(out['only_A'][i])[use] != truth):.1f}% | best one-value {100 * errors.min():.1f}% (kappa {STRENGTHS[errors.argmin()]:.2f}) | green {truth.mean():.2f}", flush=True)
