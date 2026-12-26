"""Replication of the central tests of notebook 04 with independent start patterns.

The 20 lattice skins of the protocol differ in their heights but share one start pattern (64 juvenile scales) and one layout. The 20 patches of the
real animal (patches 3-22) differ in start pattern, layout and heights, so they are independent of each other and of the lattice skins.
Added after the test runs (not in the protocol); no setting was chosen on these patches.

  python run_replication.py models           only A, one value per scale (as computed and with the strengths calibrated on the lattice), and all models on the same
                                             patches with average relief (to find the scales that change colour because of the geometry). CPU, 2 minutes
  python run_replication.py exchange         only B, GPU environment, about a minute per patch. Several processes can share the work
  python run_replication.py exchange_numpy   the same on the CPU (slower)
  python run_replication.py collect          gathers the patches of 'exchange' and prints the scores
Results: runs/final/replication_models.npz, replication_exchange.npz"""
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import drd_models as drd
import fast_rd
import final_scores as fs
import physical_skin as ps
import rd3d_reference as rd
import real_lizard as rl
import run_04_05 as run
import run_real_lizard as rr
import run_weak_short_range as weak
import scale_closure as sc
import subscale_network as sn
import thin_layer_theory as tl

PARAMETERS = run.PARAMETERS
CALIBRATED = json.loads(run.ONE_VALUE.read_text())["geometry"]


def patch_of(case):
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    window = ps.patch_windows(lizard)[case]
    patch = ps.RealPatch(lizard, window, rr.start_states(lizard, lizard.parameters), case)
    centres = (lizard.centres + 0.5) * 120.0 * np.sqrt(3) / lizard.spacing() - np.asarray(window)
    return patch, centres


def average_relief(patch, centres):
    """The same patch with identical relief parameters for all scales: mean heights, no tilt, parallel surfaces."""
    near = np.nonzero((centres > -600).all(axis=1) & (centres[:, 0] < ps.PATCH_WIDTH + 600) & (centres[:, 1] < ps.PATCH_HEIGHT + 600))[0]
    return ps.build_surfaces(patch.x, patch.y, centres[near], smoothing=2.0)[0]


def cores(patch, centres):
    """Central 30% of the area of every scale, following its shape; scales cut by the window use the most central 30% of their visible part."""
    _, radius, border, _ = ps.bump_coordinates(patch.x, patch.y, centres)
    relative = (radius / np.maximum(radius + border, 1e-9)).ravel()
    labels = np.full(len(relative), -1)
    for scale in range(patch.n_scales):
        pixels = np.nonzero(patch.cells == scale)[0]
        labels[pixels[relative[pixels] <= np.quantile(relative[pixels], 0.3)]] = scale
    return labels


def couplings(points, patch, labels):
    stiffness, volumes = tl.thin_layer_operator(points, "wedge")
    pairs = sc.border_flux_operator(stiffness, patch.cells)[1]
    matrix = drd.conductance_matrix(stiffness, labels, patch.n_scales)[0]
    return stiffness, volumes, pairs, matrix[pairs[:, 0], pairs[:, 1]]


def model_job(case):
    patch, centres = patch_of(case)
    labels, out = cores(patch, centres), {}
    for relief, points in (("uneven", patch.points), ("average", average_relief(patch, centres))):
        stiffness, volumes, pairs, g = couplings(points, patch, labels)
        model = sc.ScaleModel(PARAMETERS, np.bincount(patch.cells, weights=volumes, minlength=patch.n_scales), pairs)
        out[f"{relief}_one_value"] = model.run(patch.start, g)
        out[f"{relief}_one_value_calibrated"] = model.run(patch.start, np.stack([g * CALIBRATED[0], g * CALIBRATED[0], g * CALIBRATED[1]]))
        networks = {m: sn.galerkin_network(stiffness, volumes, patch.x, patch.y, patch.cells, patch.n_scales, rd.SCALE_SPACING / m) for m in ((8,) if relief == "uneven" else (6, 10))}
        if relief == "uneven":
            out["only_A"] = weak.reaction_from_averages(networks[8], patch.start, fast_rd.SIGMA_FLAT * np.ones(3))
        else:
            out.update({f"average_network_{m}": network.simulate(patch.start, PARAMETERS)[0] for m, network in networks.items()})
    return out


class FasterExchange(sc.AverageExchangeModel):
    """Same model. The (pairs, pairs) transfer matrix depends on time only through the slowly changing growth factor; it is reused while the diffusion number
    stays within 0.5%. Checked against the original on a lattice skin."""

    def simulate(self, initial, p, conductances, sigma=fast_rd.SIGMA_FLAT, dt=1.0):
        cp = self.cp
        c = cp.asarray(initial, dtype=float)
        q, decay = p["gdt"], np.array([p["cu"], p["cv"], p["cw"]])
        diffusion = drd.diffusion_coefficients(p) * sigma / drd.rd_length_per_grid_unit(p) ** 2
        n_steps, dt, start = fast_rd.time_grid(p, dt)
        values, g, cache = self.values.reshape(-1), cp.asarray(np.asarray(conductances, float)), {}
        for step in range(n_steps):
            growth = float(drd.coupling_growth_factor(start + (step + 1) * dt, p))
            modes = self._to_modes(self.volumes[:, None] * (c + dt * q * fast_rd.production(cp, c[:, :, None], p)[:, :, 0])).reshape(-1, 3)
            for k in range(3):
                damping = 1 + dt * q * decay[k]
                a = dt * q * growth * diffusion[k] / damping
                level = int(round(np.log(a) / 0.01))
                if cache.get((k, "level")) != level:
                    b = float(np.exp(0.01 * level))
                    response = 1 / (1 + b * values)
                    shaped = self.injection * response[:, None]
                    inner = cp.eye(len(self.pairs)) - b * g[k][:, None] * (self.average.T @ shaped)
                    cache[(k, "level")], cache[k] = level, (b, response, shaped, cp.linalg.inv(inner))
                b, response, shaped, inverse = cache[k]
                x = modes[:, k] / damping * response
                modes[:, k] = x + shaped @ (inverse @ (b * g[k] * (self.average.T @ x)))
            c = self._to_nodes(modes.reshape(self.n_cells, self.width, -1)).reshape(-1, 3)
        return cp.asnumpy(c)


def numpy_as_cupy():
    """The exchange model is written for CuPy. Its work is double precision, which a laptop GPU does slowly, so here it runs on NumPy under the same name."""
    import types
    module = types.ModuleType("cupy")
    for name in dir(np):
        if not name.startswith("__"):
            setattr(module, name, getattr(np, name))
    module.asnumpy = np.asarray
    sys.modules["cupy"] = module


def exchange_job(case):
    """One patch, unless another process already took it. The result goes to its own file."""
    path = Path(f"runs/final/replication_exchange/{case:03d}.npz")
    try:
        path.with_suffix(".taken").touch(exist_ok=False)
    except FileExistsError:
        return
    begin = time.time()
    patch, centres = patch_of(case)
    stiffness, volumes, pairs, g = couplings(patch.points, patch, cores(patch, centres))
    exchange = FasterExchange(stiffness, volumes, patch.cells, pairs, patch.n_scales)
    final = exchange.simulate(fast_rd.constant_per_cell(patch.cells, patch.start), PARAMETERS, np.tile(g, (3, 1)))
    np.savez(path, only_B=run.averages(final[:, :, None], patch.cells, volumes, patch.n_scales)[:, :, 0])
    print(f"patch {case}: {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    begin, what, patches = time.time(), sys.argv[1], fs.load("patch")
    if what == "models":
        with ProcessPoolExecutor(14, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(model_job, fs.TEST_PATCHES))
        np.savez("runs/final/replication_models.npz", **{f"{name}_{case}": value for case, result in zip(fs.TEST_PATCHES, results) for name, value in result.items()})
    elif what in ("exchange", "exchange_numpy"):
        Path("runs/final/replication_exchange").mkdir(exist_ok=True)
        if what == "exchange_numpy":
            numpy_as_cupy()
        for case in fs.TEST_PATCHES:
            exchange_job(case)
    elif what == "collect":
        results = [dict(np.load(f"runs/final/replication_exchange/{case:03d}.npz")) for case in fs.TEST_PATCHES]
        np.savez("runs/final/replication_exchange.npz", **{f"only_B_{case}": result["only_B"] for case, result in zip(fs.TEST_PATCHES, results)})
    print(f"{what}: {time.time() - begin:.0f} s", flush=True)
    if what in ("models", "collect"):
        for name in [n for n in results[0] if not n.startswith("average")]:
            values = [fs.wrong_and_error(p, r[name]) for p, r in zip(patches, results)]
            print(f"{name:32s} wrong {100 * np.mean([v[0] for v in values]):.1f}%  E_sbs {100 * np.mean([v[1] for v in values]):.1f}%  (against 3D)")
