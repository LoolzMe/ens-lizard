"""One-value-per-scale models with two effective coupling strengths (short range for u, v; long range for w), calibrated on the development
skins 0-5 against our 3D solver. Geometry couplings (clamped cores, true volumes) and uniform couplings (mean of Run A) get the same
treatment. Result: runs/final/one_value_calibration.json, used unchanged on the test skins. CPU only."""
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import drd_models as drd
import rd3d_reference as rd
import run_04_05 as run
import scale_closure as sc
import thin_layer_theory as tl

SETTINGS = list(itertools.product(2.0 ** np.arange(-4, 4.1, 0.5), 2.0 ** np.arange(-5, 1.1, 0.5)))


def job(arguments):
    volumes, pairs, couplings, start, settings = arguments
    model = sc.ScaleModel(run.PARAMETERS, volumes, pairs)
    return [model.run(start, np.stack([couplings * s, couplings * s, couplings * l])) for s, l in settings]


def couplings_of(points, skin):
    stiffness, nodal = tl.thin_layer_operator(points, "wedge")
    matrix = drd.conductance_matrix(stiffness, rd.scale_core_labels(points, skin.centres).ravel(), skin.n_scales)[0]
    pairs = np.argwhere(np.triu(drd.neighbour_conductances(skin.centres) > 0))
    return pairs, matrix[pairs[:, 0], pairs[:, 1]], np.bincount(skin.cells, weights=nodal, minlength=skin.n_scales)


if __name__ == "__main__":
    reference = np.load("runs/final/development_references.npz")
    reference_points = rd.read_vtk_structured_grid("runs/A_authors_example/grid_input.vtk")["points"]
    pairs, flat_couplings, flat_volumes = couplings_of(reference_points, run.LatticeSkin(0))
    result = {"uniform_coupling": float(flat_couplings.mean()), "uniform_volumes": flat_volumes.tolist()}
    with ProcessPoolExecutor(24, mp_context=multiprocessing.get_context("spawn")) as pool:
        for kind in ("geometry", "uniform"):
            wrong, error = [], []
            for seed in range(6):
                skin = run.LatticeSkin(seed)
                _, couplings, volumes = couplings_of(skin.points, skin) if kind == "geometry" else (None, np.full(len(pairs), flat_couplings.mean()), flat_volumes)
                parts = [SETTINGS[i:i + 10] for i in range(0, len(SETTINGS), 10)]
                states = [x for part in pool.map(job, [(volumes, pairs, couplings, skin.start, part) for part in parts]) for x in part]
                wrong.append([sc.wrong_colour(x, reference[f"skin_{seed}"]) for x in states])
                error.append([sc.pattern_error(x, reference[f"skin_{seed}"]) for x in states])
            criterion = np.mean(wrong, axis=0) + 0.01 * np.mean(error, axis=0)                      # E_sbs only breaks ties
            best = int(np.argmin(criterion))
            result[kind] = [float(v) for v in SETTINGS[best]]
            print(kind, "strengths (short, long)", np.round(SETTINGS[best], 3), f"development error {100 * np.mean(wrong, axis=0)[best]:.1f}% wrong")
    run.ONE_VALUE.write_text(json.dumps(result))
