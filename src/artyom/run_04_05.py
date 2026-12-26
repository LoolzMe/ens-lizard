"""Final runs for notebooks 04 and 05 (PROTOCOL_04_05.md). GPU environment.

  python run_04_05.py skins dev|test       lattice skins: 3D reference, 2D reductions, closure tests, networks
  python run_04_05.py patches dev|test     patches of the real scale layout: 3D reference, 2D reductions, networks
  python run_04_05.py freeze               records the hashes of all code used; 'test' refuses to run if anything changed

Results: runs/final/<case>.npz, finished cases are skipped. Only scale averages and budgets are stored."""
import hashlib
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import drd_models as drd
import fast_rd as fr
import fem3d
import rd3d_reference as rd
import scale_closure as sc
import subscale_network as sn
import thin_layer_theory as tl

OUT = Path("runs/final")
OUT.mkdir(exist_ok=True)
FREEZE = OUT / "freeze.json"
ONE_VALUE = OUT / "one_value_calibration.json"                                # made by calibrate_one_value.py on development skins
FILES = ["PROTOCOL_04_05.md", "calibrate_one_value.py", "run_04_05.py", "fast_rd.py", "fem3d.py", "drd_models.py", "rd3d_reference.py", "scale_closure.py", "subscale_network.py",
         "thin_layer_theory.py", "physical_skin.py", "real_lizard.py", "run_real_lizard.py", "score_real_lizard.py",
         "runs/real_lizard/colour_conversion.npz", "runs/final/one_value_calibration.json"]
PARAMETERS = drd.read_control_file("runs/A_authors_example/controlFile.txt")
REDUCTIONS = ("fick_jacobs", "bradley_diagonal", "resummed", "wedge")
FLATTEN_DAYS = (250, 300, 350, 400)
SHORT, LONG = 2.0 ** np.arange(-1, 3.01, 0.5), 2.0 ** np.arange(-4, 1.01, 0.5)   # strength grid for the one-value models
ACROSS = (1, 2, 3, 4, 5, 6, 7, 8, 10)                                         # nodes per scale spacing
SEEDS = {"dev": (0,), "test": tuple(range(30, 50))}
PATCHES = {"dev": (0, 1, 2), "test": tuple(range(3, 23))}


class LatticeSkin:
    """Skin of the authors' lattice with random centre and border heights (same recipe as notebook 01)."""

    def __init__(self, seed):
        reference = rd.read_vtk_structured_grid("runs/A_authors_example/grid_input.vtk")
        self.points = rd.heterogeneous_points(reference["points"], rd.ESTIMATED_SIGMA_CENTRE, rd.ESTIMATED_SIGMA_EDGE, seed)[0]
        self.x, self.y = drd.grid_axes(self.points)
        self.centres = rd.scales_inside_domain(self.points)
        self.cells = drd.cell_labels(self.x, self.y, self.centres).ravel()
        self.n_scales = len(self.centres)
        self.thickness = drd.thickness_map(self.points)
        labels = rd.scale_core_labels(reference["points"], self.centres)
        self.start = rd.scale_states(reference["points"], reference["fields"], labels, self.n_scales).T
        self.scored = np.ones(self.n_scales, bool)


def averages(c, cells, volumes, n_scales):
    """(3, scales, ...) volume averages of nodal fields (nodes, 3, ...)."""
    matrix, _ = sc.aggregation(cells, volumes, n_scales)
    c = np.asarray(c)
    return np.moveaxis((matrix @ c.reshape(len(c), -1)).reshape((n_scales,) + c.shape[1:]), 0, 1)


def network_job(arguments):
    """One reduced model on the CPU."""
    stiffness, volumes, x, y, cells, n_scales, centres, start, recipe, across = arguments
    spacing = rd.SCALE_SPACING / across
    begin = time.time()
    if recipe == "clamped":
        nodes = centres if across == 1 else sn.lattice_nodes(x, y, centres[0], spacing, margin=0.25 * spacing)
        network = sn.clamped_network(stiffness, volumes, x, y, cells, n_scales, nodes, spacing)
    else:
        network = sn.galerkin_network(stiffness, volumes, x, y, cells, n_scales, spacing, reaction=recipe)
    result = network.simulate(start, PARAMETERS)[0]
    return recipe, across, network.n, time.time() - begin, result


def strength_job(arguments):
    """One-value model with geometry couplings, for a list of (short, long) strength factors."""
    volumes, pairs, conductances, start, settings = arguments
    model = sc.ScaleModel(PARAMETERS, volumes, pairs)
    return [model.run(start, np.stack([conductances * s, conductances * s, conductances * l])) for s, l in settings]


def common(skin, pool):
    """3D reference, the four reductions and the networks."""
    import cupy as cp
    out, seconds = {}, {}
    begin = time.time()
    stiffness, mass = fem3d.assemble(skin.points)
    layers = skin.points.shape[0]
    solver = fr.skin_solver_3d(stiffness, mass, skin.points)
    cells_3d = np.tile(skin.cells, layers)
    begin = time.time()
    final = cp.asnumpy(fr.simulate(solver, fr.constant_per_cell(skin.cells, skin.start, layers), PARAMETERS))[:, :, 0]
    seconds["3D"] = time.time() - begin
    out["3D"] = averages(final, cells_3d, mass, skin.n_scales)
    del solver, stiffness
    cp.get_default_memory_pool().free_all_blocks()
    operators = {}
    for kind in REDUCTIONS:
        operators[kind] = tl.thin_layer_operator(skin.points, kind)
        solver = fr.skin_solver_2d(*operators[kind], skin.x, skin.y, skin.thickness)
        begin = time.time()
        final = cp.asnumpy(fr.simulate(solver, fr.constant_per_cell(skin.cells, skin.start), PARAMETERS))[:, :, 0]
        seconds[kind] = time.time() - begin
        out[kind] = averages(final, skin.cells, operators[kind][1], skin.n_scales)
    k, v = operators["wedge"]
    centres = getattr(skin, "centres", None)
    recipes = [("cells", m) for m in ACROSS] + ([("nodes", m) for m in ACROSS] + [("clamped", m) for m in ACROSS[:6]] if centres is not None else [])
    jobs = [(k, v, skin.x, skin.y, skin.cells, skin.n_scales, centres, skin.start, recipe, m) for recipe, m in recipes]
    for recipe, across, n, took, result in pool.map(network_job, jobs):
        out[f"network_{recipe}_{across}"] = result
        seconds[f"network_{recipe}_{across}"], out[f"nodes_{recipe}_{across}"] = took, n
    out.update({f"seconds_{name}": value for name, value in seconds.items()})
    out["scored"] = skin.scored
    return out, k, v


def closure(skin, k, v, pool):
    """Every test of notebook 04 on one lattice skin, with the thin-layer model (wedge tensor) as the full model."""
    import cupy as cp
    import cupyx.scipy.sparse as gpu_sparse
    n = skin.n_scales
    solver = fr.skin_solver_2d(k, v, skin.x, skin.y, skin.thickness)
    start = fr.constant_per_cell(skin.cells, skin.start)
    matrix, volumes = sc.aggregation(skin.cells, v, n)
    budget = sc.reference_run(solver, k, v, skin.cells, matrix, start, PARAMETERS)
    out = {f"budget_{name}": budget[name] for name in ("U", "production", "flux", "variance", "clipped", "pairs", "volumes")}
    out["budget_flux"], out["budget_production"] = budget["flux"].astype(np.float32), budget["production"].astype(np.float32)
    average, cells = gpu_sparse.csr_matrix(matrix), cp.asarray(skin.cells)
    # one batch: member 0 uses the reaction of the scale averages; members 1.. have their interior flattened once, at one day each
    members = 1 + len(FLATTEN_DAYS)

    def reaction_of_averages(c, produced):
        means = average @ c[:, :, 0]
        produced[:, :, 0] = fr.production(cp, means[:, :, None], PARAMETERS)[:, :, 0][cells]
        return produced

    def flatten(step, day, new):
        for member, target in enumerate(FLATTEN_DAYS, start=1):
            if int(round(day)) == target:
                new[:, :, member] = (average @ new[:, :, member])[cells]
        return new
    final = fr.simulate(solver, np.repeat(start[:, :, None], members, axis=2), PARAMETERS, closure=reaction_of_averages, modify=flatten)
    means = averages(cp.asnumpy(final), skin.cells, v, n)
    out["reaction_from_averages"] = means[:, :, 0]
    out.update({f"flattened_{day}": means[:, :, member] for member, day in enumerate(FLATTEN_DAYS, start=1)})
    del solver, final
    cp.get_default_memory_pool().free_all_blocks()
    # couplings: geometry (clamped cores), uniform, and least-squares fit to this skin's own exact exchange
    labels = rd.scale_core_labels(skin.points, skin.centres).ravel()
    pairs = budget["pairs"]
    neighbours = drd.neighbour_conductances(skin.centres)[pairs[:, 0], pairs[:, 1]] > 0
    geometry = np.where(neighbours, drd.conductance_matrix(k, labels, n)[0][pairs[:, 0], pairs[:, 1]], 0.0)
    calibration = json.loads(ONE_VALUE.read_text())
    uniform, uniform_volumes = np.where(neighbours, calibration["uniform_coupling"], 0.0), np.array(calibration["uniform_volumes"])
    model = sc.ScaleModel(PARAMETERS, volumes, pairs)
    fitted = np.where(neighbours, sc.best_static_conductances(budget, model), 0.0)
    out["geometry_couplings"], out["fitted_couplings"] = geometry, fitted
    out["one_value_geometry"], out["one_value_fitted"] = model.run(budget["U"][0], geometry), model.run(budget["U"][0], fitted)
    settings = [(s, l) for s in SHORT for l in LONG]
    parts = [settings[i::12] for i in range(12)]
    out["strength_settings"] = np.array([s for part in parts for s in part])
    for name, g, volume in (("geometry", geometry, volumes), ("uniform", uniform, uniform_volumes)):
        results = pool.map(strength_job, [(volume, pairs, g, budget["U"][0], part) for part in parts])
        out[f"one_value_{name}_strengths"] = np.array([r for part in results for r in part])
        calibrated = calibration[name]
        out[f"one_value_{name}_calibrated"] = strength_job((volume, pairs, g, budget["U"][0], [calibrated]))[0]
    exchange = sc.AverageExchangeModel(k, v, skin.cells, pairs, n)
    means = averages(exchange.simulate(start, PARAMETERS, np.stack([np.tile(geometry, (3, 1)), fitted])), skin.cells, v, n)
    out["exchange_from_averages_geometry"], out["exchange_from_averages_fitted"] = means[:, :, 0], means[:, :, 1]
    cp.get_default_memory_pool().free_all_blocks()
    return out


def check_freeze():
    frozen = json.loads(FREEZE.read_text())["files"]
    changed = [name for name in FILES if file_hash(name) != frozen.get(name)]
    if changed:
        raise SystemExit(f"changed after the freeze: {changed}")


def file_hash(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def main(what, split):
    if split == "test":
        check_freeze()
    if what == "patches":
        import physical_skin as ps
        import real_lizard as rl
        import run_real_lizard as rr
        lizard = rl.Lizard()
        lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
        starts, windows = rr.start_states(lizard, lizard.parameters), ps.patch_windows(lizard)
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        for case in (SEEDS if what == "skins" else PATCHES)[split]:
            path = OUT / f"{what[:-1] if what == 'skins' else 'patch'}_{case:03d}.npz"
            if path.exists():
                continue
            begin = time.time()
            skin = LatticeSkin(case) if what == "skins" else ps.RealPatch(lizard, windows[case], starts, case)
            result, k, v = common(skin, pool)
            if what == "skins":
                result.update(closure(skin, k, v, pool))
            np.savez(path, **result)
            print(path.name, f"{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        FREEZE.write_text(json.dumps({"time": time.strftime("%F %T"), "files": {name: file_hash(name) for name in FILES}}, indent=1))
        print("frozen", time.strftime("%F %T"))
    else:
        main(sys.argv[1], sys.argv[2])
