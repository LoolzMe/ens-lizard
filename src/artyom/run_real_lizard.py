"""Real animal, part B of PROTOCOL_04_05.md: every model on the same grid of diffusion factors. Writes runs/real_lizard/*.npz.
GPU environment for the resolved models. Usage: python run_real_lizard.py"""
import itertools
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import drd_models as drd
import physical_skin as ps
import rd3d_reference as rd
import real_lizard as rl
import subscale_network as sn
import thin_layer_theory as tl

OUT = Path("runs/real_lizard")
OUT.mkdir(exist_ok=True)
FACTORS = 2.0 ** np.arange(-3.0, 3.01, 0.5)          # extended from +-1.5 because best values lay at the edge (see the protocol)
SIGMA = 0.727


def start_states(lizard, p):
    """Juvenile colours (day 225) -> (u, v, w) with the authors' exact conversion, recovered from their 3D example."""
    data = np.load("runs/real_lizard/colour_conversion.npz")
    position = np.column_stack([lizard.lab(6), np.ones(lizard.n)]) @ data["coefficients"]
    return (drd.homogeneous_steady_state(p) + position[:, None] * data["direction"]).T


def one_value_job(arguments):
    lizard, geometry, start, short, long = arguments
    base = lizard.parameters
    lizard.parameters = dict(base, Du=base["Du"] * short, Dv=base["Dv"] * short, Dw=base["Dw"] * long)
    return rl.authors_scale_model(lizard, start, geometry)[0]


def one_value(lizard, settings, start):
    """Authors' model; settings: (short, long) factors on their published exchange."""
    geometry = lizard.polygons()
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        return np.array(list(pool.map(one_value_job, [(lizard, geometry, start, s, l) for s, l in settings])))


def nodes_across(short):
    """Nodes per scale spacing: 5 at the reference diffusion; fronts get thinner like sqrt(Du), so finer for smaller factors."""
    return int(np.ceil(5 / np.sqrt(min(short, 1.0))))


def resolved(lizard, settings, start, flat, pixel=8.0):
    """Resolved model on the sub-scale network, one network per short-range factor, all long-range factors at once."""
    skin = ps.LizardSkin(lizard, pixel=pixel, flat=flat)
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge", inside=skin.inside)
    cells = np.where(volumes > 0, skin.cells, -1)
    p = drd.read_control_file("runs/A_authors_example/controlFile.txt")
    settings = np.array(settings)
    results = np.zeros((len(settings), 3, lizard.n))
    for across in sorted({nodes_across(s) for s in settings[:, 0]}):
        rows = np.nonzero([nodes_across(s) == across for s in settings[:, 0]])[0]
        network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, cells, lizard.n, 120 * np.sqrt(3) / across, block=2 if across <= 6 else 1)
        size = max(int(4.5e6 // network.n), 1)                                                  # settings per batch, limited by GPU memory
        for i in range(0, len(rows), size):
            part = rows[i:i + size]
            results[part] = network.simulate_batch(start, p, SIGMA * np.column_stack([settings[part, 0], settings[part, 0], settings[part, 1]]))
        print("   nodes per spacing", across, "nodes", network.n, "settings", len(rows), flush=True)
    return results


def run(name, factors_short=FACTORS, factors_long=FACTORS):
    """Adds the missing settings of one model to its result file."""
    path = OUT / f"{name}.npz"
    done = dict(np.load(path)) if path.exists() else {"settings": np.zeros((0, 2)), "states": None}
    known = {tuple(np.round(s, 6)) for s in done["settings"]}
    settings = [s for s in itertools.product(factors_short, factors_long) if tuple(np.round(s, 6)) not in known]
    if not settings:
        return
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start = start_states(lizard, lizard.parameters)
    begin = time.time()
    states = one_value(lizard, settings, start) if name == "one_value" else resolved(lizard, settings, start, flat=(name == "no_relief"))
    if done["states"] is not None:
        settings, states = np.concatenate([done["settings"], settings]), np.concatenate([done["states"], states])
    np.savez(path, settings=np.array(settings), states=states)
    print(name, len(settings), f"settings, {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    for model in ("relief", "no_relief", "one_value"):
        run(model)
