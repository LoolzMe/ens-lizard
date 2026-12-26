"""A prediction that photographs can test (notebook 05, section 8; exploratory): how often does the green-black boundary cut through a scale?
The whole animal is simulated with the published short-range diffusion and with the weaker one that describes its colours best, and the share of
green area is measured inside every scale. Result: runs/real_lizard/two_coloured.npz. GPU environment."""
import time

import numpy as np
import scipy.sparse as sparse

import drd_models as drd
import physical_skin as ps
import real_lizard as rl
import run_real_lizard as rr
import subscale_network as sn
import thin_layer_theory as tl

SETTINGS = {"published": (1.0, 1.0), "tuned": (0.125, 0.5)}                        # factors on short- and long-range diffusion
WINDOW = (slice(300, 500), slice(1000, 1300))                                      # rows and columns of the pixel grid kept as a picture

if __name__ == "__main__":
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start, p = rr.start_states(lizard, lizard.parameters), drd.read_control_file("runs/A_authors_example/controlFile.txt")
    skin = ps.LizardSkin(lizard, pixel=8.0)
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge", inside=skin.inside)
    active, shape = volumes > 0, skin.inside.shape
    owner = skin.cells[active]
    total = np.maximum(np.bincount(owner, minlength=lizard.n), 1)
    out = {"cells": skin.cells.reshape(shape)[WINDOW]}
    for name, (short, long) in SETTINGS.items():
        begin = time.time()
        spacing = 120 * np.sqrt(3) / max(rr.nodes_across(short), 6)
        network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, np.where(active, skin.cells, -1), lizard.n, spacing)
        nodal = network.start(start)
        network.start, network.to_scales = (lambda values: values), sparse.identity(network.n, format="csr")      # read out the nodes themselves
        u, v, _ = (network.quadrature @ network.simulate_batch(nodal, p, rr.SIGMA * np.array([[short, short, long]]))[0].T).T
        out[f"{name}_green_share"] = np.bincount(owner, weights=(v > u).astype(float), minlength=lizard.n) / total
        picture = np.zeros(shape, np.float32)
        picture[active.reshape(shape)] = np.clip((v - u) / (v + u) + 0.5, 0, 1)
        out[f"{name}_picture"] = picture[WINDOW]
        print(name, f"{time.time() - begin:.0f} s", flush=True)
    np.savez_compressed("runs/real_lizard/two_coloured.npz", **out)
