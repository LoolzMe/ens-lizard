"""The experiment of Jahanbakhsh & Milinkovitch 2022 (Fig. 5D) repeated with the sub-scale network: how much does uneven skin thickness change
the adult pattern? 1000 random lattice skins (seeds 1000-1999), each compared with the regular skin. CPU only.
Same recipe for the heights as everywhere in this project (the authors did not publish their spreads; ours are estimated from their Fig. 5C).
Result: runs/final/thousand_skins.npz"""
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import rd3d_reference as rd
import run_04_05 as run
import subscale_network as sn
import thin_layer_theory as tl


def one(seed):
    skin = run.LatticeSkin(0 if seed is None else seed)
    points = rd.read_vtk_structured_grid("runs/A_authors_example/grid_input.vtk")["points"] if seed is None else skin.points
    stiffness, volumes = tl.thin_layer_operator(points, "wedge")
    network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, skin.cells, skin.n_scales, rd.SCALE_SPACING / 6, block=2)
    return network.simulate(skin.start, run.PARAMETERS, tolerance=1e-6)[0]


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    begin = time.time()
    with ProcessPoolExecutor(24, mp_context=multiprocessing.get_context("spawn")) as pool:
        regular = pool.submit(one, None).result()
        states = np.array(list(pool.map(one, range(1000, 1000 + count), chunksize=4)))
    np.savez("runs/final/thousand_skins.npz", regular=regular, states=states, seconds=time.time() - begin)
    print(count, f"skins in {time.time() - begin:.0f} s")
