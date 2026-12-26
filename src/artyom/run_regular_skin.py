"""All models of run_04_05.py on the regular skin (all bumps identical). Needed to ask which scales change colour BECAUSE of uneven thickness:
colour on an uneven skin compared with the colour on the regular skin, for 3D and for every model (notebook 05, section 6). Same frozen code,
same start. This comparison is not in the protocol; it was added after the test runs. Result: runs/final/regular_skin.npz. GPU environment."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import drd_models as drd
import rd3d_reference as rd
import run_04_05 as run


class RegularSkin(run.LatticeSkin):
    def __init__(self):
        super().__init__(0)
        self.points = rd.read_vtk_structured_grid("runs/A_authors_example/grid_input.vtk")["points"]
        self.thickness = drd.thickness_map(self.points)


if __name__ == "__main__":
    skin = RegularSkin()
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        result, stiffness, volumes = run.common(skin, pool)
        result.update(run.closure(skin, stiffness, volumes, pool))
    np.savez("runs/final/regular_skin.npz", **result)
    print("done")
