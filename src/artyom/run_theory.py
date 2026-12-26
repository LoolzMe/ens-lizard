"""Numbers behind the theory section of notebook 04 (scale_theory.py): eigenvalues of the resolved skin and of the reduced models, and
the two bounds on the number of values per scale. Development skins only. CPU, a few minutes. Result: runs/final/theory.npz"""
import numpy as np
from scipy.spatial import cKDTree

import drd_models as drd
import rd3d_reference as rd
import run_04_05 as run
import scale_closure as sc
import scale_theory as theory
import subscale_network as sn
import thin_layer_theory as tl

p = run.PARAMETERS
out = {}
skin = run.LatticeSkin(0)
regular = rd.read_vtk_structured_grid("runs/A_authors_example/grid_input.vtk")["points"]
for name, points in (("regular", regular), ("uneven", rd.heterogeneous_points(regular, rd.ESTIMATED_SIGMA_CENTRE, rd.ESTIMATED_SIGMA_EDGE, 5)[0])):
    stiffness, volumes = tl.thin_layer_operator(points, "wedge")
    out[f"skin_{name}"] = theory.skin_eigenvalues(stiffness, volumes, p, 700)
    spacing = rd.SCALE_SPACING
    for across in (1, 2, 3, 4):
        nodes = skin.centres if across == 1 else sn.lattice_nodes(skin.x, skin.y, skin.centres[0], spacing / across, margin=0.25 * spacing / across)
        network = sn.clamped_network(stiffness, volumes, skin.x, skin.y, skin.cells, 64, nodes, spacing / across)
        out[f"clamped_{across}_{name}"] = theory.network_eigenvalues(network.stiffness, network.mass, p)
    for across in (1, 2, 3, 4, 5):
        network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, skin.cells, 64, spacing / across)
        out[f"cells_{across}_{name}"] = theory.network_eigenvalues(network.stiffness, network.mass, p)
    print(name, "eigenvalues done", flush=True)
    if name == "regular":
        out["threshold"] = theory.determining_threshold(p)
        rng = np.random.default_rng(0)
        whole = np.nonzero(np.bincount(skin.cells, weights=volumes) > 0.95 * np.median(np.bincount(skin.cells, weights=volumes)))[0]
        out["mu_1"] = theory.cell_eigenvalues(stiffness, volumes, skin.cells, whole, p)
        for across in (2, 3, 4, 5, 6, 7):
            owner, cells = theory.sub_cells(skin.x, skin.y, skin.centres[0], spacing / across, 60, rng)
            out[f"mu_{across}"] = theory.cell_eigenvalues(stiffness, volumes, owner, cells, p)
        print("threshold", out["threshold"], {k: (round(float(np.median(v)), 4), round(float(v.min()), 4)) for k, v in out.items() if k.startswith("mu_")}, flush=True)
days = np.array([225, 250, 275, 300, 325, 350, 400, 450, 500, 600, 800, 1000, 1300, 1693])
out["days"], out["growth"] = days, drd.coupling_growth_factor(days, p)
for key in ("skin_regular", "skin_uneven", "clamped_1_regular", "clamped_1_uneven"):
    out[f"unstable_{key}"] = np.array([(theory.growth_rates(out[key], p, s) > 0).sum() for s in out["growth"]])
    print(key, out[f"unstable_{key}"])
np.savez("runs/final/theory.npz", **out)
