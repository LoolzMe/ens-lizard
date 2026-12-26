"""Verification of the special solver behind test B of notebook 04 (scale_closure.AverageExchangeModel), on development skin 0. GPU.
1. Internal diffusion x 10^4 makes every scale uniform: the result must equal the one-value-per-scale model with the same couplings.
2. Without reactions and decay the total amount of each species must stay constant.
Result: runs/final/verify_denial.npz"""
import numpy as np

import drd_models as drd
import fast_rd as fr
import rd3d_reference as rd
import run_04_05 as run
import scale_closure as sc
import thin_layer_theory as tl

skin = run.LatticeSkin(0)
stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge")
_, pairs = sc.border_flux_operator(stiffness, skin.cells)
couplings = drd.conductance_matrix(stiffness, rd.scale_core_labels(skin.points, skin.centres).ravel(), 64)[0][pairs[:, 0], pairs[:, 1]]
couplings = np.where(drd.neighbour_conductances(skin.centres)[pairs[:, 0], pairs[:, 1]] > 0, couplings, 0.0)
start = fr.constant_per_cell(skin.cells, skin.start)
model = sc.AverageExchangeModel(stiffness * 1e4, volumes, skin.cells, pairs)
mixed = run.averages(model.simulate(start, run.PARAMETERS, np.tile(couplings, (1, 3, 1))), skin.cells, volumes, 64)[:, :, 0]
scale_volumes = np.bincount(skin.cells, weights=volumes)
one_value = sc.ScaleModel(run.PARAMETERS, scale_volumes, pairs).run(skin.start, couplings)
print(f"well-mixed limit against the one-value model: largest difference {np.abs(mixed - one_value).max():.1e}, E_sbs {100 * sc.pattern_error(mixed, one_value):.3f}%, colours differ {100 * sc.wrong_colour(mixed, one_value):.1f}%")
inert = dict(run.PARAMETERS, **{k: 0.0 for k in ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "cu", "cv", "cw")})
model = sc.AverageExchangeModel(stiffness, volumes, skin.cells, pairs)
final = model.simulate(start, inert, np.tile(couplings, (1, 3, 1)))[:, :, 0]
drift = np.abs((volumes @ final) / (volumes @ start) - 1).max()
print(f"without reactions: relative change of the total amount {drift:.1e}")
np.savez("runs/final/verify_denial.npz", largest_difference=np.abs(mixed - one_value).max(), error=sc.pattern_error(mixed, one_value), colours=sc.wrong_colour(mixed, one_value), drift=drift)
