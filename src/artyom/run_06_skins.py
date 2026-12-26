"""Growing skins for notebook 06 (PROTOCOL_06.md): 3D against its reductions, scored with the measures of the 2022 paper. GPU environment.

  python run_06_skins.py skin 50 51 ...      lattice skins with random heights; seeds 0-49 are used up, new ones start at 50
  python run_06_skins.py patch 23 24 ...     windows of the real scale layout; 0-22 are used up, 23-31 are left

Results: runs/paper_test/<skin|patch>_<number>.npz with the scale averages (3, scales) of every model; finished cases are skipped."""
import sys
import time

import numpy as np

import explicit_rd as er
import fem3d
import paper_2022 as p22
import rd3d_reference as rd
import run_04_05 as earlier
import run_06
import subscale_network as sn
import thin_layer_theory as tl

NEW = {"skin": 50, "patch": 23}
REDUCTIONS = ("fick_jacobs", "bradley_diagonal", "wedge")


def load_skin(kind, number):
    """Skin with .points, .x, .y, .cells, .n_scales, .start, .scored, and its parameters."""
    if kind == "skin":
        return earlier.LatticeSkin(number), earlier.PARAMETERS
    import physical_skin as ps
    import real_lizard as rl
    import run_real_lizard as rr
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    return ps.RealPatch(lizard, ps.patch_windows(lizard)[number], rr.start_states(lizard, lizard.parameters), number), earlier.PARAMETERS


def run_case(kind, number, reference_days=4.0):
    path = run_06.OUT / f"{kind}_{number:03d}.npz"
    if path.exists():
        return
    skin, p = load_skin(kind, number)
    layers = skin.points.shape[0]
    pairs = p22.neighbour_pairs(skin.cells, skin.points.shape[1:3])
    out = {"scored": skin.scored, "pairs": pairs, "start": skin.start}

    def keep(name, states, seconds):
        out[name], out[f"seconds_{name}"] = states, seconds
        score = "" if name == "3D" else np.round(100 * p22.measures(states, out["3D"], pairs, skin.scored), 1)
        print(f"{path.stem} {name}: {seconds:.1f} s {score}", flush=True)
    stiffness, mass = fem3d.assemble(skin.points)
    c, seconds = p22.run_pixels(er.from_stiffness(stiffness, mass), skin.start[:, np.tile(skin.cells, layers)].T, p, reference_days)
    keep("3D", p22.average_over_scales(c, np.tile(skin.cells, layers), mass, skin.n_scales), seconds)
    for name in REDUCTIONS:
        k, v = tl.thin_layer_operator(skin.points, name)
        c, seconds = p22.run_pixels(er.from_stiffness(k, v), skin.start[:, skin.cells].T, p, reference_days)
        keep(name, p22.average_over_scales(c, skin.cells, v, skin.n_scales), seconds)
    net = sn.galerkin_network(k, v, skin.x, skin.y, skin.cells, skin.n_scales, rd.SCALE_SPACING / 6)      # k, v: full tensor, the last of the reductions
    out["values_per_scale"] = net.n / skin.n_scales
    begin = time.perf_counter()
    states = net.simulate(skin.start, p)[0]
    keep("network_first_order_1_day", states, time.perf_counter() - begin)
    keep("network_4_days", *p22.run_network(net, skin.start, p, 4.0))
    np.savez_compressed(path, **out)


if __name__ == "__main__":
    kind, numbers = sys.argv[1], [int(a) for a in sys.argv[2:]]
    if max(numbers) >= NEW[kind]:
        run_06.check_freeze()
    for number in numbers:
        run_case(kind, number)
