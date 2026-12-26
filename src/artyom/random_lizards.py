"""
Random virtual lizards: every 2D method against the 3D simulation, from many random starts (PROTOCOL_08.md, notebook 08).

  python random_lizards.py 3D    <set> <first> <last>      3D simulations (GPU; several of these may run side by side)
  python random_lizards.py 2D    <set> <first> <last>      the 2D pixel models of the paper and ours (GPU)
  python random_lizards.py scale <set> <first> <last>      networks and the one-value-per-scale model (CPU, 16 cores)
  python random_lizards.py finer <set> <first> <last>      3D, Bradley and our tensor again on a grid twice as fine: how sure is the judge? (GPU)
  python random_lizards.py freeze                          once, before the test; the set 'test' refuses to run if a listed file changed

Sets: pilot (pieces of the one public juvenile), development, test (virtual lizards). A virtual lizard is one skin of about 65 scales in which everything
follows from its seed: scale layout, relief of the layer, and six starts, two of every kind. Results: runs/random_lizards/<set>_<number>_<part>.npz, finished parts are skipped.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sparse
from scipy.spatial import Voronoi

import drd_models as drd
import explicit_rd as er
import fem3d
import implicit_rd
import paper_2021 as p21
import paper_2022 as p22
import physical_skin as ps
import rd3d_reference as rd
import real_lizard as rl
import run_04_05 as earlier
import run_real_lizard as rr
import skin_to_model as sm
import thin_layer_theory as tl

OUT, PARAMETERS = Path("runs/random_lizards"), earlier.PARAMETERS
FILES = ("PROTOCOL_08.md", "random_lizards.py", "implicit_rd.py", "explicit_rd.py", "skin_to_model.py", "subscale_network.py", "thin_layer_theory.py", "fem3d.py", "fast_rd.py", "drd_models.py",
         "physical_skin.py", "real_lizard.py", "run_real_lizard.py", "rd3d_reference.py", "run_04_05.py", "paper_2021.py", "paper_2022.py", "scale_closure.py",
         "random_bumps.py", "check_first_steps.py", "run_06.py", "check_consistency.py", "evidence.py", "fit_one_value.py",
         "runs/A_authors_example/controlFile.txt", "runs/real_lizard/colour_conversion.npz", "runs/random_lizards/one_value.json")
STARTS = ("juvenile", "coin flip", "nearly uniform")
PILOT = (0, 9, 20, 30)                                                       # windows of the real animal: neck, back, flank, tail
SPACINGS = {"network 30": 1.75, "network 60": 1.25, "network 120": 0.875}    # node spacing / front width; names: values per scale
ONE_VALUE = OUT / "one_value.json"                                           # coupling of the one-value model, fitted to 3D on the development lizards
JUDGE_DAYS = 2.0                                                             # time step of the 3D runs, half of what the network uses
MODELS_2D = ("Fick-Jacobs", "Bradley", "Bradley FE", "tensor")


# ---------------------------------------------------------------------------------------------------------------- skins and starts
def scale_centres(rng, margin=600.0):
    """Irregular scale centres in the window and `margin` around it: a hexagonal lattice, every centre displaced at random by 13% of the spacing. This gives the
    spread of scale areas of the real animal (12%)."""
    return ps.relaxed_random_centres(ps.PATCH_WIDTH + 2 * margin, ps.PATCH_HEIGHT + 2 * margin, rd.SCALE_SPACING, 0.13, rng) - margin


def on_line(position):
    """States (3, scales) on the green-black line of the model; position 0 is the uniform steady state, negative values are brown to black."""
    direction = np.load("runs/real_lizard/colour_conversion.npz")["direction"]
    return drd.homogeneous_steady_state(PARAMETERS)[:, None] + direction[:, None] * position


def juvenile_colours(centres, rng):
    """Positions on the green-black line like those of the real juvenile: brown, a light spot with a dark rim for every 66 scales, noise from scale to scale."""
    unit = centres / rd.SCALE_SPACING
    low, high = unit.min(0), unit.max(0)
    spots = []
    for spot in rng.uniform(low, high, (400, 2)):                            # random places, at least 4 scales apart
        if len(spots) < len(centres) / 66 and all(np.linalg.norm(spot - other) > 4 for other in spots):
            spots.append(spot)
    distance = np.linalg.norm(unit[:, None] - np.array(spots), axis=2).min(1)
    return -0.95 + 0.25 * (distance < 1.3) - 0.25 * ((distance >= 1.3) & (distance < 3)) + 0.1 * rng.standard_normal(len(centres))


def random_start(kind, centres, rng):
    """(3 species, scales): one random start of one kind of STARTS."""
    n = len(centres)
    if kind == "juvenile":
        return on_line(juvenile_colours(centres, rng))
    if kind == "coin flip":
        return np.where(rng.random(n) < 0.5, p21.GREEN[:, None], p21.BLACK[:, None])
    return drd.homogeneous_steady_state(PARAMETERS)[:, None] * (1 + 0.01 * rng.standard_normal((3, n)))


def virtual_lizard(seed, pixel=ps.PATCH_PIXEL, layers=6):
    """Skin with .points, .x, .y, .cells, .n_scales, .scored, .centres and .starts (6, 3, scales): two starts of every kind, in the order of STARTS.
    pixel, layers: resolution of the grid."""
    centres, rng = scale_centres(np.random.default_rng([8, seed])), np.random.default_rng([9, seed])
    starts = np.stack([random_start(kind, centres, rng) for kind in STARTS for _ in range(2)])
    layout = SimpleNamespace(centres=centres - 0.5, spacing=lambda: 120 * np.sqrt(3))                 # ps.RealPatch adds the 0.5; this spacing means 'already in grid units'
    skin = ps.RealPatch(layout, (0.0, 0.0), starts[0], 10000 + seed, layers, pixel)
    skin.centres, skin.starts = centres, starts[:, :, skin.scale_ids]
    return skin


def juvenile_piece(number, pixel=ps.PATCH_PIXEL, layers=6):
    """Piece of the only public juvenile: its own layout and colours, random relief."""
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = PARAMETERS["initTime"], PARAMETERS["finalTime"]
    window = np.array(ps.patch_windows(lizard)[PILOT[number]])
    skin = ps.RealPatch(lizard, window, rr.start_states(lizard, lizard.parameters), 9000 + number, layers, pixel)
    skin.centres = (lizard.centres + 0.5) * 120 * np.sqrt(3) / lizard.spacing() - window
    skin.starts = skin.start[None]
    return skin


def load_skin(group, number, **resolution):
    """resolution: pixel and layers, for another grid. Development numbers stay below 100: number 100 would be test lizard 0."""
    if group == "pilot":
        return juvenile_piece(number, **resolution)
    return virtual_lizard(number + {"development": 0, "test": 100}[group], **resolution)


# ---------------------------------------------------------------------------------------------------------------- 3D and 2D pixel models
def averages(c, cells, volumes, skin):
    """(starts, 3, scales) from nodal values (nodes, 3, starts)."""
    return np.stack([p22.average_over_scales(c[:, :, m], cells, volumes, skin.n_scales) for m in range(c.shape[2])])


def run_3d(skin, days=JUDGE_DAYS, tolerance=1e-6):
    """The judge: trilinear finite elements between the two surfaces, all starts at once."""
    stiffness, volumes = fem3d.assemble(skin.points)
    cells = np.tile(skin.cells, len(skin.points))
    layer = implicit_rd.Layer3D(skin.points, stiffness, volumes, len(skin.starts))
    c = layer.simulate(skin.starts[:, :, cells].transpose(2, 1, 0), PARAMETERS, sm.time_steps(PARAMETERS, days), tolerance=tolerance)
    return averages(c, cells, volumes, skin)


def authors_scheme(skin, bradley=True):
    """The 2D scheme of the 2021 paper as programmed by its authors: h (Dx cxx + Dy cyy) + d(h Dx)/dx cx + d(h Dy)/dy cy, divided by h, central differences.
    Theirs has a flat bottom; here D = 1 / (1 + m'^2 + h'^2 / 12) with the middle surface m, which is the same formula. Walls: the authors copy the edge value to a
    pixel beyond the edge, so their window ends half a pixel outside. Here the value beyond is the mirror image, so the window is the same as in all other models.
    Returns (operator, volumes)."""
    bottom, top = skin.points[0, ..., 2], skin.points[-1, ..., 2]
    h, m, d = top - bottom, (top + bottom) / 2, skin.x[1] - skin.x[0]
    index = np.arange(h.size).reshape(h.shape)
    mirrored, neighbours, rates = np.pad(index, 1, mode="reflect"), [], []
    for axis in (0, 1):
        diffusivity = 1 / (1 + np.gradient(m, d, axis=axis) ** 2 + np.gradient(h, d, axis=axis) ** 2 / 12) if bradley else np.ones_like(h)
        drift = np.gradient(h * diffusivity, d, axis=axis) / h
        for step in (1, -1):
            neighbours.append(np.roll(mirrored, -step, axis)[1:-1, 1:-1].ravel())
            rates.append((diffusivity / d ** 2 + step * drift / (2 * d)).ravel())
    matrix = sparse.coo_matrix((np.concatenate(rates), (np.tile(index.ravel(), 4), np.concatenate(neighbours))), shape=(h.size,) * 2)
    return er.Operator(matrix), h.ravel() * drd.control_volume_areas(skin.x, skin.y).ravel()


def pixel_operator(skin, name):
    """(operator, volumes) of one of MODELS_2D, one value per pixel. Paper 2021: 'Fick-Jacobs' and 'Bradley' with the authors' scheme, 'Bradley FE' with our finite
    elements. Ours: 'tensor'."""
    if name in ("Fick-Jacobs", "Bradley"):
        return authors_scheme(skin, name == "Bradley")
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge" if name == "tensor" else "bradley_diagonal")
    return er.from_stiffness(stiffness, volumes), volumes


def run_2d(skin, name, days=4.0):
    """All starts at once, second order in time (RKL2)."""
    operator, volumes = pixel_operator(skin, name)
    diffusion = drd.diffusion_coefficients(PARAMETERS) * p22.SIGMA / drd.rd_length_per_grid_unit(PARAMETERS) ** 2
    day, total = PARAMETERS["gdt"], PARAMETERS["finalTime"] - PARAMETERS["initTime"]
    stepper = er.Stepper(operator, diffusion, PARAMETERS, len(skin.starts), "single")                 # double precision changes the result by less than 0.001%
    c = stepper.run(skin.starts[:, :, skin.cells].transpose(2, 1, 0), day * days, day * total, growth=p22.day_growth(PARAMETERS), check=100)[0]
    return averages(c, skin.cells, volumes, skin)


# ---------------------------------------------------------------------------------------------------------------- a few values, or one value, per scale
def run_networks(skin):
    """{name: states} of the tool skin_to_model.py with three node spacings, and the number of values per scale."""
    model, out = sm.SkinModel(skin.x, skin.y, skin.points[0, ..., 2], skin.points[-1, ..., 2], PARAMETERS, scales=skin.cells), {}
    for name, spacing in SPACINGS.items():
        network = model._network(spacing * sm.front_width(PARAMETERS))
        out[name] = np.stack([model.run(start, network)["scales"] for start in skin.starts])
        out[f"values {name}"] = network.n / skin.n_scales
    return out


def shared_edges(skin):
    """Pairs of neighbouring scales, the length of their common border (Voronoi diagram) and the areas of all scales, everything inside the window."""
    diagram, pairs, lengths = Voronoi(skin.centres), [], []
    number = np.full(len(skin.centres), -1)
    number[skin.scale_ids] = np.arange(skin.n_scales)
    for (a, b), ends in zip(diagram.ridge_points, diagram.ridge_vertices):
        if -1 not in ends and number[a] >= 0 and number[b] >= 0:
            first, last = diagram.vertices[ends]
            points = first + np.linspace(0, 1, 200)[:, None] * (last - first)
            inside = ((points >= 0) & (points <= (ps.PATCH_WIDTH, ps.PATCH_HEIGHT))).all(1).mean()    # share of the border that lies in the window
            if inside > 0:
                pairs.append((number[a], number[b]))
                lengths.append(inside * np.linalg.norm(last - first))
    return np.array(pairs), np.array(lengths), np.bincount(skin.cells, weights=drd.control_volume_areas(skin.x, skin.y).ravel())


def run_one_value(skin, short, long):
    """The 2022 paper's model (Equations 17-21): one value per scale, exchange proportional to the border length, the same for all borders.
    short, long: border factor P for (u, v) and for w. First order in time; steps of 1/4 day, because steps of 1 day cost 3.6% colour error for nearly uniform starts."""
    pairs, lengths, areas = shared_edges(skin)
    unit, borders = drd.rd_length_per_grid_unit(PARAMETERS), np.zeros((skin.n_scales, skin.n_scales))
    borders[pairs[:, 0], pairs[:, 1]] = borders[pairs[:, 1], pairs[:, 0]] = lengths * unit
    laplacian = sparse.csr_matrix(np.diag(borders.sum(1)) - borders)
    diffusion = drd.diffusion_coefficients(PARAMETERS) * [short, short, long]
    return np.stack([rl.integrate_network(laplacian, areas * unit ** 2, start, PARAMETERS, diffusion, dt=0.25)[0] for start in skin.starts])


# ---------------------------------------------------------------------------------------------------------------- the judge itself
def run_finer(group, number, skin):
    """The same lizard on a grid twice as fine in every direction; first start of every kind. Averages in the order of the scales of `skin`."""
    fine = load_skin(group, number, pixel=3.0, layers=11)
    fine.starts = fine.starts[::2]
    place = {scale: i for i, scale in enumerate(fine.scale_ids)}
    order = [place.get(scale, -1) for scale in skin.scale_ids]                                        # -1: a sliver at the edge that the finer grid does not have (never a scored scale)
    return {"3D finer": run_3d(fine)[:, :, order], "Bradley finer": run_2d(fine, "Bradley")[:, :, order], "tensor finer": run_2d(fine, "tensor")[:, :, order]}


# ---------------------------------------------------------------------------------------------------------------- runs
def path_of(group, number, part):
    return OUT / f"{group}_{number:03d}_{part}.npz"


def job(arguments):
    """One part of one lizard."""
    part, group, number = arguments
    path = path_of(group, number, part)
    if path.exists():
        return
    begin, skin = time.time(), load_skin(group, number)
    if part == "3D":
        pairs = p22.neighbour_pairs(skin.cells, skin.points.shape[1:3])
        out = {"3D": run_3d(skin), "starts": skin.starts, "scored": skin.scored, "pairs": pairs, "centres": skin.centres[skin.scale_ids]}
    elif part == "2D":
        out = {name: run_2d(skin, name) for name in MODELS_2D}
    elif part == "finer":
        out = run_finer(group, number, skin)
    elif part == "scale":
        out = run_networks(skin)
        out["one value"] = run_one_value(skin, *json.loads(ONE_VALUE.read_text())["short, long"])
    np.savez_compressed(path, **out, seconds=time.time() - begin)
    print(f"{path.stem}: {time.time() - begin:.0f} s", flush=True)


def digest(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def frozen():
    """Time of the freeze and the files that changed since."""
    record = json.loads((OUT / "freeze.json").read_text())
    return record["time"], [name for name, value in record["files"].items() if digest(name) != value]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "freeze":
        if (OUT / "freeze.json").exists():
            sys.exit("already frozen")
        (OUT / "freeze.json").write_text(json.dumps({"time": time.strftime("%F %T"), "files": {name: digest(name) for name in FILES}}, indent=1))
        print("frozen")
    else:
        part, group, first, last = sys.argv[1:]
        if group == "test" and frozen()[1]:
            sys.exit(f"changed since the freeze: {frozen()[1]}")
        jobs = [(part, group, number) for number in range(int(first), int(last) + 1)]
        if part == "scale":
            with ProcessPoolExecutor(16) as pool:
                list(pool.map(job, jobs))
        else:
            for arguments in jobs:
                job(arguments)
