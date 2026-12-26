"""Can uncertain inputs explain the error on the real animal? (notebook 05, section 9; exploratory, decided after the final test was opened)

Jahanbakhsh & Milinkovitch 2022 add up two sensitivities (8.5% from unknown skin thickness, 15.1 to 16.1% from the measurement of the juvenile
colours) and conclude that they explain the error of 23.6%. Here the combination is simulated directly: every member of an ensemble gets its own
noisy juvenile colours AND its own random skin thickness. If the model were right and only the inputs were uncertain, the animal would look like one more member.

Noise: independent for every scale, which changes the pattern more than spatially correlated noise of the same size and therefore favours the authors'
explanation. Two sizes:
  measured  deviation of a scale from the straight line between the ages before and after (four triples of ages). Real fast changes are included, so this
            rather overestimates the noise.
  largest   the largest of the authors' own estimates: juvenile colours that differ by 3.98% of the green-black distance on average.
Thickness: random centre and border heights with the spreads used everywhere in this project.
Result: runs/real_lizard/ensemble.npz. Needs the GPU environment for the resolved model."""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter

import drd_models as drd
import physical_skin as ps
import rd3d_reference as rd
import real_lizard as rl
import run_real_lizard as rr
import subscale_network as sn
import thin_layer_theory as tl

ONE_VALUE_MEMBERS = 100                                                           # per noise size
RESOLVED = {"published": (1.0, 1.0, 8, {"measured": 4, "largest": 4}), "tuned": (0.125, 0.5, 4, {"measured": 4})}   # short, long, thickness draws, starts per draw
GREEN_BLACK = 1.12                                                                # distance of the adult colours in units of the start position


def noise_sizes(lizard):
    """Standard deviation of the start position for the two noise sizes, and the direction of the position in (u, v, w)."""
    data = np.load("runs/real_lizard/colour_conversion.npz")
    position = [np.column_stack([lizard.lab(i), np.ones(lizard.n)]) @ data["coefficients"] for i in range(8)]
    sizes = []
    for middle in (3, 4, 5, 6):
        before, now, after = lizard.days[middle - 1:middle + 2]
        weight = (after - now) / (after - before)
        deviation = position[middle] - weight * position[middle - 1] - (1 - weight) * position[middle + 1]
        sizes.append(deviation.std() / np.sqrt(1 + weight ** 2 + (1 - weight) ** 2))
    return {"measured": float(np.mean(sizes)), "largest": 0.0398 * GREEN_BLACK / np.sqrt(2 / np.pi)}, data["direction"]      # mean |x| = sqrt(2 / pi) sd


def noisy_starts(start, size, direction, count, rng):
    return start[None] + direction[None, :, None] * size * rng.standard_normal((count, 1, start.shape[1]))


def one_value_member(arguments):
    lizard, geometry, start = arguments
    return rl.authors_scale_model(lizard, start, geometry)[0]


def random_relief(lizard, shape, rng):
    heights = rd.MEAN_CENTRE_HEIGHT + rd.ESTIMATED_SIGMA_CENTRE * rng.standard_normal(lizard.n)
    field = gaussian_filter(rng.standard_normal(shape), 9, mode="nearest")
    edge = np.maximum(rd.MEAN_EDGE_HEIGHT + rd.ESTIMATED_SIGMA_EDGE * field / field.std(), rd.top_height_for_thickness(5.0))
    return heights, edge


def network(lizard, heights, edge, across, pixel=8.0):
    skin = ps.LizardSkin(lizard, pixel=pixel, centre_heights=heights, edge_height=edge)
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge", inside=skin.inside)
    return sn.galerkin_network(stiffness, volumes, skin.x, skin.y, np.where(volumes > 0, skin.cells, -1), lizard.n, 120 * np.sqrt(3) / across, block=2 if across <= 6 else 1)


if __name__ == "__main__":
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start = rr.start_states(lizard, lizard.parameters)
    sizes, direction = noise_sizes(lizard)
    print("noise of the start position:", {k: round(v, 4) for k, v in sizes.items()}, flush=True)
    rng, out = np.random.default_rng(0), {f"noise_{name}": size for name, size in sizes.items()}
    begin, geometry = time.time(), lizard.polygons()
    starts = [start] + [s for size in sizes.values() for s in noisy_starts(start, size, direction, ONE_VALUE_MEMBERS, rng)]
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        states = np.array(list(pool.map(one_value_member, [(lizard, geometry, s) for s in starts])))
    out["one_value_central"] = states[0]
    for i, name in enumerate(sizes):
        out[f"one_value_{name}"] = states[1 + i * ONE_VALUE_MEMBERS:1 + (i + 1) * ONE_VALUE_MEMBERS]
    np.savez("runs/real_lizard/ensemble.npz", **out)
    print(f"one-value model: {time.time() - begin:.0f} s", flush=True)
    p, shape = drd.read_control_file("runs/A_authors_example/controlFile.txt"), ps.LizardSkin(lizard, pixel=8.0).thickness.shape
    for setting, (short, long, reliefs, counts) in RESOLVED.items():
        begin, across, sigma = time.time(), rr.nodes_across(short), rr.SIGMA * np.array([[short, short, long]])
        out[f"relief_{setting}_central"] = network(lizard, rd.MEAN_CENTRE_HEIGHT, rd.MEAN_EDGE_HEIGHT, across).simulate_batch(start[None], p, sigma)[0]
        members = {name: [] for name in counts}
        for draw in range(reliefs):
            starts = np.concatenate([noisy_starts(start, sizes[name], direction, count, rng) for name, count in counts.items()])
            states = network(lizard, *random_relief(lizard, shape, rng), across).simulate_batch(starts, p, np.repeat(sigma, len(starts), axis=0))
            position = 0
            for name, count in counts.items():
                members[name].append(states[position:position + count])
                position += count
            print(f"   {setting}: relief {draw + 1} of {reliefs}, {time.time() - begin:.0f} s", flush=True)
            for name in counts:
                out[f"relief_{setting}_{name}"] = np.concatenate(members[name])
            np.savez("runs/real_lizard/ensemble.npz", **out)
    print("done", flush=True)
