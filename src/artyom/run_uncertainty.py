"""How many adult colours of the real animal change because of inputs that are not known exactly? (notebook 05, section 9)

1. Noise of the juvenile colours. Its size is estimated from three consecutive ages around the start (days 195, 225, 260): the deviation of the
   middle one from the straight line between the others contains no steady change, only noise and fast fluctuations (an upper estimate of noise).
2. Unknown thickness. Every scale gets a random centre height and random border heights with the spreads used for the authors' lattice.
Both are propagated through the models with the published parameters. Needs the GPU for the resolved model.
Result: runs/real_lizard/uncertainty.npz"""
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

import drd_models as drd
import physical_skin as ps
import rd3d_reference as rd
import real_lizard as rl
import run_real_lizard as rr
import subscale_network as sn
import thin_layer_theory as tl


def start_position_noise(lizard):
    """Standard deviation of the start position on the (u, v, w) line caused by colour noise, and the spread of the positions themselves."""
    data = np.load("runs/real_lizard/colour_conversion.npz")
    position = lambda index: np.column_stack([lizard.lab(index), np.ones(lizard.n)]) @ data["coefficients"]
    days, (before, now, after) = lizard.days[[5, 6, 7]], (position(i) for i in (5, 6, 7))
    weight = (days[2] - days[1]) / (days[2] - days[0])
    deviation = now - (weight * before + (1 - weight) * after)
    robust = 1.4826 * np.median(np.abs(deviation - np.median(deviation)))
    return robust / np.sqrt(1 + weight ** 2 + (1 - weight) ** 2), now.std(), data["direction"]


def network(lizard, centre_heights, edge_height, pixel=8.0):
    skin = ps.LizardSkin(lizard, pixel=pixel, centre_heights=centre_heights, edge_height=edge_height)
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge", inside=skin.inside)
    return sn.galerkin_network(stiffness, volumes, skin.x, skin.y, np.where(volumes > 0, skin.cells, -1), lizard.n, 120 * np.sqrt(3) / 5, block=2)


if __name__ == "__main__":
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start = rr.start_states(lizard, lizard.parameters)
    noise, spread, direction = start_position_noise(lizard)
    print(f"start position: noise {noise:.3f}, spread over scales {spread:.3f}", flush=True)
    rng = np.random.default_rng(0)
    noisy = [start + direction[:, None] * noise * rng.standard_normal(lizard.n)[None] for _ in range(12)]
    out = {"noise": noise, "spread": spread}
    geometry = lizard.polygons()
    out["one_value_noise"] = np.array([rl.authors_scale_model(lizard, s, geometry)[0] for s in [start] + noisy])
    print("one-value model done", flush=True)
    if len(sys.argv) < 2:
        p = drd.read_control_file("runs/A_authors_example/controlFile.txt")
        sigma = np.full((1, 3), rr.SIGMA)
        base = network(lizard, rd.MEAN_CENTRE_HEIGHT, rd.MEAN_EDGE_HEIGHT)
        out["relief_noise"] = base.simulate_batch(np.array([start] + noisy), p, np.repeat(sigma, 13, axis=0))
        shape = ps.LizardSkin(lizard, pixel=8.0).thickness.shape
        results = []
        for _ in range(6):
            heights = rd.MEAN_CENTRE_HEIGHT + rd.ESTIMATED_SIGMA_CENTRE * rng.standard_normal(lizard.n)
            field = gaussian_filter(rng.standard_normal(shape), 9, mode="nearest")                  # same correlation length as RealPatch
            edge = np.maximum(rd.MEAN_EDGE_HEIGHT + rd.ESTIMATED_SIGMA_EDGE * field / field.std(), rd.top_height_for_thickness(5.0))
            results.append(network(lizard, heights, edge).simulate_batch(start, p, sigma)[0])
            print("thickness realisation done", flush=True)
        out["relief_thickness"] = np.array(results)
        np.savez("runs/real_lizard/uncertainty.npz", **out)
    use = lizard.far_from_border(2.0)
    green = lambda states: states[..., 1, :] > states[..., 0, :]
    for key in [k for k in out if getattr(out[k], "ndim", 0) == 3]:
        g = green(out[key])[:, use]
        if "noise" in key:
            print(f"{key}: colours changed by noise in the start {100 * np.mean(g[1:] != g[:1]):.1f}%; between two noisy starts {100 * np.mean([np.mean(g[i] != g[j]) for i in range(1, 13) for j in range(1, i)]):.1f}%")
        else:
            print(f"{key}: colours differ between two thickness realisations {100 * np.mean([np.mean(g[i] != g[j]) for i in range(len(g)) for j in range(i)]):.1f}%, from the average relief {100 * np.mean(g != green(out['relief_noise'][0])[None][:, use]):.1f}%")
