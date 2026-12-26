"""Real animal with thinner borders between the scales instead of weaker short-range diffusion (notebook 05, section 8; exploratory).

The tuned resolved model matches the average colour of a scale best with 1/8 of the published short-range diffusion, but it then draws patterns INSIDE
the scales, which real adult scales do not have. The physical alternative is a stronger barrier: here Du and Dv keep their published values, and the two
tuned numbers are the border thickness (published: 0.32 of the summit thickness) and the long-range factor. Same number of tuned values, same folds and
same score as in section 7. Result: runs/real_lizard/borders.npz (settings: border ratio, long factor). GPU environment."""
import time

import numpy as np
import scipy.sparse as sparse

import drd_models as drd
import physical_skin as ps
import rd3d_reference as rd
import real_lizard as rl
import run_real_lizard as rr
import subscale_network as sn
import thin_layer_theory as tl

SUMMIT = 51.29                                                                    # thickness at the summits, grid units
RATIOS = (0.6, 0.45, 0.32, 0.2, 0.12, 0.07)
LONG = 2.0 ** np.arange(-2, 1.51, 0.5)
ACROSS = 8                                                                        # nodes per scale spacing

if __name__ == "__main__":
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start, p = rr.start_states(lizard, lizard.parameters), drd.read_control_file("runs/A_authors_example/controlFile.txt")
    settings, states, shares, begin = [], [], [], time.time()
    for ratio in RATIOS:
        skin = ps.LizardSkin(lizard, pixel=8.0, edge_height=rd.top_height_for_thickness(ratio * SUMMIT))
        stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge", inside=skin.inside)
        active = volumes > 0
        network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, np.where(active, skin.cells, -1), lizard.n, 120 * np.sqrt(3) / ACROSS, block=1)
        owner, nodal, averages = skin.cells[active], network.start(start), network.to_scales
        total = np.maximum(np.bincount(owner, minlength=lizard.n), 1)
        network.start, network.to_scales = (lambda values: values), sparse.identity(network.n, format="csr")        # read out the nodes themselves
        sigmas = rr.SIGMA * np.column_stack([np.ones(len(LONG)), np.ones(len(LONG)), LONG])
        for long, field in zip(LONG, network.simulate_batch(nodal, p, sigmas)):
            u, v = network.quadrature @ field[0], network.quadrature @ field[1]
            settings.append((ratio, long))
            states.append(np.stack([averages @ field[k] for k in range(3)]))
            share = np.bincount(owner, weights=(v > u).astype(float), minlength=lizard.n) / total
            shares.append(np.minimum(share, 1 - share))
        np.savez("runs/real_lizard/borders.npz", settings=settings, states=states, other_colour=shares)
        print(f"border ratio {ratio}: {network.n} nodes, {time.time() - begin:.0f} s", flush=True)
    import score_real_lizard as srl
    comparison = srl.Comparison()
    wrong, use = 100 * comparison.wrong(np.array(states))[:, comparison.use].mean(axis=1), comparison.use
    for i, (ratio, long) in enumerate(settings):
        print(f"border {ratio:4.2f}, long {long:4.2f}: wrong {wrong[i]:.1f}%, two-coloured {100 * np.mean(shares[i][use] > 0.1):.0f}%")
