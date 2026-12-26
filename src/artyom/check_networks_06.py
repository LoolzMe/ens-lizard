"""Do the networks of notebook 06 for Figure 4 suffer from the start-up error found in notebook 07? They used the plain second-order stepper, with steps of 1 unit
(0.35 days) at first. Here the five nearly uniform test starts are repeated with 10 times shorter first steps. Added to notebook 07, not part of PROTOCOL_07.md.
CPU, from the folder Lizard:  python check_networks_06.py            Result: runs/time_steps/networks_06.npz"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import paper_2021 as pp
import run_06
import test_time_steps as tt

STEPS = {"as in notebook 06": (1.0, 4.0, 16.0), "ten times shorter first steps": (0.1, 1.0, 4.0)}


def job(arguments):
    across, seed, steps = arguments
    bumps = pp.Bumps(5.0)
    net = pp.network(bumps, pp.Tensor2D(bumps), across)
    c, info = pp.network_steady_state(net, bumps.start("uniform", seed), steps=steps)
    return pp.green_intensity(net.pixels @ c), info["rate"]


if __name__ == "__main__":
    bumps, stored = pp.Bumps(5.0), np.load(run_06.OUT / "bumps_5_uniform_100.npz")
    jobs = [(across, seed, steps) for across in (6, 4, 3) for steps in STEPS.values() for seed in range(100, 105)]
    with ProcessPoolExecutor(15) as pool:
        results = dict(zip(jobs, pool.map(job, jobs)))
    out = {}
    for across in (6, 4, 3):
        rows = []
        for i, seed in enumerate(range(100, 105)):
            same, short = (results[across, seed, steps][0] for steps in STEPS.values())
            old = stored[f"green_network_{across}"][i].astype(float)
            smooth = stored["green_smooth"][i].astype(float)
            rows.append([pp.compare(same, old, bumps)[0], pp.compare(short, old, bumps)[0], pp.compare(old, smooth, bumps)[0], pp.compare(short, smooth, bumps)[0]])
        out[f"network_{across}"] = rows = np.array(rows)
        print(f"network_{across}: scales with another colour, %, per start: repeated run {np.round(rows[:, 0], 1)}, shorter first steps {np.round(rows[:, 1], 1)} | "
              f"wrong against smooth 3D: before {rows[:, 2].mean():.1f}, with shorter steps {rows[:, 3].mean():.1f}")
    np.savez(tt.OUT / "networks_06.npz", **out)
