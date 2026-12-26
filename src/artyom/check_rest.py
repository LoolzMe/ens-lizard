"""Five of the 126 runs for the nine border thicknesses (notebook 06) were still changing slowly at the time limit of 60,000 units, all at the two thickest
borders. This repeats them exactly as in the test, but with a limit of 400,000, and compares the end states. Added after the
test, not part of PROTOCOL_06.md. GPU environment, from the folder Lizard:  python check_rest.py"""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import paper_2021 as pp
import run_06

LIMIT, KINDS = 400000.0, ("uniform", "random")


def network(border):
    bumps = pp.Bumps(float(border))
    net = pp.network(bumps, pp.Tensor2D(bumps), 3)
    c, info = pp.network_steady_state(net, bumps.start("uniform", 110), t_max=LIMIT)
    return pp.green_intensity(net.pixels @ c)[None], info


if __name__ == "__main__":
    table, begin = {}, time.time()

    def compare(name, border, greens, info):
        bumps, stored = pp.Bumps(float(border)), np.load(run_06.OUT / f"bumps_{border}_both_110.npz")[f"green_{name}"].astype(float)
        scores = np.array([pp.compare(a, b, bumps) for a, b in zip(stored, greens)])
        table[f"{name}_{border}"] = np.array([info["time"], info["rate"], *scores.max(0)])
        print(f"hp {border} {name:14s} at rest after {info['time']:,.0f} units (rate {info['rate']:.1e}); the stored patterns differ in {np.round(scores[:, 0], 1)} % of the scales, "
              f"colour {np.round(scores[:, 1], 2)} %", flush=True)
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        waiting = {border: pool.submit(network, border) for border in (8, 9)}
        for border, name in ((8, "bradley_c"), (8, "tensor"), (9, "voxels_round")):
            bumps = pp.Bumps(float(border))
            model = run_06.build(name, bumps)
            c, info = pp.steady_state(model, np.stack([bumps.start(kind, 110) for kind in KINDS], axis=2), t_max=LIMIT)
            green = pp.green_intensity(c)
            compare(name, border, [model.column_mean(green[:, m]).ravel() for m in range(2)], info)
        for border, job in waiting.items():
            compare("network_3", border, *job.result())
    np.savez(run_06.OUT / "verify_rest.npz", **table)
    print(f"{time.time() - begin:.0f} s")
