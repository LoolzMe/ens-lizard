"""Repeats all nearly uniform test starts of notebook 06 with small first time steps. Added after the test, not part of PROTOCOL_06.md.

Reason: from the uniform state with 1% noise, the pattern is tiny at first (0.001 to 0.007 until time 500, below 0.1 until time 1,000). The automatic step
control keeps the absolute error of a step below 5e-3, so it does not see such a pattern and takes the largest allowed step, 100 units. The growing waves then get slightly wrong
amplitudes, and a few undecided scales can end with another colour. Check A7 of the protocol missed this, because both of its runs had the same largest step.
Here the step is at most 20 units until time 3,000 (30 and less give the same end pattern as 1, see `steps`). Starts from random colours do not have this problem.

  python check_first_steps.py steps       largest first step 100, 30, 10, 3, 1 for the full tensor model, five starts
  python check_first_steps.py figure4     hp = 5, uniform starts 100-104, all pixel and voxel models
  python check_first_steps.py ratios      hp = 1 ... 9, uniform start 110, the same models

GPU environment, from the folder Lizard. Results: runs/paper_test/verify_first_steps_<part>.npz"""
import sys
import time

import numpy as np

import paper_2021 as pp
import run_06

MODELS = ("voxels", "voxels_round", "smooth") + run_06.MODELS_2D
UNTIL, LARGEST = 3000.0, 20.0


def steady_state(model, field, largest=LARGEST, precision="single"):
    """The stepper of the test runs, but with steps of at most `largest` until UNTIL. field (pixels, 3, members)."""
    stepper = pp.er.Stepper(model.operator, pp.DIFFUSION, pp.PARAMETERS, field.shape[2], precision)
    c, _, _, _ = stepper.run_adaptive(model.lift(field), 5e-3, UNTIL, 0.5, dt_max=largest)
    del stepper
    c, info = pp.er.steady_state(model.operator, pp.DIFFUSION, pp.PARAMETERS, c)
    green = pp.green_intensity(c)
    return np.stack([model.column_mean(green[:, m]).ravel() for m in range(field.shape[2])]).astype(np.float32), info


def repeat(border, seeds):
    import cupy as cp
    bumps, out = pp.Bumps(float(border)), {}
    start = np.stack([bumps.start("uniform", seed) for seed in seeds], axis=2)
    stored = np.load(run_06.OUT / (f"bumps_{border}_uniform_100.npz" if len(seeds) > 1 else f"bumps_{border}_both_110.npz"))
    for name in MODELS:
        begin, model = time.time(), run_06.build(name, bumps)
        green, info = steady_state(model, start)
        out[f"green_{name}_{border}"] = green
        changed = [round(pp.compare(a.astype(float), b.astype(float), bumps)[0] * bumps.n_scales / 100) for a, b in zip(green, stored[f"green_{name}"])]
        print(f"hp {border} {name:14s} scales that end with another colour than in the test run: {changed} of {bumps.n_scales}; rate {info['rate']:.1e}, {time.time() - begin:.0f} s", flush=True)
        del model
        cp.get_default_memory_pool().free_all_blocks()
    return out


if __name__ == "__main__":
    part, begin, out = sys.argv[1], time.time(), {}
    if part == "steps":
        bumps = pp.Bumps()
        model, start = run_06.build("tensor", bumps), np.stack([bumps.start("uniform", seed) for seed in range(100, 105)], axis=2)
        caps = (100.0, 30.0, 10.0, 3.0, 1.0)
        out = {"largest": np.array(caps), "green": np.stack([steady_state(model, start, cap, "double")[0] for cap in caps])}
    elif part == "figure4":
        out = repeat(5, range(100, 105))
    else:
        for border in range(1, 10):
            out.update(repeat(border, (110,)))
    np.savez_compressed(run_06.OUT / f"verify_first_steps_{part}.npz", **out)
    print(f"{part}: {time.time() - begin:.0f} s")
