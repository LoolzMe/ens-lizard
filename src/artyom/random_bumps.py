"""
The 2021 paper's own test with many random starts: 264 equal bumps, constant size, run to rest (its Figure 4; PROTOCOL_08.md, notebook 08).

  python random_bumps.py pixels   <first> <last>      3D and 2D pixel models (GPU); starts with these numbers, five at a time
  python random_bumps.py networks <first> <last>      networks (CPU, 16 cores)

Even numbers start from random colours, odd numbers from the uniform state with 1% noise. Results: runs/random_lizards/bumps_<number>_<part>.npz: mean green
intensity of every scale and element for every model. Numbers from 100 on are test runs and need the freeze of random_lizards.py."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import check_first_steps
import paper_2021 as p21
import random_lizards as rl8

KINDS = ("random", "uniform")
SIDE_RESULTS = ("3D voxels", "Fick-Jacobs", "Bradley FE")                                             # only for the first 20 test starts, numbers below 120
NETWORKS = {"network 30": 6, "network 60": 8, "network 120": 11}                                     # nodes per scale spacing: 34, 60 and 113 values per scale


def path_of(number, part):
    return rl8.OUT / f"bumps_{number:03d}_{part}.npz"


def start(bumps, number):
    return bumps.start(KINDS[number % 2], 1000 + number)


def models(bumps):
    """Name and builder of every pixel model. '3D' is the judge: finite elements up to the same smooth surface that all 2D models use. '3D voxels' is the layer
    of the authors' public script, 6% thicker."""
    return {"3D": lambda: p21.Smooth3D(bumps, 4), "3D voxels": lambda: p21.Voxels(bumps), "Fick-Jacobs": lambda: p21.Authors2D(bumps, "fick_jacobs"),
            "Bradley": lambda: p21.Authors2D(bumps, "bradley"), "Bradley FE": lambda: p21.Tensor2D(bumps, "bradley_diagonal"), "tensor": lambda: p21.Tensor2D(bumps)}


def pixels(numbers):
    import cupy as cp
    bumps, out = p21.Bumps(), {}
    starts = np.stack([start(bumps, number) for number in numbers], axis=2)
    for name, build in models(bumps).items():
        if name in SIDE_RESULTS and numbers[-1] >= 120:
            continue
        begin, model = time.time(), build()
        out[name], info = check_first_steps.steady_state(model, starts)                               # (starts, elements)
        print(f"bumps {numbers[0]}-{numbers[-1]} {name}: at rest after {info['time']:.0f}, {time.time() - begin:.0f} s", flush=True)
        del model
        cp.get_default_memory_pool().free_all_blocks()
    for i, number in enumerate(numbers):
        np.savez_compressed(path_of(number, "pixels"), **{name: green[i] for name, green in out.items()})


def network(number):
    bumps, out = p21.Bumps(), {}
    tensor = p21.Tensor2D(bumps)
    for name, across in NETWORKS.items():
        net = p21.network(bumps, tensor, across)
        c, info = p21.network_steady_state(net, start(bumps, number))
        out[name], out[f"values {name}"] = p21.green_intensity(net.pixels @ c).astype(np.float32), net.n / bumps.n_scales
    np.savez_compressed(path_of(number, "networks"), **out)
    print(f"bumps {number}: networks done", flush=True)


if __name__ == "__main__":
    part, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if last >= 100 and rl8.frozen()[1]:
        sys.exit(f"changed since the freeze: {rl8.frozen()[1]}")
    missing = [number for number in range(first, last + 1) if not path_of(number, part).exists()]
    if part == "networks":
        with ProcessPoolExecutor(16) as pool:
            list(pool.map(network, missing))
    else:
        for i in range(0, len(missing), 5):
            pixels(missing[i:i + 5])
