"""Check A7/A8 of PROTOCOL_06.md with more starts: how many scales end with another colour on a grid twice as fine? Added after the test, not part of the protocol.

The protocol used three starts per kind, and almost all changes came from one of them. Here: ten starts per kind in 2D, ten nearly uniform starts in 3D, on
39 scales, with first steps of at most 20 units (see check_first_steps.py). GPU environment, from the folder Lizard:  python check_grid.py
Result: runs/paper_test/verify_grid_more.npz, mean green intensity per element of the published grid, (starts, elements) for every model."""
import time

import numpy as np

import check_first_steps
import paper_2021 as pp
import run_06
import verify_numerics as vn

SHAPE, STARTS = (157, 150), range(10)
CASES = [(kind, "2D", fine, 0) for kind in ("uniform", "random") for fine in (1, 2)] + [("uniform", "3D", 1, 6), ("uniform", "3D", 2, 11)]


def changed(a, b, bumps):
    """Number of scales with another colour, for every start."""
    return np.array([round(pp.compare(x.astype(float), y.astype(float), bumps)[0] * bumps.n_scales / 100) for x, y in zip(a, b)])


if __name__ == "__main__":
    import cupy as cp
    out, base = {}, pp.Bumps(shape=SHAPE)
    for kind, dimension, fine, layers in CASES:
        begin, bumps = time.time(), pp.Bumps(shape=SHAPE, fine=fine)
        model = pp.Tensor2D(bumps) if dimension == "2D" else pp.Smooth3D(bumps, layers)
        green, info = check_first_steps.steady_state(model, np.stack([bumps.start(kind, seed) for seed in STARTS], axis=2))
        out[f"{kind}_{dimension}_{fine}"] = np.stack([vn.on_elements(g, bumps).ravel() for g in green]).astype(np.float32)
        print(f"{kind}, {dimension}, {fine} per element: at rest after {info['time']:,.0f} units, rate {info['rate']:.1e}, {time.time() - begin:.0f} s", flush=True)
        del model
        cp.get_default_memory_pool().free_all_blocks()
    for a, b in (("uniform_2D_1", "uniform_2D_2"), ("random_2D_1", "random_2D_2"), ("uniform_3D_1", "uniform_3D_2"), ("uniform_2D_1", "uniform_3D_1"), ("uniform_2D_2", "uniform_3D_2")):
        n = changed(out[a], out[b], base)
        print(f"{a} against {b}: scales that differ {n.tolist()} of {base.n_scales}, {100 * n.sum() / (len(n) * base.n_scales):.1f} %")
    np.savez_compressed(run_06.OUT / "verify_grid_more.npz", **out)
