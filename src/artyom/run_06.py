"""Runs for notebook 06 (PROTOCOL_06.md). GPU environment, from the folder Lizard.

  python run_06.py bumps <hp> <kind> <first seed> <number>     Figure 4 of the 2021 paper: all models from the same starts, hp = 1 ... 9 elements;
                                                               kind: uniform, random or both (every seed once with each kind)
  python run_06.py speed                                        run times of one start: authors' explicit Euler, our stepper, 3D, 2D and network
  python run_06.py freeze                                       records the hashes of the code; test seeds (>= 100) refuse to run if anything changed

Results: runs/paper_test/<case>.npz; finished cases are skipped."""
import hashlib
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import paper_2021 as pp

OUT = Path("runs/paper_test")
FREEZE = OUT / "freeze.json"
FILES = ["PROTOCOL_06.md", "run_06.py", "run_06_skins.py", "run_06_growth.py", "score_06.py", "paper_2021.py", "paper_2022.py", "explicit_rd.py", "verify_numerics.py", "check_published.py",
         "thin_layer_theory.py", "fem3d.py", "subscale_network.py", "fast_rd.py", "drd_models.py", "run_04_05.py", "physical_skin.py", "real_lizard.py", "run_real_lizard.py",
         "rd3d_reference.py", "final_scores.py", "runs/paper_test/authors_examples.npz", "runs/paper_test/published_figure4.npz"]
MODELS_2D = ("fick_jacobs", "bradley", "fick_jacobs_c", "bradley_c", "tensor")
NETWORKS = (3, 4, 6)                                                                                  # nodes per scale spacing: about 9, 15 and 34 values per scale


def build(name, bumps):
    if name == "voxels":
        return pp.Voxels(bumps)
    if name == "voxels_round":                                                                        # fits the printed Figure 4 better than their public script
        return pp.Voxels(np.round(bumps.height).astype(int))
    if name == "smooth":
        return pp.Smooth3D(bumps, 4)                                                                  # 4, 6 and 11 layers give the same patterns (verify_numerics.py grid)
    if name == "flat":                                                                                # control: a layer of constant thickness
        flat = pp.Bumps(bumps.border, bumps.top, bumps.sigma, bumps.spacing)
        flat.node_height = np.full(bumps.shape, bumps.height.mean())
        return pp.Tensor2D(flat)
    return pp.Authors2D(bumps, name) if name in ("fick_jacobs", "bradley") else pp.Tensor2D(bumps, pp.KIND[name.removesuffix("_c")])


def network_job(job):
    """One network run on one CPU core."""
    border, across, kind, seed = job
    bumps = pp.Bumps(float(border))
    net = pp.network(bumps, pp.Tensor2D(bumps), across)
    c, info = pp.network_steady_state(net, bumps.start(kind, seed))
    return pp.green_intensity(net.pixels @ c).astype(np.float32), [info[k] for k in ("time", "rate", "stages", "seconds")], net.n / bumps.n_scales


def bumps_case(border, kind, first, number):
    """One batch of starts for one thickness. Stores the green intensity of every element for every model."""
    import cupy as cp
    path = OUT / f"bumps_{border}_{kind}_{first:03d}.npz"
    if path.exists():
        return
    begin, bumps = time.time(), pp.Bumps(float(border))
    cases = [(k, seed) for k in (("uniform", "random") if kind == "both" else (kind,)) for seed in range(first, first + number)]
    starts = np.stack([bumps.start(*case) for case in cases], axis=2)
    out = {"kinds": np.array([c[0] for c in cases]), "seeds": np.array([c[1] for c in cases]), "border": border}
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [(border, across, k, seed) for across in NETWORKS for k, seed in cases]
        waiting = pool.map(network_job, jobs)                                                         # the CPU cores work while the GPU does the rest
        for name in ("voxels", "voxels_round", "smooth") + MODELS_2D + ("flat",):
            model = build(name, bumps)
            c, info = pp.steady_state(model, starts, **({"t_max": 12000.0} if name == "flat" else {}))      # the pattern of a flat layer keeps drifting
            green = pp.green_intensity(c)
            out[f"green_{name}"] = np.stack([model.column_mean(green[:, m]).ravel() for m in range(len(cases))]).astype(np.float32)
            out[f"info_{name}"] = np.array([info[k] for k in ("time", "rate", "stages", "seconds")])
            del model, c, green
            cp.get_default_memory_pool().free_all_blocks()
            print(path.stem, name, {k: float(f"{v:.3g}") for k, v in info.items()}, flush=True)
        results = dict(zip(jobs, waiting))
    for across in NETWORKS:
        greens, infos, values = zip(*(results[border, across, k, seed] for k, seed in cases))
        out[f"green_network_{across}"], out[f"info_network_{across}"], out[f"values_network_{across}"] = np.stack(greens), np.array(infos), values[0]
        print(path.stem, f"network {across}: {values[0]:.1f} values per scale, {np.mean([i[3] for i in infos]):.1f} s per run", flush=True)
    np.savez_compressed(path, **out)
    print(path.name, f"{time.time() - begin:.0f} s", flush=True)


def one_core(model, start, stages):
    """Seconds per stage of our time stepper for the 3D model on one CPU core (scipy sparse matrix, numpy; run with OMP_NUM_THREADS=1)."""
    import scipy.sparse as sparse
    op, p = model.operator, pp.PARAMETERS
    exchange = sparse.csr_matrix((op.rates.ravel(), (np.tile(np.arange(op.n), op.width), op.index.ravel())), shape=(op.n, op.n))
    exchange.eliminate_zeros()
    out, decay, c = op.rates.sum(0)[:, None], np.array([p["cu"], p["cv"], p["cw"]]), model.lift(start)
    old = rate = 0.01 * c
    begin = time.perf_counter()
    for _ in range(stages):
        u, v, w = c.T
        produced = np.stack([p["c1"] * v + p["c2"] * w + p["c3"], p["c4"] * u + p["c5"] * w + p["c6"], p["c7"] * u + p["c8"] * v + p["c9"]], axis=1)
        new = 1.9 * c - 0.9 * old + 1e-4 * (pp.DIFFUSION * (exchange @ c - out * c) + np.clip(produced, 0, 0.5) - decay * c) - 1e-4 * rate
        old, c = c, new
    return (time.perf_counter() - begin) / stages


def speed():
    """Seconds for one start of Figure 4 (uniform, development seed 0), nothing else running. Explicit Euler is timed over 3000 steps and scaled to the time
    the same model needs to reach its steady state; everything else runs completely."""
    import cupy as cp
    bumps, out = pp.Bumps(), {}
    start = bumps.start("uniform", 0)
    for name in ("voxels", "voxels_round", "smooth", "fick_jacobs", "bradley", "tensor"):
        model = build(name, bumps)
        pp.steady_state(model, start, t_max=5.0)                                                      # compiles the kernels
        info = pp.steady_state(model, start)[1]
        dt = 0.01 if name != "smooth" else 0.9 * 2 / (model.operator.largest_rate * pp.DIFFUSION[2])
        pp.er.explicit_euler(model.operator, pp.DIFFUSION, pp.PARAMETERS, model.lift(start), dt, 100)
        begin = time.perf_counter()
        pp.er.explicit_euler(model.operator, pp.DIFFUSION, pp.PARAMETERS, model.lift(start), dt, 3000)
        euler = (time.perf_counter() - begin) / 3000 * info["time"] / dt
        out[name] = np.array([info["seconds"], euler, info["time"], model.operator.n])
        if name == "voxels":
            out["voxels_one_core"] = np.array([one_core(model, start, 20) * info["stages"], 20])
            print(f"voxels on one CPU core: {out['voxels_one_core'][0]:.0f} s (20 of {info['stages']} stages timed)", flush=True)
        print(f"{name}: {model.operator.n} unknown points, steady after {info['time']:.0f} time units; our stepper {info['seconds']:.1f} s, explicit Euler {euler:.0f} s (scaled)", flush=True)
        del model
        cp.get_default_memory_pool().free_all_blocks()
    for across in NETWORKS:
        _, info, values = network_job((5, across, "uniform", 0))
        out[f"network_{across}"] = np.array([info[3], np.nan, info[0], values * bumps.n_scales])
        print(f"network {across}: {values:.1f} values per scale, {info[3]:.1f} s on one CPU core", flush=True)
    np.savez(OUT / "speed.npz", **out)


def file_hash(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def check_freeze():
    frozen = json.loads(FREEZE.read_text())["files"]
    changed = [name for name in FILES if file_hash(name) != frozen.get(name)]
    if changed:
        raise SystemExit(f"changed after the freeze: {changed}")


if __name__ == "__main__":
    what, arguments = sys.argv[1], sys.argv[2:]
    if what == "freeze":
        FREEZE.write_text(json.dumps({"time": time.strftime("%F %T"), "files": {name: file_hash(name) for name in FILES}}, indent=1))
        print("frozen", time.strftime("%F %T"))
    elif what == "bumps":
        border, kind, first, number = int(arguments[0]), arguments[1], int(arguments[2]), int(arguments[3])
        if first >= 100:
            check_freeze()
        bumps_case(border, kind, first, number)
    elif what == "speed":
        speed()
